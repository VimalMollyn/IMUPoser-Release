r"""Generative IMUPoser: a mixture-density pose model trained by maximum likelihood.

Same backbone as the public IMUPoser generalist (linear -> 2-layer bidirectional LSTM), but instead of one pose per
frame it outputs a DISTRIBUTION over the pose (24 joints x 6D = 144 numbers):

    p(y | x) = prod over body parts  sum_k  pi_{part,k}(x)  N(y_part ; mu_k(x)_part , sigma_k(x)_part^2)

  * K components, each a full-body mean and a per-dimension standard deviation, all functions of the input;
  * the mixture is taken separately for five body parts (torso+head, left arm, right arm, left leg, right leg), each
    with its own weights, so that "left arm up or down" and "right leg forward or back" are independent choices
    (one full-body mixture would need K^5 components for the same thing);
  * exact log-likelihood (so it can be trained by MLE and tuned with REINFORCE) and exact sampling.
Decoding: "mode" = for every part the mean of its most likely component (a committed pose); "mean" = the mixture mean
(the hedged, L2-like estimate).

`GenPoser.from_regressor` starts from a trained regressor: backbone copied, every component's mean starts at the
regressor's output plus a per-component offset of `spread` standard deviations (symmetry breaking), sigma at the
regressor's residual, uniform weights.  `p_drop` is the dropout on the raw input: the regressor is trained with 0.2,
and training without it (the first version of this model) costs about 2 cm of joint error on REAL recordings while
leaving held-out synthetic data unchanged."""
import math
import torch
import torch.nn as nn

PARTS = {"torso": [0, 3, 6, 9, 12, 15], "larm": [13, 16, 18, 20, 22], "rarm": [14, 17, 19, 21, 23], "lleg": [1, 4, 7, 10], "rleg": [2, 5, 8, 11]}
LOG2PI = math.log(2 * math.pi)


class GenPoser(nn.Module):
    def __init__(self, n_input=60, hidden=512, layers=2, K=4, min_log_sigma=-6.0, max_log_sigma=0.5, p_drop=0.0):
        super().__init__()
        self.dropout = nn.Dropout(p_drop)            # on the raw input, as in the regressor's recipe (RNN.py: 0.2)
        self.K, self.P, self.D = K, len(PARTS), 144
        self.min_ls, self.max_ls = min_log_sigma, max_log_sigma
        self.linear1 = nn.Linear(n_input, hidden)
        self.rnn = nn.LSTM(hidden, hidden, layers, bidirectional=True, batch_first=True)
        self.mu = nn.Linear(2 * hidden, K * 144); self.ls = nn.Linear(2 * hidden, K * 144); self.pi = nn.Linear(2 * hidden, self.P * K)
        pod = torch.zeros(144, dtype=torch.long)
        for p, js in enumerate(PARTS.values()):
            for j in js: pod[j * 6:(j + 1) * 6] = p
        self.register_buffer("part_of_dim", pod)

    @classmethod
    def from_regressor(cls, sd, K, sigma0, spread=0.5, seed=0, p_drop=0.0):
        """sd: state dict of a GlobalModelIMUPoser checkpoint; sigma0 (144,): its residual standard deviation"""
        m = cls(n_input=sd["dip_model.linear1.weight"].shape[1], hidden=sd["dip_model.linear1.weight"].shape[0], K=K, p_drop=p_drop)
        m.linear1.load_state_dict({k.split(".")[-1]: v for k, v in sd.items() if k.startswith("dip_model.linear1.")})
        m.rnn.load_state_dict({k[len("dip_model.rnn."):]: v for k, v in sd.items() if k.startswith("dip_model.rnn.")})
        W, b = sd["dip_model.linear2.weight"][:144], sd["dip_model.linear2.bias"][:144]
        g = torch.Generator().manual_seed(seed); off = torch.randn(K, 144, generator=g) * sigma0.cpu() * spread; off[0] = 0
        with torch.no_grad():
            m.mu.weight.copy_(W.repeat(K, 1)); m.mu.bias.copy_((b[None] + off).reshape(-1))
            m.ls.weight.zero_(); m.ls.bias.copy_(sigma0.cpu().log().repeat(K))
            m.pi.weight.zero_(); m.pi.bias.zero_()
        return m

    def forward(self, x, lens):
        """x (B,T,60) padded, lens list -> valid frames concatenated: mu (N,K,144), log_sigma (N,K,144), log_pi (N,P,K)"""
        h = torch.relu(self.linear1(self.dropout(x)))
        h = nn.utils.rnn.pack_padded_sequence(h, lens, batch_first=True, enforce_sorted=False)
        h, _ = self.rnn(h); h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True)
        f = torch.cat([h[i, :L] for i, L in enumerate(lens)])
        N = f.shape[0]
        return dict(mu=self.mu(f).view(N, self.K, 144), log_sigma=self.ls(f).view(N, self.K, 144).clamp(self.min_ls, self.max_ls),
                    log_pi=torch.log_softmax(self.pi(f).view(N, self.P, self.K), -1))

    def log_prob(self, out, y, active=None):
        """log p(y | x) per frame (N,) and per part (N,P); `active` (144,) 0/1 restricts the dimensions that count"""
        c = -0.5 * ((y[:, None] - out["mu"]) / out["log_sigma"].exp()) ** 2 - out["log_sigma"] - 0.5 * LOG2PI      # (N,K,144)
        if active is not None: c = c * active
        lpk = torch.zeros(c.shape[0], self.K, self.P, device=c.device, dtype=c.dtype).index_add_(2, self.part_of_dim, c)
        lp = torch.logsumexp(out["log_pi"].transpose(1, 2) + lpk, dim=1)                                           # (N,P)
        return lp.sum(1), lp

    def _select(self, out, k):                       # k (N,P) component per part -> mu, log_sigma (N,144)
        idx = k[:, self.part_of_dim][:, None, :]     # (N,1,144)
        return out["mu"].gather(1, idx)[:, 0], out["log_sigma"].gather(1, idx)[:, 0]

    @torch.no_grad()
    def sample(self, out, active=None, eps=None):
        k = torch.distributions.Categorical(logits=out["log_pi"]).sample()                                       # (N,P)
        mu, ls = self._select(out, k); e = torch.randn_like(mu) if eps is None else eps
        if active is not None: e = e * active
        return mu + ls.exp() * e, k

    def decode(self, out, how="mode"):
        if how == "mode": return self._select(out, out["log_pi"].argmax(-1))[0]
        w = out["log_pi"].exp()[:, :, :].transpose(1, 2)[:, :, self.part_of_dim]                                   # (N,K,144)
        return (w * out["mu"]).sum(1)


def load_gen(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = GenPoser(K=ck["K"], hidden=ck.get("hidden", 512), layers=ck.get("layers", 2), p_drop=ck.get("p_drop", 0.0)); m.load_state_dict(ck["gen_state_dict"])
    return m, ck
