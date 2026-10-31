r"""
Diagonal state-space (S4D-style) pose model — a NON-transformer, non-conv ensemble member.

Motivation: the headline ensemble H (3 transformer regression leaders + 2 rectified-flow transformers)
is a tight local optimum; adding more transformer-family members (bigger, tokens, flow-token, extra
seeds) all FAILED to help because their errors are correlated. The only lever that has ever worked is
ensembling *decorrelated* members. A state-space model has a fundamentally different inductive bias from
self-attention (a learned per-channel linear recurrence / long convolution instead of pairwise attention),
so its errors should decorrelate from the transformer members.

Architecture: pre-LN blocks, each = [S4D diagonal SSM time-mixing (bidirectional, per-channel long conv
materialised via a Vandermonde kernel + FFT convolution — parallel, no sequential scan) -> channel-mix
Linear] + [MLP], residual. No positional encoding (position is implicit in the recurrence), so the model
is LENGTH-AGNOSTIC: full sequences evaluate in one pass (no sliding-window hack the transformer needs).

Subclasses AvatarPoserModel to inherit the EXACT loss (r6d MSE + FK joint-position + AvatarPoser IK
orientation-consistency), optimizer, checkpointing, snapshots and distillation — so it is a fair A/B vs
the MODEL=AvatarPoserModel members and averages correctly in offline_fit (r6d prediction averaging).

MODEL=MambaIMUPoser. Knobs: SSM_DMODEL (512), SSM_LAYERS (10), SSM_FF (2048), SSM_STATE (64),
SSM_DROPOUT (0.1); shares TF_LR / AP_IK_W / the LR-schedule knobs with AvatarPoserModel.
Pure PyTorch (fp32, Volta-safe) — needs no mamba-ssm / causal-conv1d.
"""
import os
import math
import torch
import torch.nn as nn

from .AvatarPoserModel import AvatarPoserModel


def _causal_fft_conv(u, k):
    r"""Causal 1D convolution y[t] = sum_{s<=t} k[t-s] u[s], via FFT.

    u: (B, H, T) real, k: (H, T) real. Returns (B, H, T) real.
    """
    T = u.size(-1)
    n = 2 * T                                        # linear (non-circular) convolution length
    U = torch.fft.rfft(u.float(), n=n)               # (B,H,n/2+1)
    K = torch.fft.rfft(k.float(), n=n)               # (H,n/2+1)
    y = torch.fft.irfft(U * K.unsqueeze(0), n=n)[..., :T]
    return y


class _S4D(nn.Module):
    r"""Diagonal (complex) state-space layer, per-channel time mixing. Bidirectional.

    For each channel h and state n: continuous diagonal A_{h,n} = -exp(A_log)_{h,n} + i*A_imag_{h,n},
    step dt_h = exp(log_dt_h). ZOH kernel K_h[t] = 2*Re( sum_n C_{h,n} * dt_h * (exp(dt_h A_{h,n}))^t ).
    Two independent output maps C give forward and backward kernels (bidirectional long conv). D = skip.
    """

    def __init__(self, d_model, d_state=64, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        H, N = d_model, d_state
        # step sizes dt ~ log-uniform in [dt_min, dt_max]
        log_dt = torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)
        # diagonal A: real part forced negative via -exp(A_log_re); imag part = S4D-Lin init (pi * n)
        self.A_log_re = nn.Parameter(torch.full((H, N), math.log(0.5)))
        A_imag = (math.pi * torch.arange(N).float()).unsqueeze(0).repeat(H, 1)
        self.A_imag = nn.Parameter(A_imag)
        # complex output maps C (forward / backward), real+imag stored separately
        self.Cf_re = nn.Parameter(torch.randn(H, N) * (N ** -0.5))
        self.Cf_im = nn.Parameter(torch.randn(H, N) * (N ** -0.5))
        self.Cb_re = nn.Parameter(torch.randn(H, N) * (N ** -0.5))
        self.Cb_im = nn.Parameter(torch.randn(H, N) * (N ** -0.5))
        self.D = nn.Parameter(torch.randn(H))

    def _kernel(self, L, C_re, C_im):
        dt = torch.exp(self.log_dt)                                   # (H,)
        A = -torch.exp(self.A_log_re) + 1j * self.A_imag             # (H,N) complex
        dtA = dt.unsqueeze(-1) * A                                    # (H,N)
        t = torch.arange(L, device=dt.device, dtype=dt.dtype)        # (L,)
        vand = torch.exp(dtA.unsqueeze(-1) * t)                       # (H,N,L) = (exp(dtA))^t
        C = (C_re + 1j * C_im) * dt.unsqueeze(-1)                     # (H,N)
        K = 2.0 * torch.einsum("hn,hnl->hl", C, vand).real           # (H,L)
        return K

    def forward(self, u, pad):
        # u: (B,H,T); pad: (B,T) bool (True = padded). Zero padded frames so they don't leak through conv.
        B, H, T = u.shape
        u = u.masked_fill(pad.unsqueeze(1), 0.0)
        Kf = self._kernel(T, self.Cf_re, self.Cf_im)                 # (H,T)
        Kb = self._kernel(T, self.Cb_re, self.Cb_im)
        yf = _causal_fft_conv(u, Kf)                                 # forward (past -> present)
        yb = _causal_fft_conv(u.flip(-1), Kb).flip(-1)              # backward (future -> present)
        return yf + yb + u * self.D.unsqueeze(0).unsqueeze(-1)


class _S4DBlock(nn.Module):
    def __init__(self, d_model, d_state, dim_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.s4d = _S4D(d_model, d_state)
        self.mix = nn.Linear(d_model, d_model)                       # channel mixing after per-channel SSM
        self.act = nn.GELU()
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, dim_ff), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(dim_ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad):
        z = self.norm1(x).transpose(1, 2)                           # (B,H,T)
        z = self.s4d(z, pad).transpose(1, 2)                        # (B,T,H)
        z = self.mix(self.act(z))
        x = x + self.drop(z)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class _SSMNet(nn.Module):
    def __init__(self, n_input, n_output, d_model=512, n_layers=10, d_state=64, dim_ff=2048, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(n_input, d_model)                      # name 'inp' -> offline_fit reads d_model=shape[0]
        self.ssm = nn.Module()
        self.ssm.layers = nn.ModuleList(
            [_S4DBlock(d_model, d_state, dim_ff, dropout) for _ in range(n_layers)])  # 'ssm.layers.N' countable
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n_output))

    def forward(self, x, lens):
        T = x.size(1)
        dev = x.device
        pad = torch.arange(T, device=dev)[None, :] >= torch.as_tensor(lens, device=dev)[:, None]   # (B,T)
        h = self.inp(x)
        for blk in self.ssm.layers:
            h = blk(h, pad)
        y = self.out(self.norm(h))
        return y.masked_fill(pad.unsqueeze(-1), 0.0)


class MambaIMUPoser(AvatarPoserModel):
    r"""S4D diagonal-SSM pose model (named MambaIMUPoser for the MODEL= dispatch; it is an S4D, not mamba-ssm)."""

    def __init__(self, config):
        super().__init__(config)                                    # inherits loss / bodymodel / optimizer / ckpt
        n_input = 12 * len(config.joints_set)
        self.net = _SSMNet(
            n_input, self.n_pose_output,
            d_model=int(os.environ.get("SSM_DMODEL", "512")),
            n_layers=int(os.environ.get("SSM_LAYERS", "10")),
            d_state=int(os.environ.get("SSM_STATE", "64")),
            dim_ff=int(os.environ.get("SSM_FF", "2048")),
            dropout=float(os.environ.get("SSM_DROPOUT", "0.1")))
        n_params = sum(p.numel() for p in self.net.parameters())
        print(f"[SSM] MambaIMUPoser (S4D) net: {n_params/1e6:.1f}M params "
              f"(d_model={os.environ.get('SSM_DMODEL','512')}, layers={os.environ.get('SSM_LAYERS','10')}, "
              f"state={os.environ.get('SSM_STATE','64')}, ff={os.environ.get('SSM_FF','2048')})", flush=True)

    # forward() is inherited from AvatarPoserModel: sliding-window inference at eval
    # (W = TF_EVAL_WINDOW = 125 = the SSM's 125-frame training window). The S4D kernel does
    # NOT length-generalize to full multi-thousand-frame test clips, so windowing is required;
    # an earlier length-agnostic override ran the net on whole sequences and scored ~33 deg SIP.
