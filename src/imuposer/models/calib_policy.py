r"""Calibration policy: from a short window of UNCALIBRATED sensor data to a distribution over the heading correction of
every free device (all but the anchor), in front of a frozen pose model.  See scripts/2. Train/calib_policy.py.

The output is a von Mises distribution per free device: mean direction mu (the correction to apply, radians about the
vertical) and concentration kappa (how sure the policy is; also the weight of a window when several are combined).
"""
import math
import torch
import torch.nn as nn
from imuposer.datasets import miscalib

FPS = 25.0


class CalibPolicy(nn.Module):
    def __init__(self, n_dev, n_free, hidden=256, layers=2, p_drop=0.1):
        super().__init__()
        self.n_dev, self.nf, self.hidden, self.layers = n_dev, n_free, hidden, layers
        self.kappa_max = 500.0                                     # cap on the concentration (a REINFORCE run can lower it to keep exploring)
        self.inp = nn.Sequential(nn.Linear(n_dev * 12, hidden), nn.ReLU()); self.drop = nn.Dropout(p_drop)
        self.rnn = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_free * 3))

    def forward(self, feat, lens):
        """feat (B, T, n_dev * 12) = scaled acceleration (n, 3) then orientation (n, 3, 3), padded; lens list.
        Returns mu (B, nf) radians, kappa (B, nf)."""
        L = torch.as_tensor(lens); h = self.drop(self.inp(feat))
        pk = nn.utils.rnn.pack_padded_sequence(h, L.cpu(), batch_first=True, enforce_sorted=False)
        o, _ = nn.utils.rnn.pad_packed_sequence(self.rnn(pk)[0], batch_first=True, total_length=feat.shape[1])
        m = (torch.arange(feat.shape[1], device=feat.device)[None] < L.to(feat.device)[:, None]).float()[..., None]
        z = self.head((o * m).sum(1) / m.sum(1).clamp_min(1)).view(-1, self.nf, 3)
        u = z[..., :2] / z[..., :2].norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.atan2(u[..., 1], u[..., 0]), (nn.functional.softplus(z[..., 2]) + 1e-2).clamp(max=self.kappa_max)


def features(acc, ori):
    """acc (B, T, n, 3) scaled, ori (B, T, n, 3, 3) -> (B, T, n * 12)"""
    return torch.cat([acc.flatten(2), ori.flatten(2)], 2)


def corrupt(acc, ori, cor, gen=None):
    """Remove the calibration of a batch on the GPU (same model as datasets/miscalib.py): acc (B, T, n, 3), ori (B, T, n, 3, 3);
    cor = miscalib.parse(spec).  Returns acc, ori, psi (B, T, n) = the heading that was added to each device."""
    B, T, n = acc.shape[:3]; dev = acc.device; t = torch.arange(T, device=dev) / FPS
    psi0 = (torch.rand(B, n, device=dev, generator=gen) * 2 - 1) * math.radians(cor["head"]); rate = torch.randn(B, n, device=dev, generator=gen) * math.radians(cor["drift"])
    psi = psi0[:, None] + rate[:, None] * t[None, :, None]; H = miscalib._ry(psi)
    ori = H @ ori; acc = torch.einsum("btnij,btnj->btni", H, acc)
    if cor["mount"] > 0:
        ax = torch.randn(B, n, 3, device=dev, generator=gen); ax = ax / ax.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        ori = ori @ miscalib._axis_angle(ax, torch.rand(B, n, device=dev, generator=gen) * math.radians(cor["mount"]))[:, None]
    return acc, ori, psi


def correct(acc, ori, phi, free):
    """Apply a heading correction to the free devices: phi (B, nf) constant over the window or (B, T, nf)."""
    B, T, n = acc.shape[:3]; th = torch.zeros(B, T, n, device=acc.device, dtype=acc.dtype)
    th[:, :, free] = -(phi[:, None] if phi.dim() == 2 else phi); H = miscalib._ry(th)
    return torch.einsum("btnij,btnj->btni", H, acc), H @ ori


def pack(acc, ori, idx):
    """(B, T, n, ...) at device slots idx -> the pose model's (B, T, 60) input"""
    B, T = acc.shape[:2]; a = acc.new_zeros(B, T, 5, 3); o = ori.new_zeros(B, T, 5, 3, 3); a[:, :, idx] = acc; o[:, :, idx] = ori
    return torch.cat([a.flatten(2), o.flatten(2)], 2)


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = CalibPolicy(len(ck["idx"]), len(ck["free"]), ck["hidden"], ck["layers"], 0.0); net.load_state_dict(ck["state_dict"])
    return net.to(device).eval(), ck
