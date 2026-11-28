r"""Remove the calibration from a recording, on purpose: the stress test and the training corruption of the
calibration-free study (autoresearch/REWARD_TUNING.md, "Calibration and drift").

A consumer device reports its orientation in its OWN gravity-aligned world frame (heading arbitrary, and drifting about
the vertical when there is no magnetometer), and it sits on the limb at an unknown rotation. A calibration pose fixes both
once; here both are undone per device, independently:

  heading   ori <- Ry(psi) ori,  acc <- Ry(psi) acc          psi ~ U(-head, head)             (world-side, about up = Y)
  drift     psi(t) = psi + rate * t (+ a random walk)         rate ~ N(0, drift) deg/s         (same form, growing in time)
  mount     ori <- ori Rm                                     axis uniform, angle ~ U(0, mount) (sensor-side; acc untouched:
                                                              the world-frame acceleration does not depend on the mount)
  yaw       psi <- psi + yaw for EVERY device                 not random: the whole recording turned about the vertical
                                                              (a probe of how much the model relies on the absolute heading)
  shared    psi <- psi + u for EVERY device, u ~ U(-shared, shared)   the absolute heading unknown, the devices still agree
                                                              with each other (what a perfect relative calibration leaves)

Everything is in degrees.  The same generator seed gives the same corruption, so every model is scored on identical inputs.
"""
import math
import torch


def _ry(th):
    """th (...,) radians -> (..., 3, 3) rotation about world-up (Y)."""
    c, s = torch.cos(th), torch.sin(th); z, o = torch.zeros_like(th), torch.ones_like(th)
    return torch.stack([torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1)], -2)


def _axis_angle(axis, ang):
    """axis (..., 3) unit, ang (...,) radians -> (..., 3, 3) (Rodrigues)."""
    x, y, z = axis.unbind(-1); zero = torch.zeros_like(x)
    K = torch.stack([torch.stack([zero, -z, y], -1), torch.stack([z, zero, -x], -1), torch.stack([-y, x, zero], -1)], -2)
    I = torch.eye(3, dtype=axis.dtype, device=axis.device).expand(K.shape)
    return I + torch.sin(ang)[..., None, None] * K + (1 - torch.cos(ang))[..., None, None] * (K @ K)


def sample_params(n_dev, T, fps, mount=0.0, head=0.0, drift=0.0, walk=0.0, yaw=0.0, shared=0.0, gen=None):
    """Per device: mount rotation Rm (n, 3, 3), heading psi(t) in radians (n, T) = offset + rate * t + random walk
    (walk = deg / sqrt(s))."""
    rnd = lambda *s: torch.rand(*s, generator=gen); nrm = lambda *s: torch.randn(*s, generator=gen)
    ax = nrm(n_dev, 3); ax = ax / ax.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    Rm = _axis_angle(ax, rnd(n_dev) * math.radians(mount))
    t = torch.arange(T, dtype=torch.float32) / fps
    psi = ((rnd(n_dev) * 2 - 1) * math.radians(head))[:, None] + (nrm(n_dev) * math.radians(drift))[:, None] * t[None]
    if walk > 0: psi = psi + torch.cumsum(nrm(n_dev, T) * math.radians(walk) / math.sqrt(fps), 1)
    if shared > 0: psi = psi + (rnd(1) * 2 - 1) * math.radians(shared)      # drawn last: earlier specs keep their random stream
    return Rm, psi + math.radians(yaw)


def apply_params(acc, ori, idx, Rm, psi):
    """acc (T, S, 3), ori (T, S, 3, 3); devices idx get heading psi (n, T) on the left of ori and on acc, mount Rm (n, 3, 3)
    on the right of ori.  Returns new tensors."""
    acc = acc.clone(); ori = ori.clone()
    for k, s in enumerate(idx):
        H = _ry(psi[k]).to(ori.dtype)
        ori[:, s] = H @ ori[:, s] @ Rm[k].to(ori.dtype); acc[:, s] = torch.einsum("tij,tj->ti", H.to(acc.dtype), acc[:, s])
    return acc, ori


def miscalibrate(acc, ori, idx, fps=25.0, mount=0.0, head=0.0, drift=0.0, walk=0.0, yaw=0.0, shared=0.0, gen=None):
    Rm, psi = sample_params(len(idx), acc.shape[0], fps, mount, head, drift, walk, yaw, shared, gen)
    acc, ori = apply_params(acc, ori, idx, Rm, psi)
    return acc, ori, Rm, psi


def parse(spec):
    """'mount=30,head=180,drift=1' -> dict of floats (missing keys = 0)."""
    d = dict(mount=0.0, head=0.0, drift=0.0, walk=0.0, yaw=0.0, shared=0.0)
    for kv in spec.split(","):
        if "=" in kv:
            k, v = kv.split("="); d[k.strip()] = float(v)
    return d
