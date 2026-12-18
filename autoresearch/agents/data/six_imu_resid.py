"""Team DATA: scripts/2. Train/six_imu.py with ONE added training option, without editing that file.

    measured-residual transplant: a share of the SYNTHETIC training windows gets, per sensor, the time-varying disagreement between a
    real sensor and its label bone that was measured on real recordings with optical labels (the bank of resid_bank.py):
        orientation   R_s(t) := R_s(t) dR_s(t)                       (bone-side rotation, 2 s cut from one take of the bank)
        acceleration  a_s(t) := a_s(t) + k * R_s(t) da_s(t)          (the measured acceleration difference, turned with the bone)
    Labels are not changed.  It generalises --mount (a constant per window) and --sim (parametric noise) to what was measured:
    on TotalCapture the constant part of the sensor-to-label disagreement is the smaller part (see REPORT.md).

Everything else is the unchanged trainer: this file loads its source, replaces Windows.batch by a version that applies the transplant,
and runs its command line.  Checkpoints are identical in format (the option changes inputs only), so every evaluation tool works.
Set by environment variables so that the command line stays the trainer's own:
    RESID_BANK=<bank.pt>             (required to switch it on)
    RESID_GROUPS=amass,bones,embody  dataset groups whose windows may be changed (default; never dip, and leave measured sets out)
    RESID_P=0.5                      share of those windows that are changed
    RESID_K=1.0                      scale of the acceleration residual (0 = orientation only)

  RESID_BANK=$B/agents/data/resid_bank_prism_s1-4.pt uv run python $B/agents/data/six_imu_resid.py train --data ... (the trainer's arguments)
"""
import os, sys
from pathlib import Path

SRC = Path(os.environ.get("B", "/mnt/mx500-2/vimal_imuposer")) / "IMUPoser-Release" / "scripts" / "2. Train" / "six_imu.py"
src = SRC.read_text(); MARK = 'if __name__ == "__main__":\n    ap = argparse.ArgumentParser()'
assert src.count(MARK) == 1, "six_imu.py changed: the start of its command-line block was not found"
head, tail = src.split(MARK); ns = {"__name__": "__main__", "__file__": str(SRC)}
exec(compile(head, str(SRC), "exec"), ns)                          # everything up to the command line (also the driver-library restart)

import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402

BANK = os.environ.get("RESID_BANK", "")
if BANK:
    bank = torch.load(BANK); GROUPS = ns["GROUPS"]; T_MIN = 240
    gids = np.array([GROUPS.index(g) for g in os.environ.get("RESID_GROUPS", "amass,bones,embody").split(",")]); P_ = float(os.environ.get("RESID_P", "0.5")); K_ = float(os.environ.get("RESID_K", "1.0"))
    dR = [x.float() for x in bank["dR"] if len(x) >= T_MIN]; da = [x.float() for x in bank["da"] if len(x) >= T_MIN]; lens = np.array([len(x) for x in dR]); wts = lens / lens.sum()
    orig_batch = ns["Windows"].batch; denorm, norm = ns["denormalize_input"], ns["normalize_batch"]

    def batch(self, B, rng):
        x, y, g = orig_batch(self, B, rng); T = x.shape[1]
        sel = np.nonzero(np.isin(g.numpy(), gids) & (rng.random(B) < P_))[0]
        if len(sel):
            acc, R = denorm(x[sel]); take = rng.choice(len(dR), size=len(sel), p=wts); st = [int(rng.integers(0, lens[t] - T + 1)) for t in take]
            r = torch.stack([dR[t][s:s + T] for t, s in zip(take, st)]); a_ = torch.stack([da[t][s:s + T] for t, s in zip(take, st)])
            R2 = R @ r; acc2 = acc + K_ * (R @ a_.unsqueeze(-1)).squeeze(-1)
            x = x.clone(); x[sel] = norm(acc2, R2).clamp(-6e4, 6e4)
        return x, y, g

    ns["Windows"].batch = batch
    print(f"RESIDUAL TRANSPLANT on: bank {BANK} ({len(dR)} takes, {lens.sum() / 216000:.2f} h), groups {os.environ.get('RESID_GROUPS', 'amass,bones,embody')}, share {P_}, acceleration scale {K_}", flush=True)
exec(compile(MARK + tail, str(SRC), "exec"), ns)
