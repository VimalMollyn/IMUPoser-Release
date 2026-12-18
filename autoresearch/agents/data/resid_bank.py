"""Team DATA: a bank of MEASURED sensor-against-label residuals, for the training option of six_imu_resid.py.

From a real-sensor set whose labels do not come from the sensors themselves (PRISM: optical labels) and its synthetic twin (same clips,
sensors synthesised from the labels), per take and sensor:
    dR(t) = bone(t)^T sensor(t)                 what the calibrated real sensor does that the label bone does not (rotation, bone frame)
    da(t) = bone(t)^T (acc_real(t) - acc_syn(t)) the same for the free acceleration, expressed in the bone frame (m/s^2)
Nothing of TotalCapture or DIP-IMU test enters.  Prints the size of what is stored.

  python resid_bank.py --real "<folder>/PRISM_subj00[1-4].pt" --syn "<twin folder>/PRISM_subj00[1-4].pt" --out resid_bank_prism_s1-4.pt
"""
import argparse, glob
import torch
from common import *                                             # noqa: F401,F403

ap = argparse.ArgumentParser(); ap.add_argument("--real", required=True); ap.add_argument("--syn", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
R = load_many(sorted(glob.glob(a.real))); Sy = load_many(sorted(glob.glob(a.syn))); assert R["names"] == Sy["names"], "the two sets must hold the same takes in the same order"
dR, da, names = [], [], []
for i in range(len(R["pose"])):
    bone = Sy["ori"][i].float(); n = min(len(bone), len(R["ori"][i]))
    if n < 240:
        continue
    r = bone[:n].transpose(-1, -2) @ R["ori"][i][:n].float(); acc = (bone[:n].transpose(-1, -2) @ (R["acc"][i][:n].float() - Sy["acc"][i][:n].float()).unsqueeze(-1)).squeeze(-1)
    acc[:8] = 0; acc[-8:] = 0                                      # the synthetic second difference is one-sided / zero at the ends
    dR.append(r.half()); da.append(acc.clamp(-40, 40).half()); names.append(R["names"][i])
torch.save({"dR": dR, "da": da, "names": names, "fps": 60}, a.out); allR = torch.cat([x.float() for x in dR]); allA = torch.cat([x.float() for x in da])
print(f"{len(dR)} takes, {len(allR) / 216000:.2f} h -> {a.out}")
print("orientation residual per sensor, deg (median / 90th percentile): " + "  ".join(f"{n} {float(ang(allR[::7, s]).median()):.1f}/{float(torch.quantile(ang(allR[::7, s]), 0.9)):.1f}" for s, n in enumerate(SENS)))
print("acceleration residual per sensor, m/s^2 rms: " + "  ".join(f"{n} {float(allA[:, s].pow(2).sum(-1).mean().sqrt()):.2f}" for s, n in enumerate(SENS)))
print("RESID BANK DONE")
