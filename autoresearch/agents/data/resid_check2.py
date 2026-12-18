"""Team DATA: resid_check.py with the acceleration scale as a variable, on two synthetic sets: AMASS TotalCapture (never trained on) and
PRISM's synthetic twin of the held-out subjects 5-6 (whose REAL version scores 9.64 with the same model).  Residuals from PRISM subjects 1-4.
   python resid_check2.py"""
import glob, numpy as np, torch
from common import *                                             # noqa: F401,F403
C_ = CK + "/s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k/best.pt"; ck = torch.load(C_, map_location="cpu"); cfg = ck["cfg"]; model = S.build(cfg, cfg["T"]); model.load_state_dict(ck["state_dict"]); model.eval()
ev = S.Evaluator(torch.device("cpu")); bank = torch.load(OUT + "/resid_bank_prism_s1-4.pt"); dR = [x.float() for x in bank["dR"]]; da = [x.float() for x in bank["da"]]; g = S.GROUPS.index("amass")
sets = {"AMASS TotalCapture (synthetic)": load_many([D + "/amass/TotalCapture.pt"]), "PRISM subj 5-6 synthetic twin": load_many(sorted(glob.glob(OUT + "/six60v/spare2_prismsyn/PRISM_subj00[56].pt")))}
for sn, d in sets.items():
    for ko, ka in ((0, 0), (1, 0), (1, 0.25), (1, 0.5), (0.5, 0.25)):
        rng = np.random.default_rng(0); tot = {"n": 0, "sip": 0.0, "ang": 0.0, "pos": 0.0}
        for i in range(len(d["pose"])):
            acc, ori, pose = d["acc"][i].float(), d["ori"][i].float(), d["pose"][i].float(); n = len(acc); r, a_ = [], []; got = 0
            while got < n:
                t = int(rng.integers(len(dR))); m = min(len(dR[t]), n - got); s0 = int(rng.integers(0, len(dR[t]) - m + 1)); r.append(dR[t][s0:s0 + m]); a_.append(da[t][s0:s0 + m]); got += m
            r = torch.cat(r); a_ = torch.cat(a_)
            if ko != 1:                                           # scale the rotation residual (slerp from identity)
                w = S.M.rotation_matrix_to_axis_angle(r.reshape(-1, 3, 3)) * ko if ko else torch.zeros(len(r) * 6, 3); r = S.M.axis_angle_to_rotation_matrix(w).view(-1, 6, 3, 3)
            o2 = ori @ r; a2 = acc + ka * (ori @ a_.unsqueeze(-1)).squeeze(-1)
            p = S.predict(model, S.normalize_input(a2, o2), cfg["T"], cfg["T"] // 4, torch.device("cpu"), g=g); q = ev.seq(p, ori[:, 5], pose, False)
            for k in tot:
                tot[k] += q[k]
        print(f"{sn:32s} orientation residual x{ko:<4} acceleration residual x{ka:<4}: SIP {tot['sip'] / tot['n']:.2f} ang {tot['ang'] / tot['n']:.2f} pos {100 * tot['pos'] / tot['n']:.2f}", flush=True)
print("RESID CHECK2 DONE")
