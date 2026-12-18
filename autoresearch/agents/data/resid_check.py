"""Team DATA: does the baseline react to the PRISM residual transplant as it reacts to TotalCapture's real sensors?  Inference only.
The synthetic AMASS TotalCapture set (never trained on; same motions as the test) is scored by the frozen baseline as it is, and with
PRISM's measured residuals put on its sensors (orientation only / acceleration only / both; residuals from PRISM subjects 1-4).
If the transplant is a fair stand-in for what real sensors do, the score should move from the synthetic level towards the real one."""
import numpy as np, torch
from common import *                                             # noqa: F401,F403
C_ = CK + "/s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k/best.pt"; ck = torch.load(C_, map_location="cpu"); cfg = ck["cfg"]; model = S.build(cfg, cfg["T"]); model.load_state_dict(ck["state_dict"]); model.eval()
ev = S.Evaluator(torch.device("cpu")); bank = torch.load(OUT + "/resid_bank_prism_s1-4.pt"); dR = [x.float() for x in bank["dR"]]; da = [x.float() for x in bank["da"]]; rng = np.random.default_rng(0)
d = torch.load(D + "/amass/TotalCapture.pt"); g = S.GROUPS.index("amass")
def resid(n):
    r, a_ = [], []; got = 0
    while got < n:                                                # consecutive pieces of random takes until the sequence is covered
        t = int(rng.integers(len(dR))); m = min(len(dR[t]), n - got); s0 = int(rng.integers(0, len(dR[t]) - m + 1)); r.append(dR[t][s0:s0 + m]); a_.append(da[t][s0:s0 + m]); got += m
    return torch.cat(r), torch.cat(a_)
for var in ("as is", "orientation residual", "acceleration residual", "both"):
    tot = {"n": 0, "sip": 0.0, "ang": 0.0, "pos": 0.0}
    for i in range(len(d["pose"])):
        acc, ori, pose = d["acc"][i].float(), d["ori"][i].float(), d["pose"][i].float(); r, a_ = resid(len(acc))
        o2 = ori @ r if var in ("orientation residual", "both") else ori; a2 = acc + (ori @ a_.unsqueeze(-1)).squeeze(-1) if var in ("acceleration residual", "both") else acc
        p = S.predict(model, S.normalize_input(a2, o2), cfg["T"], cfg["T"] // 4, torch.device("cpu"), g=g); q = ev.seq(p, ori[:, 5], pose, False)
        for k in tot:
            tot[k] += q[k]
    print(f"AMASS TotalCapture (synthetic sensors), {var:22s}: SIP {tot['sip'] / tot['n']:.2f} ang {tot['ang'] / tot['n']:.2f} pos {100 * tot['pos'] / tot['n']:.2f}", flush=True)
print("RESID CHECK DONE")
