"""Team DATA: DIP-IMU train cut down by SUBJECT, for a learning curve of the adaptation set (does a ninth, tenth ... subject still help?).
Writes <view>/dip_train_s2.pt (s_01-s_02), dip_train_s4.pt (s_01-s_04), dip_train_s6.pt (s_01-s_06) and the complementary
dip_train_s5678.pt (s_05-s_08), same layout as dip_train.pt.   python dip_subsets.py"""
import torch
from common import *                                             # noqa: F401,F403
d = torch.load(SETS["dip_train"][0]); V = OUT + "/six60v"
for tag, subs in (("s2", ["s_01", "s_02"]), ("s4", ["s_01", "s_02", "s_03", "s_04"]), ("s6", ["s_01", "s_02", "s_03", "s_04", "s_05", "s_06"]), ("s5678", ["s_05", "s_06", "s_07", "s_08"])):
    k = [i for i, n in enumerate(d["names"]) if subject_of(n) in subs]; o = {key: ([v[i] for i in k] if isinstance(v, list) else v) for key, v in d.items()}
    torch.save(o, f"{V}/dip_train_{tag}.pt"); print(f"dip_train_{tag}.pt: {len(k)} takes, {sum(len(p) for p in o['pose']) / 216000:.2f} h")
