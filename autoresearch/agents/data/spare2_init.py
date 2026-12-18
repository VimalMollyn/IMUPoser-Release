"""Team DATA: a copy of a pretrained --tok checkpoint in which the dataset vector `spare2` (never trained) starts as a copy of the
AMASS vector, so that a set added under spare2 (PRISM: real sensors, optical labels brought to the AMASS convention) begins from the
model's AMASS behaviour instead of from the all-zero vector.   python spare2_init.py <run>/best.pt <out.pt>"""
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu"); sd = ck["state_dict"]; k = [n for n in sd if n.endswith("tok.weight")]; assert len(k) == 1, k
GROUPS = ["amass", "nymeria", "bones", "embody", "romo", "dip", "spare1", "spare2"]
w = sd[k[0]]; print("norms of the dataset vectors:", {g: round(float(w[i].norm()), 3) for i, g in enumerate(GROUPS)})
w[GROUPS.index("spare2")] = w[GROUPS.index("amass")].clone(); torch.save(ck, sys.argv[2]); print("wrote", sys.argv[2])
