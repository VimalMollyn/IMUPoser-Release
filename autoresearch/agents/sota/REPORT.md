<!-- Saved by the lead from the agent's hand-back message (sub-agents cannot write report files); text unchanged. This agent finished the task from the first team's saved experiments. -->

## Six-IMU results against published work: comparability, standings and missing techniques

**Summary.** Our scoring code matches the official TransPose / PIP scorer on the joint set, the root handling and the data preparation. It differs in four ways: we pool over frames instead of averaging over sequences, we score with look-ahead, we pick a different checkpoint or token for each test set, and we leave TotalCapture's motion capture out of training. Taken together, these make the headline numbers not comparable as quoted. On a matched protocol (online, mean over sequences, one model), DIP-IMU test is **ahead of the best published result by about 0.5–0.8°**: 12.75 on 18 sequences / 13.08 on 19, against GlobalPose 13.55, ProbIP 13.65 and PNP 13.71. TotalCapture (DIP calibration) is **behind by about 2.7°**: 12.47 against GlobalPose 9.81. Even our offline model (10.78) is about 1° behind GlobalPose online. The gap is about 4° with the official calibration (14.02 against 10.17).

### 1. Is our number comparable?

Our scorer (`scripts/2. Train/six_imu.py`, `Evaluator.seq`) uses `SIP_J=[1,2,16,17]`. It sets the root and the ignored joints `[0,7,8,10,11,20,21,22,23]` to identity in both prediction and label, as TransPose's `PoseEvaluator` does. That is the "local" SIP that PNP describes ("root joint position and orientation aligned") and that GlobalPose reports as Local. The DIP-IMU preparation copies TransPose: the same sensor mask, nearest-neighbour NaN fill, a 6-frame trim at each end, and takes still holding NaN are dropped. The TotalCapture preparation also copies TransPose: the DIP authors' calibrated pkl files with their `gt` SMPL labels, the sensor order [2,3,0,1,4,5] and per-axis acceleration-bias removal. Both run at 60 fps.

Deltas come from `autoresearch/agents/sota/results/protocol_eval.json` (keys `<model>|<set>` → `pooled` / `seqmean`) and `take_realign.json`. "offline_joint" is the joint-trained offline model. "online_joint" is `jt_d384x6_noTC_AXdirBE_tok_causal_mounttw10_90k` (SIX_IMU_SCALING.md l.5312).

| # | Difference | Published | Ours | Effect on our number |
|---|---|---|---|---|
| 1 | **Online vs offline** | All recent rows are online. PIP has 16 ms latency and no future frames; TransPose and DIP online use a few future frames (94 / 117 ms latency, PIP Table 3). | 2 s windows, about 1 s look-ahead | Flatters us by **1.2–1.4°**. DIP seqmean: offline 11.57, online 12.75. TotalCapture: 11.22 against 12.47. |
| 2 | **Pooling** | Mean of per-sequence means (TransPose `evaluate.py`; predecessor's reading of the official code) | Frames pooled | DIP 11.70 → 11.57 (**−0.13**). TotalCapture 10.95 → 11.22 (**+0.27**); pretrained model 10.55 → 10.78. |
| 3 | DIP-IMU test sequences | TransPose and PIP: 18. PNP and GlobalPose files: 19 (they keep `s_10/05`). | 18 | **+0.07** offline (11.57 → 11.64), **+0.33** online (12.75 → 13.08). `s_10/05` alone scores 13.4 offline and 19.5 online. |
| 4 | **One model for both test sets** | One DIP-fine-tuned model scores both sets (PIP §4). | DIP number from the joint model with the DIP token; TotalCapture "10.6–10.7" from the pretrained model with the AMASS token | Flatters TotalCapture by about **0.4°** (seqmean 10.78 pretrained against 11.22 joint). The token switch is itself a test-specific choice. |
| 5 | **TotalCapture motion capture in training** | TransPose's AMASS list includes TotalCapture; PIP, PNP and GlobalPose reuse that pipeline (my inference, not checked in their code). | `noTC`: excluded | **Hurts us by about 1.2°** on TotalCapture (4.8 M control, SIX_IMU_SCALING.md l.305: 12.28 without against 11.10 with). |
| 6 | TotalCapture calibration | PNP and GlobalPose report both the DIP and the official calibration; the older papers report DIP only. | DIP calibration | Same as the DIP-calibration column. With the official calibration ours is +1.95 (offline joint seqmean 13.17) against +0.46 for PNP and +0.36 for GlobalPose. Our model is unusually fragile here. |
| 7 | Ensembles | Single models | 11.21 / 10.22 are 6–7-model averages | Not comparable. Compare single models only. |
| 8 | Bias removal on TotalCapture | Body with translation | Root-fixed body | Probably negligible; not measured. |
| 9 | TotalCapture frame count | 176,249 | 176,243 | Negligible. |

Not a difference, but worth stating: take `s5_freestyle3` is 44 frames out of sync and scores 39° SIP. Realigning it lowers our pooled TotalCapture by about 0.5 (10.95 → 10.43, `take_realign.json`). It is in the published test set too, so we leave it as is. Per F5 (data REPORT), about 3° of DIP-IMU SIP is a per-take upper-arm label constant, so differences under about 0.5° on DIP are within label noise.

**Matched-protocol numbers for us** (online, seqmean, one model, DIP calibration): DIP-IMU **12.75** (18 sequences) / **13.08** (19); TotalCapture **12.47**, official calibration **14.02**. Offline, still one model: 11.57 / 11.64; TotalCapture 11.22, official 13.17. The protocol run gives no ensemble or pretrained-only figures in seqmean form, so the matched ensemble numbers are unknown. Adding about +0.23 to the TotalCapture ensemble is my guess.

### 2. Where the best published systems stand (local SIP, degrees)

| Method | DIP-IMU | TC (DIP calibration) | TC (official) | Mode | Training data | Source |
|---|---|---|---|---|---|---|
| DIP 2018 | 17.10 (offline 16.36) | 18.62 (offline 18.47) | 18.73 | online, 5 future frames | AMASS synthetic + DIP fine-tune | [PIP Table 3](https://arxiv.org/pdf/2203.08528); [PNP Table 1](https://arxiv.org/html/2404.19619) |
| TransPose 2021 | 16.68 (offline **13.97**) | 16.58 (offline 14.71) | 18.12 | online, 5 future frames | same | PIP Table 3; PNP Table 1 |
| TIP 2022 | 16.20 (16.90 re-run) | 13.22 | 15.62 | online | same | [DynaIP Table 2](https://arxiv.org/html/2312.02196v2); PNP Table 1 |
| PIP 2022 | 15.02 (15.33 re-run) | 12.93 | 14.52 | online, 16 ms | same | PIP Tables 1 and 3; PNP Table 1 |
| DynaIP* 2024 | 13.67–13.78 | — | — | real time, future frames not stated | real Xsens (AnDy, Emokine, Virginia, UNIPD, CIP) + DIP | DynaIP Tables 1 and 2 |
| DynaIP† 2024 | 14.11 | 12.42 | — | same | AMASS + DIP | DynaIP Table 8 |
| PNP 2024 | 13.71 | 10.89 | 11.35 | online, 60 fps on CPU | AMASS with realistic synthesis + DIP | PNP Table 1 |
| ProbIP 2025 | 13.65 | — | — | real time | Xsens + DIP | [ProbIP Tables 1–3](https://openaccess.thecvf.com/content/ICCV2025/papers/Kim_Probabilistic_Inertial_Poser_ProbIP_Uncertainty-aware_Human_Motion_Modeling_from_Sparse_ICCV_2025_paper.pdf) |
| **GlobalPose 2025** | **13.55** (global 13.41) | **9.81** (global 10.24) | **10.17** | online, 120 fps | AMASS with PNP synthesis + DIP fine-tune | [GlobalPose Table 1](https://arxiv.org/html/2505.05010v1) |
| GlobalPose + label smoothing 2025 | 13.50 | 7.84 | ? | real time | as GlobalPose | [arXiv 2511.22288 Table 1](https://arxiv.org/html/2511.22288) |

**Who copies whom:**
- GlobalPose Table 1 repeats PNP Table 1 row for row; only TransPose on TotalCapture DIP calibration differs (16.60 against 16.58).
- PNP re-scored the old methods on 19 DIP sequences: PIP 15.02 → 15.33, TransPose 16.68 → 17.06. Its TotalCapture DIP-calibration rows for DIP, PIP and TransPose equal PIP's own paper.
- DynaIP and ProbIP copy the "reported in their papers" values (17.10 / 16.68 / 16.20 / 15.02).
- DynaIP's own DIP figure is inconsistent: 13.67 in Table 1, 13.78 in Table 2.

**Unverified:**
- The label-smoothing paper's baselines do not match anyone's (GlobalPose 9.85 on TotalCapture, PIP 11.16 against 12.93 published), and its calibration and test split are not stated. Its 7.84 should not be treated as the bar.
- No paper states the DIP sequence count. The 19-sequence reading comes from the public PNP / GlobalPose data files the predecessor loaded.
- I did not open the TransPose, TIP or DIP papers themselves. Their numbers come via PIP, PNP and DynaIP.

**Verdict, matched protocol** (online, seqmean, single model, DIP calibration):
- **DIP-IMU:** we are **ahead by about 0.5°** on the 19-sequence set (13.08 against GlobalPose 13.55), about 0.8° on 18 (12.75). That is near F5's label-noise floor. Our training mix includes measured Xsens data, as DynaIP's and ProbIP's do.
- **TotalCapture:** we are **behind by about 2.7°** (12.47 against 9.81) with DIP calibration and about 3.9° with official calibration. About 1.2° of that is our exclusion of TotalCapture's motion capture (row 5). Even offline and with that handicap we stay about 1° behind (10.78 against 9.81).
- **Offline:** there is no recent baseline. Against TransPose offline (13.97 on DIP-IMU, 14.71 on TotalCapture) we are about 2.4° and about 3.9° ahead.

### 3. What the best systems do that we do not (top five)

| Rank | Technique | Gain the paper reports | Tried here? |
|---|---|---|---|
| 1 | Realistic IMU synthesis: ESKF-fused orientations, calibration and sliding noise, upsampled accelerations (PNP; GlobalPose reuses it) | PNP Table 2: TC official 13.12 → 11.35 (**−1.77**), DIP calibration 11.28 → 10.89 (−0.39) | Partly. The constant mount / twist is in use. Full GlobalPose simulation at a quarter of published noise gave a small gain on one seed; at full scale it was neutral to worse (memory; SIX_IMU_SCALING.md l.6693–6964). Our +1.95° official-calibration fragility, against their +0.4°, is what it fixes. |
| 2 | Gravity reconstruction / gravity as input for the pose network (GlobalPose) | GlobalPose Table 4, TC official global SIP: without gravity reconstruction 12.66, without gravity input 12.54, full 10.87 (**−1.7 to −1.8**) | Only as an oracle. Pelvis := labelled root takes TotalCapture 11.09 → 10.28 (data REPORT F1), so the ceiling on DIP calibration is about 0.8°. Not tried as a method. |
| 3 | Motion label smoothing (2511.22288) | TC: GlobalPose 9.85 → 7.84 (−2.01), PIP −0.62. DIP: −0.27 / −0.46 | **No.** Not found in SIX_IMU_SCALING.md, memory or git log (program.md lists "label smoothing on r6d" as an idea only). Its protocol is unclear (see part 2). |
| 4 | Real Xsens training data (DynaIP, ProbIP) | DynaIP Table 1: AMASS+DIP 14.41 → Xsens+DIP 13.67 (−0.74 on DIP) | **Yes.** In the current mix (`AXdir`; memory "Measured Xsens direction"). |
| 5 | Probabilistic rotation output (ProbIP, matrix Fisher) / part-based model + pseudo-velocity (DynaIP) | ProbIP Table 4: −0.73 against direct prediction. DynaIP Table 4: −1.30 (parts), −1.20 (velocity) on DIP | Part-based only in the 1–3-device work (commit 501d8f9); intermediates / velocities neutral in the 6-IMU model-type study. Matrix Fisher not tried. |

**Low value, not worth reopening:**
- Non-inertial (fictitious-force) modelling: PNP Table 2 shows −0.08 official and +0.07 DIP calibration.
- Physics optimisation: PIP §4.2 reports +0.1° SIP on TotalCapture; ours was neutral (commits b730eca, 951f497).

### Files
- No new scripts were run: no GPU or CPU jobs, no git actions.
- Existing results used: `autoresearch/agents/sota/results/protocol_eval.json` and `take_realign.json` (alongside `protocol_eval.log`), from scripts in `autoresearch/agents/sota/scripts/`.
- The predecessor's other scripts (`calib_split.py`, `root_oracle.py`, `sync_check.py`, `compare_files.py`) left no saved output, locally or on the compute box, so none of their numbers are used.
- I made one scratch copy, of the ProbIP PDF, in the session scratchpad.
