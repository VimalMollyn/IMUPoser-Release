<!-- Saved by the lead from the team's hand-back message (sub-agents could not write report files); text unchanged from the heading on. -->

# Team DATA report: which training signal is missing (six IMUs; DIP-IMU test and TotalCapture)

Reference: the 4.8 M baseline `s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k` (seed 1), its `ft_` and `jt_` runs.
- My CPU re-evaluation reproduces the logged numbers: TotalCapture 11.09, DIP-IMU test 12.36 fine-tuned / 12.13 joint.
- All analyses ran on the fig3 CPU (at most 16 threads, niced).
- Scripts: `autoresearch/agents/data/*.py`, fig3 copies in `$A=$B/agents/data`.
- Logs: `results/logs/`. JSON results: `results/`.
- SIP in degrees unless written "SIP / angular / position cm".
- Most rows use the labels. They measure headroom; they are not methods.

## 1. Findings

**F1. TotalCapture with the training data's kind of sensors: 7.93 instead of 11.09.**
- Script: `oracle_inputs.py` (`run_oracle.sh`, `logs/oracle.log`). Pretrained baseline, AMASS vector.

| TotalCapture input | SIP / angular / position cm |
|---|---|
| as recorded | 11.09 / 10.34 / 4.84 |
| one constant per subject and sensor removed | 10.68 / 9.39 / 4.62 |
| one constant per take and sensor removed | 10.40 / 8.83 / 4.36 |
| all orientations := label bones | 9.23 / 6.44 / 3.52 |
| only pelvis := label root | 10.28 |
| only forearms / lower legs / head := label bones | 10.63 / 10.89 / 11.11 |
| leaf accelerations := synthesised from labels | 10.46 |
| measured accelerations low-passed like the synthetic ones | 11.01 |
| accelerations zeroed | 22.21 |
| orientations := label bones and accelerations := synthesised | **7.93 / 6.07 / 3.11** |

- Same checkpoint, for reference: synthetic validation 7.98. The synthetic AMASS copy of TotalCapture (never trained on) scores 6.66.
- Per subject, as recorded → both replaced: s1 8.99→6.79, s2 11.36→8.21, s3 10.27→8.08, s4 13.65→9.81, s5 15.90→7.84.
- The joint model gives the same picture: 11.41 → 7.89 with both replaced.
- Sure: exact for this model, and repeats on the joint model.

**F2. The disagreement on TotalCapture is time-varying, not a constant and not a time shift.**
- Script: `mount_structure.py`. Median angle between sensor and label bone after a constant per take on both sides.
- Sensor order: L forearm, R forearm, L lower leg, R lower leg, head, pelvis.

| | after both constants | rms left |
|---|---|---|
| TotalCapture | 6.2 6.7 4.8 5.1 2.5 3.5 | 8.7 9.9 6.7 6.8 3.5 5.4 |
| DIP-IMU test | 1.8 1.8 1.6 2.0 0.4 1.1 | 2.5 2.6 2.2 3.0 0.6 1.6 |

What is left on TotalCapture after the constants:
- On the lower legs, 69–72 % of it is rotation about the vertical axis.
- Only 19–31 % is slower than 10 s.
- Pose explains 4–9 % of it.
- The best time shift is under 0.3 frames and gains only 0.2–0.3°.
- Inside 4 s chunks, after each chunk's own constant, 4.1–5.2° remain on the limbs (`dom_stats.py`). So `--mount`, which is constant per window, cannot represent it.
- Subject s5 stays 17–22° off at the forearms.

The same "left after the chunk's constant" number for the training sets:
- every synthetic set: 0
- measured Nymeria: 1.0
- AnDy and Virginia Tech: 0.5
- DIP-IMU train: 0.8–1.3

**F3. PRISM has what is missing.**
- Location: `$B/datasets/PRISM`. 6 people; real IMUs at both wrists (Apple Watch), both knees, head, pelvis and feet; optical SMPL labels.
- `prism_six_convert.py` wrote the six TransPose sites, real, calibrated with two constants per take, to `$A/six60v/spare2_prism/PRISM_subj00{1..6}.pt`. A synthetic twin of the same clips is in `spare2_prismsyn/`.
- Kept 131 takes (3.26 h); 19 dropped as more than 15° off after calibration.
- Median angle left after calibration: 5.1 6.4 3.6 3.5 1.6 5.4 (TotalCapture: 6.2 6.7 4.8 5.1 2.5 3.5).
- Lower-leg share about the vertical: 0.72 / 0.73 (TotalCapture 0.69 / 0.72).
- Acceleration correlation with the label-synthesised one: 0.92–0.97.

Baseline on PRISM, with its own labels, never trained on:

| PRISM input | SIP |
|---|---|
| real sensors | 10.14 |
| orientations := label bones | 8.40 |
| only pelvis := label root | 8.87 |
| leaf accelerations := synthesised | 9.13 |
| both | 7.13 |

- Same structure as TotalCapture.
- Label convention: the AMASS-only probe finds constants of at most 5.9°. They are written into the labels (`bake_fix.py`, `prism_target_fix.json`).
- With those labels, held-out subjects 5–6 score 9.35 (pretrained), 9.34 (joint model); their synthetic twin scores 6.85.
- Caveat: PRISM's accelerations are the dataset's low-pass-filtered ones. A sensor-texture classifier calls only 24 % of its windows "measured" (TotalCapture 99.6 %). By F1 that texture costs nothing on TotalCapture (low-passing: −0.08°). Six people; consumer watches.

**F4. Transplanting PRISM's measured residuals reproduces real-sensor difficulty.**
- Scripts: `resid_bank.py`, `resid_check.py`, `resid_check2.py`.
- Method: take the sensor-against-label rotation and acceleration differences of PRISM subjects 1–4. Apply them to synthetic sets and run the frozen baseline.
- Synthetic AMASS TotalCapture, 6.66 →
  - 9.3–9.9 with the orientation residual
  - **11.03** with orientation ×1 and acceleration ×0.5 (real TotalCapture: 11.09)
  - 13.81 at full acceleration
- PRISM s5–6 twin, 6.85 → 9.40 with the orientation residual (real s5–6: 9.35).
- So the transplant is a fair stand-in, at acceleration scale 0.5 for TotalCapture.

**F5. DIP-IMU test: sensors are not the problem; one constant per take on the upper arms is about 3°.**
- Input side (`oracle_inputs.py`, joint model): 12.13; with ideal orientations and accelerations 11.70.
- Output side (`subj_const.py`, `take_half.py`, `take_start.py`). Constant per joint with label ≈ prediction · C:

| DIP-IMU test, joint model | SIP |
|---|---|
| as is | 12.13 |
| each subject's own constants | 11.29 |
| …the same, cross-validated over takes | 12.11 |
| one constant per take, fitted on the take itself | **8.57** |
| second halves: as is → with the first-half constants | 13.91 → **10.82** |
| constants from the first 0.5–1 s (calibration pose) | no gain (12.24 / 12.36) |

- The constants sit mainly on the shoulders: 13.8° / 11.1°; the hips get 4.9° / 4.3°. They are mostly twist and change from take to take for the same person.
- A model that never saw DIP-IMU, on DIP-IMU train: per take 22.2 → 10.9; halves 22.9 → 12.6.
- `dip17.py`: every DIP label bone follows its own IMU. Upper arms 1.2° / 1.1°, upper legs 1.8–1.9° after a constant.
- Every take starts in the same label pose.
- Within one subject, the elbow-hinge direction in the upper-arm label frame varies 9–28° between takes (TotalCapture 4–8°; `hinge_const.py`).
- Two label-free fixes both failed:
  - hinge-based regression (`dip_selfcal.py`): 12.13 → 14.17
  - label twist normalisation (`dip_take.py`): 14.39
- My reading: about 3° of DIP-IMU test SIP is a per-take label calibration that six other sensors cannot see. After removing it, the model is at 8.6, near its validation level. Likely, not proven.

**F6. Nearness of training sets to the test sets** (`dom_stats.py`, `nn_cover.py`).
- **Acceleration size.** DIP-IMU test moves much harder than everything else:
  - DIP test forearms: 10.9 m/s² rms
  - DIP-IMU train: 6.5
  - AMASS: 8.4
  - Nymeria, Embody, RoMo: 2.9–3.4
- **Upper-arm label convention.** DIP test's mean upper-arm orientation is:
  - 8–9° from DIP-IMU train
  - 24–44° from all other sets, Xsens-skeleton sets included
  - TotalCapture is 4.6° from AMASS
- **Nearest neighbour in pose (median angle):**
  - DIP test to mix + DIP train: 12.5°
  - TotalCapture to mix: 10.4°
  - held-out AMASS validation: 3.5°
  - Per-frame SIP error correlates with this distance (DIP +0.69, TotalCapture +0.52). Yet TotalCapture with ideal sensors is at the validation level, so motion coverage does not limit it in aggregate.
- **Measured-vs-synthetic classifier**, trained on Nymeria's same clips (94 % vs 7 % on held-out recordings). Share of windows it calls measured:
  - TotalCapture 99.6 %, DIP test 97.6 %, DIP train 91.9 %
  - AnDy 98 %, Virginia Tech 95 %
  - RoMo 83 %, Embody 59 %, AMASS 25 %, BONES-SEED 14 %
- **Set classifier:** TotalCapture looks like measured Nymeria (0.82). DIP test: Nymeria 0.64, BONES-SEED 0.16.

**F7. Real-sensor training already narrows the real-to-ideal gap, but costs precision** (token probe, two seeds per arm, TotalCapture, AMASS vector).

| | as recorded | ideal inputs |
|---|---|---|
| measured Nymeria (AXdir) | 11.71, 11.80 | 8.26, 8.33 |
| synthetic twin (AXdsyn) | 11.83, 12.06 | 7.76, 8.02 |

- The gap shrinks from 4.06 to 3.46, but ideal-input precision gets 0.41° worse.
- Asking TotalCapture with the Nymeria vector gives 16.6, a label-convention effect. Never ask TotalCapture with it.

**F8. Real Xsens data on fig3** (hours from the cache indexes).
- Virginia Tech: 36.65 h, 16 people; held out W1–W4 (6.65 h).
- AnDy: 7.03 h, 13 people; held out 3 people (1.65 h).
- Emokine: 0.20 h, all held out.
- CIP: downloaded, not converted. About 4.6 h of Xsens MTw, spreadsheet format, labels from Xsens.
- UNIPD-BPE: 13.3 h, CC0, MVNX, sits behind a OneDrive share. Not fetched.
- All of these have sensors within about 1° of their labels. By F1–F2 they cannot carry the missing signal, and the public sets measured −0.33 to −0.41° on DIP (7 Dec).

Other datasets of the right kind (web, 16 Dec, from abstracts and repos):
- **UIP-DB** (Ultra Inertial Poser, SIGGRAPH 2024): 10 people, 200 min, six IMU+UWB nodes, OptiTrack SMPL, Google Drive link. **Needs your OK.** Node placement not confirmed.
- AnDy's Qualisys part: would need a marker-to-SMPL fit.
- EMHI: headset + lower-leg IMUs, no pelvis.
- MoVi IMU rounds: no full optical fit.
- WHIP (3-device study): watch, phone, VR head; IMUs jointly fitted into its labels; closed negative.

**F9. Checked, explain nothing:**
- Knee/elbow labels in DIP are no less hinge-like than optical ones (`hinge_noise.py`).
- TotalCapture timing: under 0.3 frames.
- Acceleration bandwidth: negligible.
- Per-subject constants on DIP: none once cross-validated.

## 2. Proposals, ranked by expected effect

All launch files are in `$A`. They use `--data $A/six60v`, a symlink view of six60 plus the new folders (`spare2_prism*`, `dip_train_dn.pt`, `dip_train_s{2,4,6}.pt`, caches built). Runs go to `ckpt_six` unless `OUTROOT` is set. Two-step CPU smoke tests of P1 and of the transplant wrapper ran clean.

**P1 (rank 1): pretrain with PRISM's measured residuals transplanted** — `P2_resid_transplant.sh <gpu> [seed]`.
- Mechanism: half of the AMASS, BONES-SEED and Embody windows get 2 s cuts of measured sensor-against-optical-label residuals (orientation ×1, acceleration ×0.5) from PRISM subjects 1–4. Labels are unchanged, so all 950 h teach inferring bones from sensors that wander as real ones do.
- Implementation: `six_imu_resid.py` wraps the unchanged trainer (`RESID_*` environment variables). The fine-tune and joint phases use the plain trainer.
- Evidence here: the transplant reproduces the frozen model's TotalCapture difficulty (11.03 vs 11.09) and held-out PRISM's (9.40 vs 9.35). The gap it targets is 3.2°.
- Prior caution:
  - GlobalPose's parametric simulation gave only 0.06–0.17° on TotalCapture. Its frame-to-frame noise (8.8°) was unlike real sensors.
  - Measured Nymeria sensors bought 0.19° and cost 0.4° of ideal-input precision (F7).
- Expected: TotalCapture −0.2 to −0.7 (guess); DIP 0 to +0.2.
- Cost: one baseline chain per seed (90k + 1.5k + 7.5k steps); two seeds needed.
- First experiment: the script with seed 1. It also scores held-out PRISM subjects 5–6. Then run `tools/xsens_heldout_eval.sh`.
- Kill if: TotalCapture is not below 10.95 (baseline 11.09 / 11.18), or held-out PRISM is not at least 0.3 better than the baseline's 9.35. Abandon if seed 2 does not repeat it, or if DIP joint gets worse than 12.4.

**P2 (rank 2): joint phase with PRISM real sensors** — `P1_prism_joint.sh <gpu>`.
- Mechanism: the baseline's 7,500-step joint phase with `--share dip:0.2,spare2:0.1`. Arm `jtPreal` uses PRISM s1–4 real sensors; arm `jtPsyn` uses their synthetic twin as the control.
- Start weights: `$A/ckpt/..._spare2init.pt`, the baseline with the unused `spare2` vector set to the AMASS vector.
- This is the direct test of whether the real-against-optical disagreement can be learned from real data.
- The adaptation-phase seed is worth only about 0.04°, so one run per arm is readable.
- Expected: TotalCapture −0.1 to −0.5 (guess); held-out PRISM −0.5 to −1.5 (guess); DIP 0 to +0.3 (risk of the public-Xsens kind).
- Cost: two joint phases plus one evaluation (`eval_P1.json` asks TotalCapture, DIP and held-out PRISM with the amass, spare2, nymeria and dip vectors).
- Pre-registered primary token for TotalCapture: spare2.
- Kill if: held-out PRISM s5–6 for `jtPreal` is not at least 0.3 below `jtPsyn` (not learnable from 4 people), or TotalCapture is not at least 0.2 below `jtPsyn`.

**P3: joint phase on DIP-train with per-take label offsets removed** — `P3_dip_denoise.sh <gpu>`.
- `dip_train_dn.pt` replaces each take's hip, collar and shoulder constant (measured against a model that never saw DIP; capped at 25°) with the mean over takes. DIP's shared convention stays.
- Expected: DIP −0 to −0.3 (guess); TotalCapture 0.
- Cost: one joint phase.
- Kill if: DIP is not at most 12.03, or angular / position error gets worse.

**P4 (diagnostic): DIP-train subject learning curve** — `P4_dip_curve.sh <gpu>`, joint phase with 2, 4 or 6 subjects.
- If the curve is flat from 4 to 8 subjects, more DIP-like adaptation data will not pay.
- Cost: three joint phases.

**P5: get UIP-DB** (needs your OK). Only if P1 or P2 pass; convert it like `prism_six_convert.py`.

**Low, with reasons:**
- Rest of the public Xsens sets: tested at −0.33 to −0.41 on DIP. A Nymeria-vector variant via symlink is untested but low.
- CIP / UNIPD-BPE: labels agree with their sensors, so they lack the missing signal.
- 17-tracker distillation: Nymeria's labels already come from those trackers, so a teacher would add nothing. There are no unlabelled six-sensor real recordings to pseudo-label. The 3-IMU distillation was null.
- Shape / height conditioning: test files carry the mean shape, and SIP is rotations.
- Mapping all sets to DIP's convention: its convention varies per take by 9–28°, and the fine-tune / joint phase already learns the mean.

## 3. Prior work checked

**Read:** memory notes on measured Xsens, Nymeria, label conventions, OmniEgoDB, RoMo, Embody, BONES-SEED, physics-tracked IMU, real wearable datasets, resampling spikes, GlobalPose synthesis, mount offsets, the 6-IMU study.

**SIX_IMU_SCALING.md sections:**
- label probe (1 Dec), DIP constants (16:08 1 Dec)
- seen-motions control (18:32 4 Dec), mount oracle / leave-one-subject-out / twist measurement (4 Dec)
- four-way (6 Dec), public Xsens hold-outs (7 Dec), `xbar` control
- light adaptation, from-scratch joint, longer joint phases
- GlobalPose simulation (12–16 Dec)

**Other notes:** NEWDATA_RESULTS (PRISM 3-device screens, residual-timing work on watches, heading), ADDITIONAL_EXPERIMENTS and BACKLOG (distillation null).

**`git log --all --grep`:** oracle, ideal sensor, nearest, domain, classifier, mirror, heading, PRISM, per-take, residual, distil, pseudo, WHIP, UIP, UNIPD, CIP, transplant.

**Found:**
- PRISM was used only at the wrists for 3 devices (screens neutral).
- WHIP was closed negative for DIP in the 3-device study.
- Parametric noise / simulation was tested and gave small gains.
- Measured Nymeria with loose SMPL-fit labels (sensors 6–12° off) gave TotalCapture 11.97 vs 11.76 with suit labels. That is a caution for P1/P2: the disagreement there was fit error, not real-against-optical.
- Not found anywhere: a six-sensor PRISM conversion, a measured-residual transplant, the per-take DIP label analysis, UIP-DB.

**Housekeeping:** `$A` holds 4.3 GB (prediction files and PRISM data). `$A/ckpt/smoke_*` can be deleted.

Sources (web): [UIP paper](https://arxiv.org/abs/2404.19541), [UIP repo](https://github.com/eth-siplab/UltraInertialPoser), [EMHI](https://arxiv.org/abs/2408.17168v1), [CIP Zenodo](https://zenodo.org/records/5801928), [UNIPD-BPE](https://doi.org/10.3390/DATA7060079), [AnDy](https://zenodo.org/records/3254403), [MoVi](https://arxiv.org/pdf/2003.01888).
