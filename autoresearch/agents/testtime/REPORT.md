<!-- Saved by the lead from the team's hand-back message (sub-agents could not write report files); text unchanged from the heading on. -->

# REPORT.md — Test-time levers on the existing 6-IMU checkpoints (team C)

Everything here is inference on finished checkpoints; no pose model was trained.
- **Code:** `tt.py`, `tt_cal.py`, `tt_kin.py`, run through `job.sh` (GPU 4, one job at a time, capped below free memory minus 600 MiB, at most 2.6 GB) or `jobcpu.sh` (16 threads).
- **Protocol:** `PROTOCOL.md`, written before any lever was run, plus amendments 1–4. All four were written after seeing selection-set results only, never report-set results.
- **Decisions:** `DECISIONS.md`, written at 22:12 ET before the report-set run. The configuration is in `final_config.json`.
- **Record:** `LOG.md` lists every number looked at, in order. All logs are in `logs/` and all results in `results/*.json`.

## 0. Setup

**Members.**
- TotalCapture: the six unadapted `s6_*` checkpoints, `best.pt`, dataset vector amass.
- DIP-IMU test: the seven joint-trained `jt_*` checkpoints, `last.pt` (their `final.json` reports the last step), dataset vector dip.
- No member was dropped or weighted.

**Reproduction.** I re-scored all 13 checkpoints on both report sets (`job.sh 01_repro repro`). The largest difference to `final.json` is 0.0002° in SIP and angular error, and 0.000 cm in position and mesh.

**Selection data.** Every knob was chosen here; the report sets were used for measuring only.
- `xs`: held-out public Xsens recordings that none of the checkpoints trained on, 780,221 frames, dataset vector nymeria.
  - AnDy participants 909, 9266 and 9875 (45 trials)
  - all 63 Emokine files
  - Virginia Tech workers W1–W4: 18,000 frames of each recording, starting a third of the way in
- `dipT`: DIP-IMU train (8 subjects). Unseen by the unadapted models; the joint-trained models trained on it.
- `valp`: synthetic validation data, used for code checks and a calibration-recovery test.

**Rule.**
- Adopt the candidate with the lowest SIP on `xs`, only if it is at least 0.03° better there than the default.
- It must also be not worse (strictly) on `dipT` with the unadapted models, in both SIP and angular error.
- Levers that write measured orientations into the output must also not be worse on `dipT` with injected 10° twists (amendment 4).
- Calibration had its own rule (amendment 3).

## 1. Findings

All runs below come from one command: `cd $B/agents/testtime && ./job.sh 15_final final --arg @$B/agents/testtime/final_config.json`.
- "Mean single" is the mean of the members scored one at a time.
- "Δ" is the paired difference to the mean single model, frame-weighted, with a bootstrap 95 % interval over sequences.
- Each row shows the best selection candidate of that lever. Levers not adopted were measured on their own anyway, but are not in the combination.

### TotalCapture (6 unadapted members)

SIP °, angular °, position cm, mesh cm.

| row | SIP | angular | position | mesh | Δ SIP [95 %] | where the knob was chosen |
|---|---|---|---|---|---|---|
| mean single (as is) | 10.68 | 10.17 | 4.63 | 5.25 | – | – |
| **ensemble of 6** | **10.22** | **9.91** | **4.45** | **5.05** | **−0.47 [−0.52, −0.42]** | no knob (all members) |
| mirror × heading-4 augmentation | 10.36 | 10.26 | 4.54 | 5.15 | −0.32 [−0.40, −0.25] | `xs` best; not adopted (`dipT` +0.011) |
| windows, uniform stride 10 | 10.65 | 10.16 | 4.62 | 5.24 | −0.03 [−0.04, −0.03] | `xs` best; not adopted (<0.03) |
| smoothing, σ = 3 frames | 10.61 | 10.14 | 4.60 | 5.24 | −0.07 [−0.10, −0.05] | `xs` best; not adopted |
| label-free calibration (twist, 1 round) | 10.67 | 10.22 | 4.62 | 5.25 | −0.01 [−0.04, +0.01] | `dipT`-injected; not adopted |
| measured sensor orientations written into the output | 10.68 | **10.81** | 4.62 | 5.25 | angular +0.64 [+0.40, +0.88] | `xs` and `dipT`; adopted |
| knee projection 0.5 | **11.57** | 10.32 | 4.69 | 5.30 | **+0.89 [+0.75, +1.03]** | `xs` and `dipT`; adopted |
| combination (ensemble + knee + sensor orientations) | 11.16 | 10.79 | 4.53 | 5.12 | +0.48 (vs the ensemble +0.95) | pre-registered |
| ensemble of all 13 (secondary) | 10.27 | 10.06 | 4.45 | 5.05 | −0.41 | – |

Label-based reference for the mounting rotations: one rotation per sensor and subject, fitted on labels through the frozen model, with 300 Adam steps (`oracle`).

| model | as is | twist, other sequences | twist, ceiling | full rotation, other sequences | full rotation, ceiling |
|---|---|---|---|---|---|
| `s6_d384x6_BER_180k_s2` | 10.55 / 10.15 | 10.39 / 9.53 | 10.35 / 9.45 | 10.18 / 9.29 | 10.02 / 8.98 |
| `s6_d512x8_BER_90k` | 10.68 / 10.13 | 10.53 / 9.57 | 10.50 / 9.51 | 10.29 / 9.39 | 10.11 / 9.10 |

(SIP / angular.)

### DIP-IMU test (7 joint-trained members)

| row | SIP | angular | position | mesh | Δ SIP [95 %] |
|---|---|---|---|---|---|
| mean single (as is) | 11.62 | 6.07 | 3.86 | 4.64 | – |
| **ensemble of 7 (= the combination)** | **11.21** | **5.79** | **3.70** | **4.47** | **−0.41 [−0.51, −0.33]** |
| mirror × heading-4 augmentation | 12.17 | 6.12 | 3.88 | 4.59 | +0.55 [−0.17, +1.15] |
| windows, stride 10 | 11.60 | 6.06 | 3.86 | 4.64 | −0.01 |
| smoothing, σ = 3 | 11.60 | 6.16 | 3.87 | 4.66 | −0.02 (angular +0.09) |
| sensor orientations written into the output | 11.62 | 6.03 | 3.87 | 4.67 | angular −0.05 [−0.19, +0.10] |
| knee projection 0.5 | 12.00 | 6.14 | 3.94 | 4.70 | +0.38 [+0.09, +0.66] |
| label-free calibration | 11.61 | 6.16 | 3.86 | 4.64 | −0.01 (angular +0.09) |

Label-based reference on DIP-IMU test (SIP / angular):
- `jt_d512x8_s2`: 11.51 / 6.11 → full rotation, other sequences 11.52 / 6.72; ceiling 11.37 / 6.63.
- `jt_d384x6_BE_360k`: 11.56 / 5.95 → 11.67 / 6.79; ceiling 11.46 / 6.80.
- There is no calibration headroom on DIP-IMU.

### Ensemble scaling

Mean SIP over all member subsets of size k:

| k | TotalCapture | DIP-IMU test |
|---|---|---|
| 1 | 10.684 | 11.618 |
| 2 | 10.408 | 11.384 |
| 3 | 10.313 | 11.304 |
| 4 | 10.265 | 11.264 |
| 5 | 10.236 | 11.239 |
| 6 | 10.216 | 11.223 |
| 7 | – | 11.211 |

- `xs` shows the same shape: 12.94 → 12.55 (six unadapted members) and 12.46 → 12.07 (seven joint-trained members).
- The fit G∞(1 − 1/k) predicts the 6- and 7-member gains within 0.01. Its limits are about 10.13 and 11.15: an unlimited ensemble of these kinds adds only about 0.07°.
- Two-member gain over the pair's mean, by kind of pair (TotalCapture / DIP-IMU / `xs`):
  - different data mix (with vs without RoMo): 0.32 / 0.29 / 0.27–0.31
  - seeds: 0.22 / 0.20 / 0.18–0.20
  - sizes: 0.23 / 0.21 / 0.19
- Every subject gets better:
  - TotalCapture s1–s5: 8.97 → 8.49, 10.90 → 10.47, 10.09 → 9.64, 11.88 → 11.20, 15.35 → 14.99
  - DIP-IMU s_09 / s_10: 11.73 → 11.27, 11.51 → 11.16
- It is not a constant-shift artefact. On `xs`, after removing each wearer's own constant rotations, the gain stays: −0.38 versus −0.39 raw (`14_shift.log`).

### Selection evidence (from `DECISIONS.md`)

**Augmentation.**
- Mirrored input, mirrored back, is much worse: +1.3 SIP on `xs`, +0.55 on `dipT`, +1.8 on synthetic validation (5.77 → 7.57).
- The mirroring code checks out: mirrored synthetic sensors match the mirrored pose's bones to 0.08°.
- So the models are strongly left-right asymmetric.
- Averaging plain and mirrored gives about 0.
- Heading-4 on `xs`: −0.10 and −0.14 (one model per family). Mirror × heading-4: −0.13 and −0.14.

**Windows.**
- On `xs`, a single window scores 13.4 at its edges and 13.07 at its centre. The stride-30 average of overlapping windows scores 12.78, so the overlap average is already a self-ensemble.
- Stride 10 or 2: −0.02. Hann weights: +0.06 to +0.09. Centre frames only: +0.17 to +0.23.

**Smoothing.** At most −0.02 on `xs`. Jitter falls from 11 to 0.4 at σ = 3 frames, below the labels' 3.7 (over-smoothed).

**Calibration (self-consistency: the mean rotation from predicted bone to measured sensor, per subject).**
- On synthetic data it recovers injected twists: slope 0.96 after 3 rounds, residual 2° of 9°. SIP moves only −0.08 there, because injected twists cost these models only 0.1 SIP.
- On real data its estimates are spurious and grow with each round: 2–5° on `xs`, 5–10° on `dipT`.
- Every candidate was worse:
  - `dipT` as recorded: SIP +0.11 to +0.31, angular +0.9 to +1.7
  - `dipT` with injected twists: SIP +0.01 to +0.17
  - `xs`: SIP +0.06 to +0.10

**Sensor orientations written into the output (judged by angular error).**
- `xs`: −2.48 for the unadapted models, −0.38 for the joint-trained models.
- Amendment-4 check, unadapted models: 12.30 → 11.84, so adopted for TotalCapture.
- Amendment-4 check, joint-trained models: 5.58 → 6.27, so not adopted for DIP-IMU.

**Knee and elbow projection.**
- The labels themselves are 7–8° off a knee hinge.
- Knee at 0.5, unadapted models: −0.21 on `xs`, −0.30 on `dipT`, and it also passed amendment 4 (23.77 → 23.61). It survives removing each wearer's constants (−0.33). So it was adopted for TotalCapture.
- Knee at 0.5, joint-trained models: +0.12 on `xs`, so not adopted for DIP-IMU.
- Elbow: always worse.

**Rebase (hang the predicted limb on the measured lower leg or forearm).**
- Legs at 0.5: −0.52 on `xs` but +0.34 on `dipT`, so not adopted.

### Why the "follow the sensors" levers failed on TotalCapture

This is a post-hoc diagnostic (`18_diag_sensors.log`); it uses labels and chose nothing. Mean angle between the measured sensor and the label bone, both relative to the pelvis:

| set | measured sensor vs label bone | ensemble's own error on that bone |
|---|---|---|
| `xs` | 1.4–1.5° | 4.8–7.1° (unadapted models) |
| DIP-IMU train | 2.2–3.9° | – |
| DIP-IMU test | 1.4–3.3° | about the same |
| TotalCapture | 10–15° (constant part per subject 4.5–11.7°, remainder 9–12° per frame) | 9.0–13.7° |

- On TotalCapture the measured sensors are further from the labels than the model's own prediction.
- Both selection sets build their labels from the same sensors, so they could not reveal this.

### Process notes
- The strict "not worse" rule kept the augmentation out (+0.011 on `dipT`). The −0.32 on TotalCapture cannot be claimed: it reverses on DIP-IMU (+0.55).
- One bug: a variant named twice was cached twice over and crashed the robustness job. I removed the three doubled cache files and fixed the code before the rerun. No reported number used the bad files.
- The prediction cache (20 GB) is still on fig3 at `$B/agents/testtime/cache`. It can be regenerated and is safe to delete.

## 2. Proposals, ranked

1. **Report the all-member ensemble as the standard number, next to the single-model numbers.**
   - Expected gain: −0.4 to −0.5 SIP, −0.27 to −0.29 angular, −0.17 to −0.20 cm mesh, on both sets (measured).
   - Cost: 6–7× inference. Two members give about 60 % of the gain, four give about 85 %.
   - For future members, pick different data mixes rather than seeds.
2. **Do not adopt** augmentation, smoothing (except σ ≈ 1 if lower jitter is wanted), denser strides, Hann weights, self-consistency calibration, sensor orientations written into the output, or kinematic projections. The last two depend on how well a dataset's labels agree with its sensors, and differ in sign between benchmarks.
3. **What needs training.** These are guesses unless stated otherwise.
   - (a) Members trained for diversity (different data mixes) could raise the ensemble ceiling: maybe +0.1.
   - (b) Distilling the ensemble into one model would save the inference cost.
   - (c) Left-right mirror augmentation in training: the models are 1.3–1.8 SIP worse on mirrored motion. The gain is unknown; worth one A/B test.
   - (d) Calibration must be learned, for example a MountNet-style estimator trained on synthetic mountings. Its headroom on TotalCapture is only about 0.38 cross-fitted for these twist-trained models (it was 0.91 for the older 4.8 M model), and none on DIP-IMU.
   - Even taken together, test-time levers will not move SIP by ≥0.5° beyond the ensemble.

## 3. Prior work checked

**Memory notes:** the MEMORY index, mount-offset-headroom, offline-fit-floor, accuracy-only-objective, imu-consistency-campaign-verdict.

**`SIX_IMU_SCALING.md`**, searched for ensembl, mirror, flip, hinge, stride, Hann, smooth, heading, selfcal, other subjects, ceiling, twist. Found:
- 2 Dec, `six_blend.py`: window blending on a 4.8 M model, scored on the test sets. Accuracy within ±0.07; Hann weights cut jitter by 1.1–1.7.
- 4 Dec, `six_mount_oracle.py`: per-subject rotations on TotalCapture for the 4.8 M, 918 h model: 11.95 → 11.41 (shared) / 11.04 (other sequences) / 10.71 (ceiling). The TotalCapture forearm sensors are twisted −11° and −7°. DIP-IMU sensors are aligned.
- 5 Dec, `six_selfcal.py`: label-free calibration 11.95 → 11.72 (plain model) and 11.26 → 11.18 (mounting-trained model).
- `six_twist_scan.py`: a fixed 8–10° forearm twist, chosen on TotalCapture.

**`git log --all --grep`:** no 6-IMU ensemble or mirror test-time augmentation before. Mirror appears only as BONES-SEED mirrored training data in the 3-sensor work. Hinge appears only in the label-constants check.

**3-sensor campaign:**
- Ensembles were the main lever there. Same-recipe extra seeds did not help.
- Chordal vs 6D averaging differed by −0.01 (I used chordal).
- Stride and heading test-time augmentation were neutral; output smoothing was closed (no gain).
- A learned estimator (MountNet v2) beat self-calibration.
- The IMU-consistency fine-tune reversed on the report split. Its constant-shift rule was applied here: the ensemble and knee gains survive it.

**New here:** 6-IMU ensembles and their scaling; test-time augmentation; self-consistency calibration with a recovery test and label-based ceilings on the current checkpoints; sensor-orientation and hinge levers; TotalCapture's per-frame disagreement between sensors and labels.
