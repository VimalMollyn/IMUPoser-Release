# Test-time levers: protocol, written before any lever was run (16 Dec 2026, about 20:35 ET)

Written after reading the thirteen checkpoints' `final.json` (the baselines) and nothing else.

## Data roles
- **Report sets (measuring only):** `tc` = TotalCapture (45 sequences, 5 subjects), `dip` = DIP-IMU test (18 sequences, 2 subjects).
- **Selection sets (every knob is chosen here):**
  - `xs` = held-out public Xsens recordings, never trained on by any of the thirteen checkpoints: AnDy participants 909 / 9266 / 9875
    (45 trials, all frames), Emokine (63 files, all frames), Virginia Tech workers W1-W4 (22 recordings, 18,000 frames of each
    starting at a third of the recording, to bound the cost). Dataset vector asked: `nymeria` (suit-skeleton labels).
  - `dipT` = DIP-IMU train (8 subjects). Unseen by the six unadapted `s6_` checkpoints (vector `amass`); the seven joint-trained
    `jt_` checkpoints trained on it, so for them it is in-sample and is used only where stated.
  - `val` = the synthetic validation set: checks of the code only (mirroring).
- Dataset vectors on the report sets as in the runs: `amass` on TotalCapture, `dip` on DIP-IMU test for joint-trained models.

## Members (fixed now)
- TotalCapture: the six unadapted checkpoints named in the brief (`best.pt`).
- DIP-IMU test: the seven joint-trained checkpoints named in the brief (`last.pt`: their `final.json` has pick = last).
- No member is dropped or weighted. The ensemble of all members is the ensemble result. The curve against the number of members is
  the mean over all subsets of each size (a measurement, selects nothing).
- Secondary, flagged as such: the six unadapted + seven joint-trained on TotalCapture (13 members).

## Levers, candidates, rule
Rule for every knob: take the candidate with the lowest SIP on `xs`; it replaces the default only if it is at least 0.03 deg SIP
better on `xs` AND not worse on `dipT` (unadapted models) in SIP and in angular error. Otherwise the default stays. The chosen
setting is then applied once to both report sets. Rotations are always averaged as matrices and projected back (chordal mean).
1. Ensemble: no knob (above).
2. Test-time augmentation: {none (default), mirror, heading x4 (0/90/180/270 deg about gravity), mirror x heading}.
3. Windowing: {uniform stride 30 (default, the evaluator's), uniform stride 10, Hann stride 30, Hann stride 10, centre-only stride 10
   (each frame from the window in which it is central)}; plus stride 2 on one model on `xs` as a saturation check.
4. Smoothing of the output over time (Gaussian on the rotation matrices, projected): sigma in {0 (default), 0.5, 1, 1.5, 2, 3, 5} frames.
5. Label-free mounting calibration, one constant rotation per sensor per subject, estimated from all of the subject's recordings:
   self-consistency (mean rotation between the bone orientation the model predicts and the orientation the sensor reports),
   {twist about the limb axis on the four limb sensors, full rotation on the five leaf sensors} x {1, 2, 3 rounds} x
   {estimated by the scored model, by the ensemble}. Chosen on `dipT` with the unadapted models: (a) as recorded (the estimate
   should be near zero and must not hurt), (b) with a known random twist injected per subject and sensor (10 deg s.d., seed 0),
   judged by recovery of the injected twist and by SIP; and on `xs` as recorded.
   Reference only (uses labels): rotations fitted on labels through the frozen model, cross-fitted and ceiling.
6. Sensor orientations written into the output for the five bones that carry a sensor: {no (default), replace, half-way}.
   Chosen on `xs` and `dipT` like the others. (Added by me; it cannot move SIP, only the other three measures.)
- Combination: ensemble + the chosen setting of each lever, run once.

## Record
Every job's printed output is appended to `logs/` on fig3 in the order run and copied next to the report; `LOG.md` lists
every number looked at, in order, with the reason for the look.

## Amendment 1 (16 Dec 2026, about 21:15 ET; before any lever was run on the report sets)
Seen so far: baselines on the report sets (reproduced), the code checks, and the first selection job on `xs` (ensemble curve,
smoothing, sensor orientations written into the output for the six unadapted checkpoints). On `xs` the checkpoints' own error on
the bones that carry a sensor is 5-7 deg where the sensor itself is within 1.5 deg of the label bone. Two additions follow from that:
7. **Knee / elbow projection** (`tt_kin.py`): the upper leg is replaced by the orientation nearest to the prediction that makes the
   knee a hinge given the *measured* lower-leg orientation (flexion from the prediction, the constant from the subject's own
   predictions); for the elbow the one non-anatomical angle is pulled to the subject's mean. Candidates: knee {off, half, full,
   full without the constant}, elbow {off, half, full}. Chosen on `xs` and `dipT` by the same rule as the other knobs.
8. Lever 6 (sensor orientations into the output) and lever 7 are also measured with the label-free calibration of lever 5 applied
   to the sensor orientations first (needed where sensors are twisted on the limb). Chosen on `dipT` with injected twists.

## Amendment 2 (16 Dec 2026, about 21:25 ET; before any lever was run on the report sets)
Seen since amendment 1: the hinge projection on the selection sets (labels themselves are 7-8 deg off a knee hinge and 10-12 deg off
the elbow's two-axis model, so the full projection hurts; half-way helps the unadapted models only).
9. **Rebase** (`tt_kin.py rebase`): the rotation that takes the predicted lower leg / forearm onto the measured sensor orientation is
   applied to the whole limb (upper leg / upper arm too), with weight w in {0.25, 0.5, 0.75, 1}, legs and arms separately. Chosen on
   `xs` and `dipT` by the same rule; with calibrated sensor orientations where calibration is adopted.

## Amendment 3 (16 Dec 2026, about 21:30 ET; written before any calibration result was seen)
Exact rule for lever 5 (calibration), since its selection uses three sets:
- Candidates are those scored on all three selection sets (twist 1-2 rounds, full 1 round; self or ensemble estimator).
- A candidate is eligible if, with the three unadapted models, its mean SIP is not worse than no calibration by more than 0.03 deg
  on `dipT` as recorded and on `xs` as recorded.
- Among eligible candidates, the one with the lowest mean SIP on `dipT` with injected twists is adopted if it is at least 0.03 deg
  better there than no calibration. Ties within 0.03: fewer rounds, then twist before full, then self before ensemble.
- TotalCapture: applied to the six unadapted members (estimator as chosen: each member itself, or the six-member ensemble).
- DIP-IMU test: applied to the seven joint-trained members only if the same setting, run with three joint-trained models as
  estimators and scored on `xs` as recorded, is not worse than no calibration by more than 0.03 deg SIP (job `sel_cal_jt`).
For levers 6, 7 and 9 (outputs that SIP cannot see or sees only through the limb chain): lever 6 cannot change SIP by
construction, so it is judged by angular error with the same thresholds. Where calibration is adopted, levers 6 and 9 use the
calibrated sensor orientations, and their selection is repeated on `dipT` with injected twists after calibration.

## Amendment 4 (16 Dec 2026, 21:21 ET; after the `xs` rows of the rebase selection, before its `dipT` rows)
Levers 6, 7 and 9 write measured sensor orientations into the output, so on a set whose sensors sit twisted on the limb (real
mountings) they can hurt where `xs` (labels made from the same suit, sensors within 1.5 deg of the label bones) cannot show it.
Extra condition for adopting any of them: not worse (SIP; angular error for lever 6) than without the lever on `dipT` with the
injected twists of lever 5 (10 deg s.d. per limb sensor and subject), using the calibrated orientations if calibration is
adopted, raw ones otherwise (job `sel_robust`).
