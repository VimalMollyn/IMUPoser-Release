# Reward tuning for sparse-IMU pose estimation (IMUPoser, 1–3 devices)

Question (user brief, 2026-11-27): does the reward-tuning recipe of "Tuning computer vision models with task rewards"
(arXiv 2302.08242: REINFORCE on an already-trained model, a second sample as the baseline, tiny constant learning
rate, no regularisation) help IMUPoser-style pose estimation, and does it add anything over the same term used as an
ordinary loss?

## Setup
- **Base model:** the public IMUPoser generalist (2-layer bidirectional LSTM, all 24 device combinations, 6D rotations),
  trained with the original recipe on the 17 original AMASS training sets (`baseline_original_only`, epoch 11).
- **Evaluation:** DIP-IMU test (real Xsens) and the collected IMUPoser recordings, report participants 3–10 (real
  phone / watch / earbud); all 24 combinations, averaged within 1, 2 and 3 devices. Official IMUPoser convention (root,
  ankles, feet, wrists, hands set to identity). `scripts/3. Evaluation/eval_reward_tune.py`.
  "motion" = predicted joint speed / labelled joint speed (1 = as lively as the labels, lower = damped / hedged).
- **Tuning data:** the base model's own training set (synthetic IMU from AMASS), all combinations, 256 sequences per step.
- Code: `scripts/2. Train/reward_tune.py`, `gen_pretrain.py`, `src/imuposer/models/gen_poser.py`.

## Part A — the shortcut the brief started with: regressor + fitted Gaussian (10,000 steps, lr 1e-6, one seed)
Sampling head: Gaussian around the regressor's output, one sigma per output dimension fitted by maximum likelihood
(mean 0.079 in 6D units); REINFORCE per frame, two samples; Adam; only the 15 scored joints are sampled for the pose
rewards. TAIHRI's constants are not in the paper: threshold = Huber width = 10 cm, temperature (10 cm)², blend 0.5.

Joint error (cm) / SIP (°), 1 · 2 · 3 devices. **All numbers below are from completed runs.**

| run | DIP-IMU test, joint | DIP SIP | IMUPoser report, joint | IMUPoser SIP | motion (IMUPoser) |
|---|---|---|---|---|---|
| untuned base | 14.02 · 11.75 · 10.01 | 35.1 · 31.2 · 28.4 | 13.47 · 11.69 · 9.80 | 28.7 · 24.7 · 21.0 | 0.64 · 0.71 · 0.80 |
| 1 −joint error, REINFORCE | 14.46 · 12.10 · 10.20 | 35.5 · 31.6 · 28.6 | 14.18 · 12.13 · 9.98 | 30.4 · 25.5 · 21.0 | 0.63 · 0.71 · 0.79 |
| 1 −joint error, as a loss | 14.70 · 12.20 · 10.19 | 36.0 · 31.9 · 28.6 | 14.50 · 12.41 · 10.21 | 31.4 · 26.3 · 21.6 | 0.65 · 0.74 · 0.82 |
| 2a joints within 10 cm, REINFORCE | 14.26 · 11.95 · 10.20 | 34.9 · 31.1 · 28.4 | 13.74 · 11.74 · 9.75 | 29.3 · 24.6 · 20.4 | 0.63 · 0.70 · 0.79 |
| 2b TAIHRI blend, REINFORCE | 14.30 · 12.03 · 10.18 | 35.1 · 31.4 · 28.5 | 13.95 · 11.92 · 9.83 | 29.8 · 25.0 · 20.6 | 0.63 · 0.71 · 0.79 |
| 3 IMU consistency, REINFORCE | 13.28 · 11.36 · 9.79 | 33.0 · 30.0 · 27.4 | 12.54 · 10.77 · 9.06 | 26.2 · 22.3 · 18.8 | 0.60 · 0.68 · 0.77 |
| 3 IMU consistency, as a loss | **12.70 · 11.04 · 9.45** | **32.2 · 29.6 · 27.1** | **10.58 · 9.64 · 8.67** | **21.5 · 19.9 · 18.3** | 0.43 · 0.58 · 0.70 |

Held-out synthetic AMASS (ACCAD + MPI_HDM05), joint error cm, step 0 → 10,000: base 12.02 · 10.15 · 8.71; −joint error
REINFORCE 11.90 · 9.99 · 8.54, as a loss 11.84 · 9.90 · 8.42; within-10-cm 11.89 · 9.99 · 8.55; TAIHRI 11.89 · 9.99 · 8.54;
IMU consistency REINFORCE 11.84 · 10.01 · 8.60, as a loss 12.25 · 10.34 · 8.86 (best 11.74 · 9.91 · 8.49 at step 2,000).

What this says (shortcut policy only):
1. **The loop works** — every reward rises under REINFORCE — but with this policy REINFORCE is a slower version of the
   plain loss: at equal steps the loss arm moves 2–3× further, in the same direction, on both rewards that have a loss arm.
2. **Label-based rewards do not transfer.** More synthetic supervision at this point improves held-out synthetic data and
   makes both real sets worse (−joint error as a loss: 13.47 → 14.50 cm for one device on the IMUPoser recordings). The
   thresholded reward does the least harm but no good, and least of all with one device — the opposite of the hypothesis.
3. **IMU consistency is the one reward that helps on real data, and by a lot**: one device on the IMUPoser recordings
   13.47 → 10.58 cm and 28.7 → 21.5° SIP as a loss (REINFORCE gets about a third of that in the same steps); every one of
   the 24 combinations and every joint improves, on both real sets. On held-out SYNTHETIC data the same run gets worse
   after step 2,000 — synthetic validation is the wrong judge for this reward.
4. It does not de-hedge: the consistency-tuned model moves less (motion 0.64 → 0.43 for one device) and is smoother.
   None of the rewards changes the damping of the label-based arms (0.63–0.65).
5. **The IMU gain is not a side effect of damping or of ignoring accelerations** (controls on the untuned model, IMUPoser
   report participants, joint cm 1 · 2 · 3 devices; base 13.47 · 11.69 · 9.80): accelerations removed 14.50 · 12.95 · 10.99
   (worse); output box-smoothed over 9 frames 13.46 · 11.69 · 9.81 (unchanged, motion 0.47), over 25 frames
   13.71 · 12.08 · 10.36 (worse, motion 0.23).
6. **It is still improving at 10,000 steps on the IMUPoser recordings** (one device, as a loss: 13.47 → 12.82 at step
   2,000 → 11.62 at 5,000 → 10.58 at 10,000; sensor mismatch 10.6° → 8.0° → 5.8° → 3.9°) and flattening on DIP
   (14.02 → 13.47 → 12.92 → 12.70). REINFORCE: 13.47 → 13.07 at 5,000 → 12.54 at 10,000.
Open: where does it peak (10× learning rate runs)? reward design variants (tolerance, mount-invariant angular velocity,
anchor, tuning on unlabelled real recordings).

## Correction to Part A (28 Nov): the runs above tuned with the regressor's input dropout switched off
The original regressor trains with 20 % dropout on its input; Part A set it to zero while tuning, and the first
generative model (Part B) had none. Three checks, joint error in cm for 1 · 2 · 3 devices:
- **Continue-training control** (original loss, lr 1e-6): dropout off, DIP 14.02 → 14.65 (2,000 steps) → 14.93 (10,000),
  report split 13.47 → 14.31 → 14.58; dropout on, 14.28 and 13.79 at 2,000 steps. Held-out synthetic data does not
  show it (12.02 → 11.94 off, 12.05 on). So most of the "label rewards hurt real data" reading of Part A is the missing
  dropout: every label-reward arm (DIP 14.26–14.70) is better than the dropout-off control it should be compared with.
- **Noise floor**: the original run's own checkpoints (epochs 7, 9, 11; validation loss 0.02779, 0.02789, 0.02770)
  score 13.97 · 11.99 · 10.16, 14.45 · 12.17 · 10.26 and 14.02 · 11.75 · 10.01 on DIP. Differences below about 0.4 cm
  on real data are checkpoint noise for this model.
- **IMU-consistency loss is not an artefact of it**: with dropout on it reaches 13.26 · 11.23 · 9.60 (DIP) and
  12.44 · 10.70 · 9.00 (report split) at 2,000 steps, ahead of the dropout-off run at the same step (12.82 on the
  report split, one device).
Reruns with dropout on (lr 1e-6, 5,000 steps; control and IMU loss to 10,000) are in progress; the table above stays
as the dropout-off record.

More IMU-consistency results (dropout off, 1 · 2 · 3 devices, DIP | report split):
| variant | DIP test | IMUPoser report split | motion (1 dev, DIP) |
|---|---|---|---|
| untuned base | 14.02 · 11.75 · 10.01 | 13.47 · 11.69 · 9.80 | 0.49 |
| loss, synthetic data, lr 1e-6, 10k steps | 12.70 · 11.04 · 9.45 | 10.58 · 9.64 · 8.67 | 0.43 |
| loss, synthetic data, lr 1e-5, 10k steps | 13.11 · 11.62 · 10.10 | 10.43 · 9.94 · 9.31 | 0.27 |
| REINFORCE, synthetic data, lr 1e-5, 10k steps | 14.05 · 12.73 · 11.32 | 10.93 · 10.42 · 9.84 | 0.30 |
| **loss on unlabeled real recordings (DIP train), lr 1e-6, 5k steps** | **12.31 · 10.58 · 9.07** | 10.99 · 9.69 · 8.58 | 0.42 |
Ten times the learning rate overshoots: sensor mismatch falls to 1–5 deg, the output is damped (motion 0.27–0.30) and
DIP gets worse again. Tuning on unlabeled real recordings is the best version: better on DIP in half the steps, it
carries over to a different dataset, and held-out synthetic accuracy is unchanged (11.87 · 10.08 · 8.72).

## Part B — a properly pretrained generative model (in progress)
User direction: train a generative IMUPoser properly first, then reward-tune that. `GenPoser` = per-body-part mixture
density model (4 components, input-dependent weights and widths), trained by maximum likelihood from the regressor.
- Pretraining (held-out AMASS, 1 · 2 · 3 devices): likelihood 0.71 → 1.60 nats per dimension by step 3,000 and flat since
  (1.62 at step 6,000, the checkpoint used for tuning; a single-Gaussian model with input-dependent widths reaches 1.20
  at step 5,000). Committed read-out 12.73 · 10.48 · 8.92 cm at step 8,000 (regressor 12.70 · 10.65 · 9.20), mixture
  mean 12.59 · 10.36 · 8.83, best of 8 samples 11.68 · 9.67 · 8.36. Still hedged: motion 0.64 (mode) / 0.58 (mean) for
  one device. The committed read-out switches components from frame to frame (jitter 1.11 against 0.47).
- Pilot (within-10-cm reward, REINFORCE, lr 1e-5, from the step-3,000 checkpoint, held-out AMASS): joint error
  12.09 · 10.02 · 8.47 → 11.75 · 9.84 · 8.37 in 2,500 steps, reward 0.627 → 0.639 for one device, and the frame-to-frame
  switching disappears within 500 steps (jitter 1.11 → 0.51). Not yet evaluated on real data.
- First results on real data (this base was trained WITHOUT input dropout, see the correction above; mode read-out,
  1 · 2 · 3 devices, lr 1e-5, 5,000 steps):
  | | DIP test | report split | jitter (1 dev, report) | motion (1 dev, report) |
  |---|---|---|---|---|
  | regressor (for reference) | 14.02 · 11.75 · 10.01 | 13.47 · 11.69 · 9.80 | 0.49 | 0.64 |
  | untuned generative model, mode | 15.87 · 12.63 · 10.20 | 15.73 · 13.37 · 10.72 | 1.28 | 0.70 |
  | untuned generative model, mean | 15.53 · 12.45 · 10.11 | 15.27 · 13.08 · 10.59 | 0.45 | 0.59 |
  | REINFORCE, within 10 cm | 14.60 · 11.94 · 9.95 | 14.50 · 12.34 · 9.98 | 0.54 | 0.63 |
  | REINFORCE, −joint error | 14.67 · 12.03 · 9.94 | 14.59 · 12.58 · 10.18 | 0.53 | 0.64 |
  REINFORCE improves the generative model by about 1.2 cm with one device, mostly by removing the frame-to-frame
  switching between mixture components; the thresholded reward is slightly ahead (inside the 0.4 cm noise floor). It
  does not make the output livelier (motion falls). Both runs were better at step 2,000 than at 5,000 on real data.
  The loss arm, TAIHRI and the IMU-consistency loss on this base have finished or are finishing; the two runs that
  crashed out of GPU memory (IMU REINFORCE, likelihood-continued control) move to the corrected base.
- Corrected base: `gen_k4d` (same model with 20 % input dropout, 8,000 steps) is training; the whole matrix is rerun
  on it with dropout on.

## Not reached yet
Physics tracking reward (stretch goal); diffusion / flow base; second seeds; reward 2 with other thresholds; the exp
term as a loss and "ordinary training continued" control (both running).
