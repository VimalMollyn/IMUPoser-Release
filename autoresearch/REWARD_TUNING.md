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
- Running (lr 1e-5, 5,000 steps, from the step-6,000 checkpoint, each evaluated on real data at the end): within-10-cm,
  TAIHRI, −joint error and IMU consistency with REINFORCE; −joint error and IMU consistency as a loss; maximum
  likelihood continued as the ordinary-training control.

## Not reached yet
Physics tracking reward (stretch goal); diffusion / flow base; second seeds; reward 2 with other thresholds; the exp
term as a loss and "ordinary training continued" control (both running).
