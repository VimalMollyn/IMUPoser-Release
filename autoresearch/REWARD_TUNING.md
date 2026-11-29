# Reward tuning for sparse-IMU pose estimation (IMUPoser, 1–3 devices)

Question (brief of 27 Nov 2026): does the reward-tuning recipe of "Tuning computer vision models with task rewards"
(arXiv 2302.08242: REINFORCE on an already-trained model, two samples per input with the second sample's reward as the
baseline, a tiny constant learning rate, no extra regularisation) help IMUPoser-style pose estimation with 1–3 devices,
and does it add anything over the same term used as an ordinary loss?

## Answer in short

The work has four parts: the all-combination study the brief asked for (Results 1 and 2), the same comparison on a model
trained for one combination, `lw_rp_h`, as redirected on 28 Nov (Results 3), the calibration and drift question of 28 Nov,
and the one reward that worked taken to the campaign's own models. Every number here is from a completed run.

1. **REINFORCE against the same term as an ordinary loss** (the comparison asked for first). On the `lw_rp_h` models,
   joint error on DIP / the IMUPoser report participants:
   - −joint error: REINFORCE 9.95 / 9.97 cm against 10.43 / 10.16 cm for the loss on the generative model (three seeds
     each, every REINFORCE seed ahead of every loss seed), 9.76 / 9.77 against 9.82 / 9.99 on the regressor. A real edge,
     and a small one: 0.2–0.5 cm.
   - joints within 10 cm, which has no loss form, against its smooth stand-in exp(−error) as a loss: 9.92 / 9.41 against
     10.45 / 10.15 cm (three seeds), ahead by 0.6–0.85 cm on the IMUPoser recordings on all three base models. This is the
     largest advantage of REINFORCE in the study. About 0.8 of it comes back without sampling when the expected
     thresholded reward is summed exactly over the mixture's components and used as a loss on the mixture weights
     (9.89 / 9.33 cm): what matters is training a discrete choice against a reward that has no gradient, and REINFORCE is
     one way of doing that.
   - That advantage is specific to the generative pose model on calibrated input. When the same model is tuned on
     uncalibrated input the thresholded reward by REINFORCE is 0.6–0.9 cm behind its stand-in on DIP, and for the heading
     estimator trained from scratch it is 0.1–0.5 cm behind.
   - IMU consistency: the loss is the better form on every model (generative 9.74 / 8.91 against 10.60 / 9.21 cm;
     regressor 9.54 / 8.89 against 10.14 / 9.23).
   - The all-combination model gives the same ordering at one device (−joint error 0.33 / 0.22 cm ahead by REINFORCE,
     two seeds; the threshold 0.55 cm ahead of its stand-in), and nothing moves on its plain regressor.
   - Continuing ordinary training for the same steps on the same calibrated data gains nothing, so these gains are the
     reward's.

   So REINFORCE adds something where an ordinary loss has no gradient to follow (a threshold, a choice between mixture
   components) and is level or behind where it has one.
2. **Which reward helps.** The label rewards are worth 0.1–1 cm. IMU consistency, which needs no labels, gave the
   largest gains on the study's own models: with one device on the all-combination generative model 15.1 → 12.5 cm on
   DIP and 15.0 → 9.7 cm on the IMUPoser recordings; on `lw_rp_h` 10.42 → 8.91 cm. It works when the tuning data are
   unlabelled real recordings of other people.
3. **That gain does not carry to the campaign's models.** Fine-tuning the headline ensemble's regressors with the same
   loss improves the two selection participants (ensemble 11.79 → 11.15° SIP, the same whether tuned on real recordings
   or on synthetic data only) and makes the eight report participants worse: **12.38 → 13.09°** in the one run made with
   the protocol fixed beforehand. Seven of those eight get worse, also with ground-truth mount offsets and with ideal
   sensor orientations. The loss ties the limbs to the sensors in the world frame, while the metric is relative to the
   pelvis, which no sensor observes. A later check shows the selection gain was a constant turn of the predicted hips and
   shoulders that happens to cancel an offset the two selection participants share; with each participant's own constant
   removed the tuned model is no better on the selection split (+0.30°, within noise) and worse on the report split
   (+0.42°). Not adopted; the headline stays 11.79 / 12.38 / 12.25.
4. **Calibration and drift: yes, and REINFORCE is not what does it.** With the calibration removed (mount up to 30°, an
   arbitrary heading per device, 1°/s drift) the plain `lw_rp_h` model goes from 10.1 / 9.5 to 16.9 / 14.5 cm (DIP /
   selection participants). Five thousand small tuning steps on synthetic windows with the calibration removed make it
   flat across all of that (9.4–10.1 / 7.4–7.7 cm), by REINFORCE and by the loss equally (three seeds each); continued
   likelihood training on the same windows is flat too, at a worse level (10.2–10.7 / 8.7–9.1 cm), so it is the input
   that removes the need for calibration and the pose reward that sets the accuracy. A heading
   estimator in front of the frozen model, trained with no heading labels on the IMU score, recovers the true-heading
   accuracy in either form, and estimating on sliding windows takes care of 1°/s drift; tuning the estimator with any
   reward changes nothing beyond noise. A model trained with the same corruption from scratch ends in the same place on
   the IMUPoser recordings. The mount part of that corruption is also the largest gain on recordings as recorded in
   this study (report participants 10.42 → 8.0 cm); the specialist recipe had no mount augmentation, the campaign's has.
5. **Reward up, accuracy down — where it happened.** The IMU reward makes the output quieter (predicted joint speed
   0.67 → 0.52–0.56 of the labelled speed on `lw_rp_h`, 0.66 → about 0.4 on the all-combination model). REINFORCE on the
   IMU score raises the DIP angle error (SIP 28.0 → 31.7°) while the joint error stays where it was. On the unlabelled
   recordings of two people the generative model needs early stopping (8.93 cm at 2,000 steps, 9.11 at 5,000). The label
   rewards leave the root orientation free to wander (sensor mismatch 7° → 10–21°). On held-out synthetic data the
   IMU-tuned models get worse while real recordings get better, so synthetic held-out data cannot judge these runs. And
   point 3: the reward rose, two people improved, eight got worse.
6. **Not reached:** the physics tracking reward, and a diffusion or flow base model for the study's own arms (the tuning
   script can now tune the campaign's flow models with the IMU loss; after point 3 I did not pursue it).

## Setup

- **Base models.** (a) The public IMUPoser generalist (2-layer bidirectional LSTM, all 24 device combinations, 6D
  rotations), original recipe on the 17 original AMASS training sets (`baseline_original_only`, epoch 11), with a
  Gaussian of fitted width around its output as the sampling policy: the shortcut the brief started with.
  (b) After the steer "first train a generative model properly": the same network with a mixture-density head
  (`GenPoser`: 5 body parts, 4 components each, input-dependent weights and widths), trained by maximum likelihood from
  the regressor for 8,000 steps with the regressor's 20 % input dropout (`gen_k4d`). Held-out likelihood rises from
  0.71 to 1.52 nats per dimension; with one device the best of 8 samples is 1.2 cm better than the committed output
  (11.63 against 12.87 cm on held-out AMASS), so the samples do spread over better poses.
- **Tuning.** REINFORCE per frame, two samples, second sample's reward as baseline, Adam, constant learning rate
  (1e-6 regressor, 1e-5 generative model), 256 sequences per step, 5,000 steps, 20 % input dropout as in the original
  recipe, no other regularisation. Tuning data: the base model's own synthetic training set unless stated.
- **"As a loss"** = the same quantity computed on the model's committed output and minimised by backpropagation.
  "Expected-reward loss" = the reward of each mixture component's mean, weighted by the mixture weights (so the weights
  are trained too). The thresholded count has no gradient; its loss arm is the smooth exp(−error) term.
- **Rewards.** 1: −mean joint error (official IMUPoser convention). 2a: fraction of joints within 10 cm. 2b: TAIHRI
  blend 0.5·exp(−E/τ) + 0.5·(2a); the paper gives no constants, so threshold = Huber width = 10 cm, τ = (10 cm)².
  3: IMU consistency = −angle between the predicted global orientation of each device-carrying bone and the orientation
  that device measured (no pose labels).
- **Evaluation** (`scripts/3. Evaluation/eval_reward_tune.py`): DIP-IMU test (real Xsens) and the collected IMUPoser
  recordings, report participants 3–10 (real phone / watch / earbud), all 24 combinations averaged within 1, 2 and 3
  devices. Columns: joint error (cm), SIP (°), and for ONE device on the IMUPoser recordings: jitter, motion =
  predicted / labelled joint speed (1 = as lively as the labels), sensor mismatch = the angle of reward 3 (°).
- **Noise floor.** Three checkpoints of the base model's own training run differ by up to 0.45 cm on DIP and 0.3 cm on
  the IMUPoser recordings. Differences below that are not findings. One seed per row unless a second is shown.
- Code: `scripts/2. Train/reward_tune.py`, `gen_pretrain.py`, `src/imuposer/models/gen_poser.py`; tables are printed by
  `scripts/3. Evaluation/rt_table.py` from the evaluation files.

## Results 1 — generative model (the main line)

Joint error in cm for 1 · 2 · 3 devices. Last column: change for one device against the untuned generative model.
All rows are completed runs.

| run | DIP joint cm (1 · 2 · 3) | IMUPoser joint cm (1 · 2 · 3) | DIP SIP | IMUPoser SIP | jitter | motion | sensor mismatch | Δ one device, DIP / IMUPoser |
|---|---|---|---|---|---|---|---|---|
| regressor, untuned (for reference) | 14.02 · 11.74 · 10.01 | 13.47 · 11.69 · 9.80 | 35.1 · 31.2 · 28.4 | 28.7 · 24.7 · 21.0 | 0.49 | 0.64 | 10.6 | −1.09 / −1.52 |
| generative model, untuned | 15.11 · 12.21 · 10.20 | 14.99 · 12.68 · 10.14 | 36.6 · 31.5 · 28.5 | 32.3 · 27.0 · 21.6 | 1.01 | 0.66 | 10.9 | 0 |
| control: likelihood training continued | 15.24 · 12.29 · 10.21 | 15.06 · 12.85 · 10.25 | 36.7 · 31.6 · 28.5 | 32.3 · 27.3 · 21.8 | 1.01 | 0.66 | 10.9 | +0.14 / +0.07 |
| 1 −joint error, REINFORCE | 14.63 · 12.00 · 9.87 | 14.05 · 12.15 · 9.92 | 35.8 · 31.4 · 28.3 | 30.2 · 25.7 · 21.1 | 0.45 | 0.61 | 11.0 | −0.48 / −0.94 |
| 1 −joint error, loss on the committed output | 15.01 · 12.09 · 10.06 | 14.30 · 12.45 · 10.16 | 36.2 · 31.4 · 28.3 | 31.0 · 26.5 · 21.7 | 0.67 | 0.65 | 10.9 | −0.10 / −0.69 |
| 1 −joint error, expected-reward loss | 14.94 · 12.06 · 10.04 | 14.27 · 12.41 · 10.09 | 36.0 · 31.2 · 28.3 | 30.8 · 26.4 · 21.6 | 0.51 | 0.63 | 11.0 | −0.17 / −0.71 |
| 2a joints within 10 cm, REINFORCE | 14.39 · 11.73 · 9.87 | 13.65 · 11.70 · 9.65 | 35.5 · 31.3 · 28.7 | 29.2 · 24.9 · 20.5 | 0.44 | 0.60 | 11.0 | −0.72 / −1.34 |
| 2b TAIHRI blend, REINFORCE | 14.48 · 11.78 · 9.83 | 13.82 · 11.89 · 9.76 | 35.5 · 31.3 · 28.6 | 29.6 · 25.2 · 20.8 | 0.45 | 0.61 | 11.0 | −0.62 / −1.17 |
| 2 smooth stand-in exp(−error), loss | 14.99 · 12.08 · 10.04 | 14.27 · 12.46 · 10.17 | 36.3 · 31.5 · 28.4 | 30.9 · 26.5 · 21.7 | 0.67 | 0.65 | 10.9 | −0.12 / −0.72 |
| 2a, only the mixture-weight head trained, REINFORCE | 14.51 · 11.83 · 10.03 | 13.91 · 12.00 · 9.78 | 35.2 · 30.7 · 28.2 | 29.9 · 25.3 · 20.6 | 0.52 | 0.57 | 10.8 | −0.60 / −1.08 |
| 2a, only the mixture-weight head trained, expected-reward loss | 14.82 · 12.11 · 10.26 | 14.17 · 12.23 · 9.94 | 35.7 · 31.2 · 28.5 | 30.3 · 25.7 · 21.0 | 0.59 | 0.59 | 10.8 | −0.29 / −0.82 |
| 3 IMU consistency, REINFORCE | 12.61 · 11.05 · 9.66 | 9.81 · 9.24 · 8.59 | 32.0 · 29.5 · 27.3 | 19.6 · 18.6 · 17.6 | 0.29 | 0.37 | 4.7 | −2.50 / −5.18 |
| 3 IMU consistency, loss | 12.49 · 10.88 · 9.40 | 9.72 · 9.17 · 8.53 | 31.9 · 29.3 · 26.9 | 19.5 · 18.9 · 18.0 | 0.45 | 0.38 | 3.4 | −2.62 / −5.27 |
| 3 tuned on unlabeled DIP-train recordings, REINFORCE | 12.37 · 10.66 · 9.21 | 9.68 · 9.06 · 8.44 | 31.8 · 28.8 · 26.2 | 20.2 · 19.1 · 18.1 | 0.30 | 0.41 | 5.2 | −2.74 / −5.31 |
| 3 tuned on unlabeled DIP-train recordings, loss | 12.05 · 10.42 · 8.99 | 9.52 · 9.04 · 8.47 | 31.1 · 28.2 · 25.5 | 20.0 · 19.4 · 18.5 | 0.53 | 0.41 | 3.9 | −3.06 / −5.47 |

Same checkpoints read out as the mixture mean instead of the most likely component (one device, cm, DIP / IMUPoser):
untuned 14.88 / 14.56; control 14.99 / 14.65; −joint error REINFORCE 14.64 / 14.06, loss 14.92 / 14.16, expected-reward
loss 14.93 / 14.27; within 10 cm REINFORCE 14.38 / 13.66; exp(−error) loss 14.92 / 14.14.

Reading:
- **Where the label gain comes from.** The untuned generative model switches between mixture components from frame
  to frame (jitter 1.01 against 0.49 for the regressor). Every tuning arm removes most of that; REINFORCE removes the
  most (0.44), and training only the mixture-weight head with REINFORCE already gets 80 % of the full gain. So the
  label rewards mostly teach the model which component to commit to, not better poses.
- **By number of devices** (within 10 cm, REINFORCE, IMUPoser recordings): −1.34 cm with one device, −0.98 with two,
  −0.49 with three. The more ambiguous the input, the more it helps.
- **Earlier is better.** The two label REINFORCE arms were better on real data at step 2,000 than at 5,000 (−joint
  error 14.33 / 13.78, within 10 cm 14.13 / 13.57) while the reward on synthetic validation kept rising.
- **A baseline of mine that failed:** the expected-reward loss for the thresholded reward with the whole network
  trainable collapsed (41 cm; the reward fell too). The only gradient path is through the mixture weights into the
  shared network. The weight-head-only pair above is the working version of that comparison.

Second seeds, same settings (one device, cm, DIP / IMUPoser):

| run | seed 1 | seed 2 | mean |
|---|---|---|---|
| 1 −joint error, REINFORCE | 14.63 / 14.05 | 14.81 / 14.06 | 14.72 / 14.06 |
| 1 −joint error, loss on the committed output | 15.01 / 14.30 | 15.09 / 14.25 | 15.05 / 14.28 |
| 2a joints within 10 cm, REINFORCE | 14.39 / 13.65 | 14.56 / 13.71 | 14.48 / 13.68 |
| 2 smooth stand-in exp(−error), loss | 14.99 / 14.27 | 15.07 / 14.20 | 15.03 / 14.24 |
| control: continue likelihood training | 15.24 / 15.06 | 15.16 / 14.97 | 15.20 / 15.02 |

Seeds differ by at most 0.18 cm (DIP) and 0.07 cm (IMUPoser), well inside the checkpoint-to-checkpoint noise floor
quoted above, and the order of the four arms is the same in both seeds on both sets.

Unlabeled recordings of IMUPoser participants 1–2 as tuning data (reward 3, loss form, generative model):
12.56 · 10.98 · 9.57 on DIP and 9.73 · 8.80 · 8.13 on the report participants (motion 0.46, sensor mismatch 5.1°) — the
best three-device result of the study, level with the other IMU arms for one device.

## Results 2 — regressor with a fitted Gaussian (the shortcut policy)

5,000 steps, learning rate 1e-6, input dropout on. Last column against the untuned regressor.

| run | DIP joint cm (1 · 2 · 3) | IMUPoser joint cm (1 · 2 · 3) | DIP SIP | IMUPoser SIP | jitter | motion | sensor mismatch | Δ one device, DIP / IMUPoser |
|---|---|---|---|---|---|---|---|---|
| untuned | 14.02 · 11.74 · 10.01 | 13.47 · 11.69 · 9.80 | 35.1 · 31.2 · 28.4 | 28.7 · 24.7 · 21.0 | 0.49 | 0.64 | 10.6 | 0 |
| control: ordinary training continued | 14.34 · 12.00 · 10.15 | 13.92 · 12.03 · 9.98 | 35.5 · 31.5 · 28.5 | 29.7 · 25.3 · 21.1 | 0.50 | 0.65 | 10.3 | +0.32 / +0.45 |
| 1 −joint error, REINFORCE | 14.10 · 11.85 · 10.06 | 13.46 · 11.63 · 9.66 | 35.1 · 31.3 · 28.5 | 28.6 · 24.5 · 20.5 | 0.47 | 0.63 | 10.7 | +0.08 / −0.01 |
| 1 −joint error, loss | 14.11 · 11.81 · 10.02 | 13.70 · 11.81 · 9.81 | 35.1 · 31.2 · 28.4 | 29.4 · 25.0 · 20.8 | 0.49 | 0.64 | 10.5 | +0.09 / +0.23 |
| 2a joints within 10 cm, REINFORCE | 13.93 · 11.68 · 10.07 | 13.16 · 11.36 · 9.50 | 34.7 · 30.9 · 28.2 | 27.9 · 23.8 · 20.0 | 0.47 | 0.62 | 10.6 | −0.09 / −0.31 |
| 2b TAIHRI blend, REINFORCE | 14.03 · 11.77 · 10.06 | 13.31 · 11.49 · 9.56 | 34.9 · 31.1 · 28.3 | 28.2 · 24.1 · 20.2 | 0.47 | 0.63 | 10.6 | +0.01 / −0.16 |
| 2 smooth stand-in exp(−error), loss | 14.09 · 11.77 · 10.00 | 13.64 · 11.77 · 9.77 | 35.2 · 31.2 · 28.4 | 29.4 · 25.0 · 20.8 | 0.49 | 0.64 | 10.5 | +0.07 / +0.17 |
| 3 IMU consistency, REINFORCE | 13.53 · 11.41 · 9.82 | 12.74 · 10.99 · 9.24 | 33.8 · 30.4 · 27.8 | 26.7 · 23.0 · 19.4 | 0.46 | 0.60 | 9.5 | −0.49 / −0.73 |
| 3 IMU consistency, loss | 12.83 · 11.00 · 9.41 | 11.49 · 9.97 · 8.56 | 32.4 · 29.6 · 27.2 | 23.7 · 20.6 · 17.9 | 0.40 | 0.49 | 6.5 | −1.19 / −1.98 |
| 3 IMU consistency, loss, 10,000 steps | 12.50 · 10.87 · 9.35 | 10.59 · 9.47 · 8.41 | 31.9 · 29.3 · 27.0 | 21.6 · 19.5 · 17.6 | 0.37 | 0.44 | 5.0 | −1.52 / −2.88 |
| 3 loss, tuned on unlabeled recordings of IMUPoser participants 1–2 | 12.52 · 10.85 · 9.41 | 10.54 · 9.38 · 8.38 | 32.3 · 29.8 · 27.4 | 22.1 · 19.7 · 17.8 | 0.40 | 0.49 | 6.1 | −1.50 / −2.93 |

Reading:
- With this policy and learning rate the label rewards barely move the model (the within-10-cm reward on synthetic
  validation goes 0.622 → 0.625). Every label arm is within ±0.3 cm of the untuned model, i.e. inside the noise;
  REINFORCE and the loss cannot be told apart. The thresholded reward is nominally best (−0.31 cm on the IMUPoser
  recordings), at the noise floor.
- For the IMU reward the loss moves about 2.5 times further than REINFORCE in the same steps on this policy (the
  estimator is noisier than the exact gradient); on the generative model, with a ten times larger learning rate, both
  arrive at the same place.
- Tuning on unlabeled recordings of two other wearers of the same devices reaches in 5,000 steps what synthetic data
  needs 10,000 for, and carries over to the eight report participants.

IMU-reward design variants (regressor, loss form, tuned on unlabeled DIP-train recordings, 5,000 steps; these three ran
before the dropout correction, with input dropout off):

| variant | DIP joint cm (1 · 2 · 3) | IMUPoser joint cm (1 · 2 · 3) | motion | sensor mismatch |
|---|---|---|---|---|
| plain angle | 12.31 · 10.58 · 9.07 | 10.99 · 9.69 · 8.58 | 0.53 | 5.9 |
| angular velocity only (blind to a constant mounting offset) | 12.60 · 10.99 · 9.55 | 10.80 · 9.77 · 8.74 | 0.49 | 7.6 |
| plain angle with a 10° dead zone | 12.47 · 10.72 · 9.17 | 11.89 · 10.27 · 8.84 | 0.57 | 7.2 |

The plain angle is the best all-round; the mounting-blind variant is as good on the IMUPoser recordings (whose devices
sit 15–25° off the bones) but worse on DIP and on synthetic data; a dead zone gives away part of the gain.

## Reward up, accuracy down — what I saw

- **IMU reward against synthetic validation.** While the IMU reward rises, joint error on held-out synthetic AMASS
  gets worse: generative model 12.18 → 12.37 cm (loss), 12.53 (REINFORCE), 12.47 (tuned on DIP-train); regressor
  angular-velocity variant 12.02 → 12.28. Real data improves in all of these. So for this reward, synthetic
  validation is the wrong judge.
- **IMU reward and liveliness.** Predicted joint speed falls from 0.66 to 0.37–0.41 of the labelled speed (regressor:
  0.64 → 0.44–0.49). The model satisfies the sensors with a quieter body. It is not plain smoothing: box-smoothing
  the untuned regressor's output to the same liveliness leaves its error unchanged (13.46 cm against 13.47), and
  removing its acceleration inputs makes it worse (14.50).
- **Too much of it.** In the first set of runs a ten times larger learning rate drove the sensor mismatch to 1–5° and
  DIP error back up (12.70 → 13.11 cm as a loss; 14.05 with REINFORCE) with motion 0.27–0.30.
- **Label rewards after step 2,000** on the generative model: reward on synthetic validation still rising, real error
  0.1–0.3 cm worse than at step 2,000.
- No case of a label reward rising while real accuracy fell by more than the noise floor once input dropout was on.

## Which numbers are from completed runs, and what was not reached

Completed (every number above): all rows of both result tables, the mean read-out line, the second-seed table, the
three IMU variants, the controls, the held-out synthetic numbers. One seed each except the five rows of the seed table.

The single-combination study (Results 3), the calibration sections and the section on the campaign's own models are
complete as well. Seeds: three for the −joint error and threshold pairs of Results 3 and for the −joint error pair on
uncalibrated input, two for the specialists and the likelihood control of Results 3, one for everything else.

Not reached:
- the physics tracking reward (stretch goal). What is missing for it: these models output joint rotations only, with no
  root translation and no foot contacts, so a physics tracker has no trajectory to follow (a walking sequence is a figure
  sliding in place, which a tracker fails whatever the pose quality). It needs a translation estimate first, for example
  contact-based integration as in TransPose or PIP; I did not substitute anything for it;
- other thresholds for reward 2a on the all-combination model (5 and 15 cm were started and stopped at a quarter of
  the way when the study moved to one combination);
- a diffusion or flow base model (the generative model here is a mixture-density head);
- TAIHRI's own constants (not in the paper; one setting tried);
- acceleration-consistency and anchored variants of the IMU reward on the generative model (two early attempts ran
  out of GPU memory and were not repeated).

## Results 3 — one device combination, `lw_rp_h`, model trained for it from scratch (completed)

Direction of 28 Nov: run the REINFORCE comparison for the single combination watch on the left wrist + phone in the
right pocket + earbuds, with a model trained only for that combination from scratch (not the all-combination model
tuned on it). Everything below is read at `lw_rp_h` only; joint error in cm, DIP test / IMUPoser report participants.

### Base models (completed)

| model, trained for `lw_rp_h` only | DIP joint cm | DIP SIP | IMUPoser joint cm | IMUPoser SIP | jitter | motion |
|---|---|---|---|---|---|---|
| regressor, seed 1 (best validation 0.0232, pass 29) | 9.99 | 27.4 | 10.24 | 20.4 | 0.27 | 0.66 |
| regressor, seed 2 (best validation 0.0236, pass 27) | 9.97 | 27.0 | 10.18 | 20.6 | 0.27 | 0.65 |
| generative, built on regressor seed 1, mode read-out | 10.09 | 28.0 | 10.42 | 21.6 | 0.80 | 0.67 |
| same, mean read-out | 9.75 | 27.0 | 10.02 | 20.4 | 0.26 | 0.62 |
| generative, from random initialisation, mode read-out | 10.13 | 27.7 | 10.36 | 21.4 | 1.10 | 0.66 |
| same, mean read-out | 9.82 | 26.3 | 9.75 | 19.8 | 0.28 | 0.55 |
| for reference: all-combination regressor at `lw_rp_h` | 10.57 | 28.7 | 10.26 | 21.4 | 0.70 | 0.75 |
| for reference: all-combination generative at `lw_rp_h` | 10.48 | 28.7 | 10.52 | 22.3 | 1.01 | 0.71 |

- A model trained for this one combination is 0.5 cm better than the all-combination model on DIP and level with it
  on the IMUPoser recordings; its output is much steadier (jitter 0.27 against 0.70).
- The two regressor seeds agree within 0.06 cm, so that is the base-model noise at this combination.
- The two generative models (on top of the regressor, 8,000 steps, best validation likelihood −1.614 per dimension at
  about step 4,000; from random initialisation, best −1.640 at step 4,000, stopped at 6,000) are the same on real
  recordings within 0.06 cm. Both overfit the 46 h of single-combination windows after about 4,000 steps (training
  likelihood keeps rising, validation falls), so the checkpoint with the best validation likelihood is the base.
- The tuning arms run on the model built on the regressor; the REINFORCE-vs-loss pairs are repeated on the
  random-initialisation model as a second base.

### Tuning arms (completed)

Same settings as the all-combination study (lr 1e-5 and 5,000 steps for the generative model, lr 1e-6 for the
regressor, input dropout 0.2), training and validation on `lw_rp_h` windows only. One seed unless a row says otherwise.

| run (5,000 steps) | DIP joint cm | DIP SIP | IMUPoser joint cm | IMUPoser SIP | jitter | motion |
|---|---|---|---|---|---|---|
| **generative, built on the regressor** — untuned | 10.09 | 28.0 | 10.42 | 21.6 | 0.80 | 0.67 |
| control: continue likelihood training | 10.13 | 27.9 | 10.45 | 21.7 | 0.83 | 0.67 |
| same, seed 2 | 10.17 | 28.0 | 10.56 | 22.0 | 0.83 | 0.68 |
| 2a joints within 10 cm, REINFORCE | 9.92 | 28.2 | 9.32 | 19.2 | 0.29 | 0.62 |
| same, seeds 2 and 3 | 9.98, 9.86 | 28.0, 27.7 | 9.45, 9.46 | 19.9, 19.6 | 0.29, 0.30 | 0.64, 0.64 |
| 2 smooth stand-in exp(−error), loss | 10.45 | 28.7 | 10.17 | 20.7 | 0.55 | 0.70 |
| same, seeds 2 and 3 | 10.47, 10.43 | 28.8, 28.6 | 10.16, 10.11 | 20.7, 20.5 | 0.55, 0.55 | 0.70, 0.70 |
| 2a joints within 10 cm, REINFORCE, only the mixture weights trained | 9.66 | 27.2 | 9.17 | 18.7 | 0.31 | 0.58 |
| 2a joints within 10 cm, exact expected reward over the components as a loss, only the mixture weights trained | 9.89 | 27.4 | 9.33 | 18.9 | 0.42 | 0.61 |
| 2b threshold blended with exp(−error) (TAIHRI), REINFORCE | 9.97 | 27.7 | 9.93 | 20.3 | 0.36 | 0.66 |
| 1 −joint error, REINFORCE | 9.94 | 28.1 | 9.96 | 20.4 | 0.34 | 0.65 |
| same, seeds 2 and 3 | 10.01, 9.90 | 28.5, 27.8 | 10.07, 9.88 | 20.5, 20.2 | 0.34, 0.34 | 0.65, 0.65 |
| 1 −joint error, loss | 10.42 | 28.6 | 10.17 | 20.6 | 0.55 | 0.69 |
| same, seeds 2 and 3 | 10.48, 10.40 | 28.8, 28.5 | 10.19, 10.13 | 20.7, 20.5 | 0.55, 0.55 | 0.69, 0.69 |
| 1 −joint error, exponentiated loss | 10.29 | 28.1 | 10.20 | 20.7 | 0.40 | 0.68 |
| 3 IMU consistency, REINFORCE | 10.60 | 26.8 | 9.21 | 19.4 | 0.24 | 0.52 |
| 3 IMU consistency, loss | 9.74 | 27.1 | 8.91 | 18.5 | 0.44 | 0.56 |
| same, seed 2 | 9.74 | 27.1 | 8.91 | 18.5 | 0.44 | 0.56 |
| 3 IMU consistency, loss, on the unlabelled DIP training recordings | 9.68 | 27.3 | 9.00 | 19.0 | 0.61 | 0.65 |
| 3 IMU consistency, loss, on the unlabelled recordings of the two selection participants, 2,000 steps | 9.77 | 27.5 | 8.93 | 19.0 | 0.61 | 0.67 |
| same, 5,000 steps | 10.27 | 28.7 | 9.11 | 19.4 | 0.68 | 0.71 |
| 3 IMU consistency, REINFORCE, on the unlabelled DIP training recordings | 10.16 | 31.7 | 9.28 | 21.4 | 0.26 | 0.55 |
| **generative, from random initialisation** — untuned | 10.13 | 27.7 | 10.36 | 21.4 | 1.10 | 0.66 |
| 2a joints within 10 cm, REINFORCE | 9.52 | 27.0 | 9.12 | 18.7 | 0.36 | 0.57 |
| 2 smooth stand-in exp(−error), loss | 9.57 | 26.7 | 9.84 | 20.2 | 0.75 | 0.68 |
| **regressor** — untuned | 9.99 | 27.4 | 10.24 | 20.4 | 0.27 | 0.66 |
| control: plain fine-tune | 9.91 | 27.5 | 10.22 | 20.9 | 0.28 | 0.67 |
| 1 −joint error, REINFORCE | 9.76 | 27.2 | 9.77 | 19.6 | 0.22 | 0.60 |
| 1 −joint error, loss | 9.82 | 27.5 | 9.99 | 20.2 | 0.28 | 0.67 |
| 2a joints within 10 cm, REINFORCE | 9.84 | 27.3 | 9.34 | 18.7 | 0.21 | 0.58 |
| 2 smooth stand-in exp(−error), loss | 9.78 | 27.5 | 9.96 | 20.1 | 0.28 | 0.67 |
| 3 IMU consistency, REINFORCE | 10.14 | 27.9 | 9.23 | 18.4 | 0.21 | 0.57 |
| 3 IMU consistency, loss | 9.54 | 26.1 | 8.89 | 18.6 | 0.26 | 0.56 |
| 3 IMU consistency, loss, on the unlabelled recordings of the two selection participants | 9.45 | 26.0 | 8.71 | 18.1 | 0.26 | 0.61 |

- **The thresholded reward by REINFORCE beats its smooth stand-in as a loss on the IMUPoser recordings on all three
  models**: by 0.85 cm (generative), 0.72 cm (second generative base) and 0.62 cm (regressor). On DIP the two are level
  on two of the three models (the first generative base swings by 0.35 cm between two checkpoints of one run there, so
  DIP differences below that are noise at a single combination).
- **The gap holds over three seeds on the generative model**: REINFORCE 9.92 / 9.41 cm on average (DIP / IMUPoser; seeds
  within 0.12 / 0.14 cm of each other), the loss 10.45 / 10.15 cm (seeds within 0.04 / 0.06 cm). REINFORCE ahead by
  0.53 cm on DIP and 0.74 cm on the IMUPoser recordings, about ten times the seed spread.
- **Training only the mixture weights by REINFORCE is at least as good as training everything** (9.66 / 9.17 against
  9.92 / 9.32 cm). The gain of REINFORCE on the generative model is choosing which component to commit to, not moving
  the components.
- **Most of that gain needs no sampling.** With 3 components per body part the expected thresholded reward over the
  choice of component can be summed exactly and used as a loss on the mixture weights: 9.89 / 9.33 cm, against 9.66 / 9.17
  for REINFORCE on the same weights and 10.45 / 10.17 for the smooth stand-in loss on all parameters. So about 0.8 of the
  1.0 cm that REINFORCE gains on the IMUPoser recordings comes from being able to train the discrete choice against a
  reward with no gradient, which an exact expectation does as well; REINFORCE keeps a 0.2 cm edge.
- **Blending the threshold with exp(−error) loses the threshold's advantage**: 9.97 / 9.93 cm, the same as −joint error
  by REINFORCE (9.94 / 9.96) and 0.6 cm behind the plain threshold on the IMUPoser recordings.
- **Unlike on the all-combination regressor, label rewards now move the regressor** (within 10 cm: 10.22 → 9.34 cm on
  the IMUPoser recordings against its plain fine-tune control).
- Continuing likelihood training changes nothing (10.13 / 10.45 and 10.17 / 10.56 for two seeds against 10.09 / 10.42), so
  the gains come from the reward.
- The IMU-consistency loss is reproducible to the second decimal across seeds (9.74 / 8.91 twice): with no sampling the
  only randomness is the batch order.
- On real unlabelled recordings the IMU-consistency loss needs early stopping on the generative model: on the 89 windows of
  the two selection participants it is at 9.77 / 8.93 cm after 2,000 steps and back up to 10.27 / 9.11 after 5,000, with
  the sensor mismatch on other people's recordings rising again (6.9° → 9.5°): it starts to fit those two wearers.
- Every REINFORCE arm also lowers the predicted motion (0.67 → 0.57–0.62 of the labelled joint speed) and the jitter.
  Smoothing alone does not reproduce the gain: box-smoothing the untuned or the loss-tuned output over 5 or 9 frames
  brings motion to 0.54–0.64 and leaves joint error where it was (10.42 → 10.41 / 10.44; loss arm 10.17 → 10.16 / 10.19).
- The "sensor mismatch" of the label-reward arms rises (7° → 10°, 21° on the second base). The label rewards ignore the
  root orientation, which that number includes, so it is free to wander; it is not a sign of worse limb poses.
- IMU consistency: the loss form is ahead of REINFORCE on the regressor here (8.89 vs 9.23 cm, and DIP 9.54 vs 10.14), as
  in the all-combination regressor table, and on the generative model too (8.91 vs 9.21 cm, DIP 9.74 vs 10.60; at 2,000
  steps 8.84 / 9.66 vs 8.93 / 10.17). With no labels it gives the largest gain of any reward on the IMUPoser recordings
  (10.42 → 8.91 cm) and lowers the DIP error as well; REINFORCE on the same score drifts upward on DIP as it trains.
- −joint error on the regressor: REINFORCE 9.76 / 9.77 cm, the same term as a loss 9.82 / 9.99 cm. Level on DIP, REINFORCE
  0.22 cm ahead on the IMUPoser recordings; the loss arm is no better at 2,000 steps (9.80 / 10.03).
- −joint error on the generative model, three seeds: REINFORCE 9.95 / 9.97 cm on average (seeds within 0.11 / 0.19 cm of
  each other), the same term as a loss 10.43 / 10.16 cm (seeds within 0.08 / 0.06 cm); at 2,000 steps of the first seed
  9.78 / 10.01 against 10.03 / 10.09. REINFORCE ahead by 0.48 cm on DIP and 0.19 cm on the IMUPoser recordings, and every
  REINFORCE seed is ahead of every loss seed on both sets. Same direction as on the regressor and in the all-combination
  study, and again smaller than the gap for the thresholded reward (0.53 / 0.74 cm).
- IMU consistency on recordings without labels (DIP training recordings, sensors only): the loss gives 9.68 / 9.00 cm,
  REINFORCE 10.16 / 9.28 cm, and with REINFORCE the angle error of the DIP test set gets worse (SIP 28.0 → 31.7°) while the
  joint error stays where it was. Third model on which the loss form of this score is the better one.
- The best `lw_rp_h` regressor so far uses no labels from the wearers it is scored on: the IMU-consistency loss run on the
  unlabelled sensor recordings of the two selection participants gives 9.45 / 8.71 cm (untuned 9.99 / 10.24).

## Calibration and drift (question of 28 Nov, completed)

Question: can REINFORCE remove the need for an initial calibration and for drift correction? Papers pointed to: ArmPoser
(arXiv 2609.08806; one smartwatch, calibration-free purely by augmentation: random heading, ±40° mount perturbation,
wearing configurations), Wear and Go / MOSAIC (2611.22894; six Xsens units, an online estimator of sensor identity and
constant mount in front of a frozen pose model, evidence summed over the session) and SetCon (2611.32548; activity
recognition, a setup estimator). None uses REINFORCE or a label-free objective, none models drift, all are supervised on
simulated miscalibration; MOSAIC's estimator is the same design as this repo's MountNet v2.

Setting used here: every device reports its orientation in its own gravity-aligned world frame, so without a calibration
pose its heading is arbitrary and drifts about the vertical, and its mounting rotation on the limb is unknown
(`src/imuposer/datasets/miscalib.py`: heading and drift rotate orientation and acceleration about world-up, the mount
rotates the orientation on the sensor side). The recordings are 24 s (IMUPoser) and 51 s (DIP) long on average, so drift
cannot be observed in them and is injected; long-term drift is an arbitrary heading per device plus a slow rate.

### Stress test (completed)

The real recordings with the calibration removed, the same corruption for every model, `lw_rp_h`, joint cm, DIP / IMUPoser
report participants. The last two columns are specialists trained from scratch with the corruption as augmentation (the
ArmPoser route; 45 passes, best checkpoint by validation loss): mount only, and mount + arbitrary heading + drift per device.

| condition | regressor, untuned | + within 10 cm, REINFORCE | + IMU consistency, loss | trained with mount ≤ 30° | trained with mount, heading and drift removed |
|---|---|---|---|---|---|
| as recorded | 9.99 / 10.24 | 9.84 / 9.34 | 9.54 / 8.89 | 9.43 / 8.22 | 10.46 / 8.50 |
| mount offset up to 30° per device | 12.76 / 12.32 | 12.00 / 11.44 | 11.40 / 10.28 | 9.66 / 8.50 | 10.52 / 8.90 |
| heading off by up to ±30° per device | 10.50 / 11.02 | 10.32 / 10.47 | 9.80 / 9.43 | 9.94 / 8.62 | 10.46 / 8.52 |
| heading arbitrary per device | 14.60 / 14.77 | 14.39 / 14.33 | 13.27 / 12.97 | 12.56 / 12.58 | 10.30 / 8.53 |
| yaw drift, about 1°/s per device | 11.29 / 11.37 | 11.42 / 10.53 | 10.53 / 9.71 | 10.11 / 8.95 | 10.44 / 8.48 |
| mount + arbitrary heading + drift | 16.05 / 15.45 | 15.70 / 14.76 | 14.60 / 13.66 | 12.66 / 12.64 | 10.38 / 8.95 |
| outside the training range: drift about 3°/s | 12.86 / 12.69 | — | — | 11.68 / 10.38 | 10.27 / 8.49 |
| outside the training range: drift about 5°/s | 13.01 / 13.15 | — | — | 11.99 / 10.76 | 10.37 / 8.49 |
| outside the training range: mount up to 45° | 14.83 / 14.39 | — | — | 10.04 / 9.03 | 10.64 / 9.51 |
| mount 30° + arbitrary heading + drift 3°/s | 17.03 / 15.29 | — | — | 13.21 / 12.33 | 10.45 / 8.94 |

SIP for the "as recorded" and "mount + arbitrary heading + drift" rows: untuned 27.4 / 20.4 and 38.3 / 34.1; mount-trained
25.8 / 16.7 and 33.1 / 28.1; calibration-free 27.9 / 17.4 and 27.9 / 18.3.

The same three specialists on the IMUPoser selection participants, joint cm (SIP), and a fourth trained with mount ≤ 30°
plus one random heading shared by all devices (60 passes, best checkpoint at pass 46):

| condition | regressor, untuned | trained with mount ≤ 30° | trained with mount, heading and drift removed | trained with mount + shared random heading |
|---|---|---|---|---|
| as recorded | 9.07 (18.8) | 7.58 (15.3) | 7.60 (15.2) | 8.25 (17.3) |
| every device turned by the same random angle | 8.12 (17.0) | 7.82 (15.7) | 7.60 (15.4) | 8.18 (17.1) |
| heading arbitrary per device | 12.87 (27.6) | 12.01 (26.5) | 7.63 (15.5) | 12.02 (27.4) |
| heading arbitrary + drift 1°/s | 12.58 (27.1) | 11.39 (25.1) | 7.53 (15.3) | 12.00 (27.3) |
| mount + arbitrary heading + drift | 13.27 (28.3) | 11.83 (26.0) | 7.79 (15.5) | 11.73 (26.3) |

The fourth specialist on DIP, same five rows: 9.97, 9.96, 12.96, 12.94, 12.72 cm.

Second seed of the calibration-free specialist (same recipe, best checkpoint at pass 43), joint cm (SIP), seed 1 / seed 2:

| condition | DIP | IMUPoser selection | IMUPoser report |
|---|---|---|---|
| as recorded | 10.46 (27.9) / 10.34 (27.7) | 7.60 (15.2) / 7.86 (16.2) | 8.50 (17.4) / 8.37 (17.4) |
| mount offset up to 30° | 10.52 (27.8) / 10.45 (27.7) | 7.99 (15.6) / 7.92 (16.2) | 8.90 (18.1) / 8.62 (17.9) |
| heading arbitrary per device | 10.30 (27.8) / 10.32 (27.8) | 7.63 (15.5) / 7.85 (16.3) | 8.53 (17.6) / 8.45 (17.7) |
| heading arbitrary + drift 1°/s | 10.36 (27.9) / 10.32 (27.8) | 7.53 (15.3) / 7.85 (16.2) | 8.54 (17.6) / 8.46 (17.7) |
| mount + arbitrary heading + drift | 10.38 (27.9) / 10.34 (27.8) | 7.79 (15.5) / 7.92 (16.2) | 8.95 (18.3) / 8.73 (18.2) |

The second seed is as flat across conditions as the first. Seed spread: at most 0.12 cm on DIP, 0.1–0.3 cm on the IMUPoser
recordings (up to 1° of SIP on the selection participants), with no consistent direction.

Second seed of the mount-only specialist (best checkpoint at pass 36), same layout:

| condition | DIP | IMUPoser selection | IMUPoser report |
|---|---|---|---|
| as recorded | 9.43 (25.8) / 9.51 (25.7) | 7.58 (15.3) / 7.80 (15.9) | 8.22 (16.7) / 8.72 (17.3) |
| mount offset up to 30° | 9.66 (25.8) / 9.81 (25.9) | 7.67 (15.8) / 8.03 (16.6) | 8.50 (17.2) / 9.14 (18.1) |
| heading arbitrary per device | 12.56 (33.3) / 13.04 (34.8) | 12.01 (26.5) / 11.49 (24.7) | 12.58 (28.2) / 12.63 (27.4) |
| heading arbitrary + drift 1°/s | 12.52 (32.8) / 12.75 (33.7) | 11.39 (25.1) / 11.29 (24.3) | 12.52 (28.0) / 12.71 (27.7) |
| mount + arbitrary heading + drift | 12.66 (33.1) / 12.94 (34.3) | 11.83 (26.0) / 11.71 (25.2) | 12.64 (28.1) / 12.65 (27.4) |

Its seeds differ by 0.1–0.3 cm on DIP and the selection participants and by 0.5–0.6 cm on the report participants as
recorded. Differences between specialists below about 0.5 cm on the IMUPoser recordings are therefore not effects.

- **Training with the calibration removed gives a model that does not need one.** The calibration-free specialist is flat
  across every condition (10.3–10.5 cm DIP, 8.5–9.0 cm IMUPoser), where the calibrated-trained one goes from 9.99 / 10.24
  to 16.05 / 15.45. No estimator, no search, no REINFORCE.
- **On the IMUPoser recordings it is better than the calibrated-trained specialist even as recorded** (8.50 vs 10.24 cm,
  SIP 17.4 vs 20.4). Those recordings are not perfectly calibrated (mount-offset finding in `NEWDATA_RESULTS.md`), and this
  specialist recipe has no mount augmentation at all, unlike the main campaign's control recipe (7° per axis). Most of that
  gain is the mount augmentation: the mount-only specialist reaches 8.22 cm (SIP 16.7) and also improves DIP (9.43).
- **What giving up the heading costs** (two seeds each): on DIP as recorded the calibration-free specialist is 0.9–1.0 cm
  and 2° worse than the mount-only one (10.46 / 10.34 against 9.43 / 9.51), outside the seed spread. On the IMUPoser
  recordings there is no cost: selection participants 7.60 / 7.86 against 7.58 / 7.80, report participants 8.50 / 8.37
  against 8.22 / 8.72. That is the most a heading calibration could give back, by any method. (The first-seed reading of
  a 0.28 cm cost on the report participants was seed noise.)
- **A shared random heading in training buys insensitivity to a shared turn and nothing else** (8.25 → 8.18 cm where the
  mount-only specialist goes 7.58 → 7.82), and it costs accuracy as recorded: 0.5 cm on DIP against the mount-only
  specialist (9.97 vs 9.43 / 9.51 for its two seeds, which is outside their spread) and 0.45–0.67 cm on the selection
  participants (8.25 vs 7.58 / 7.80, at the edge of it). One seed of this specialist.
- **It holds outside the range it was trained on**: drift of 3°/s and 5°/s (trained at about 1°/s) leaves it at
  10.3–10.4 / 8.49 cm; a mount error of up to 45° (trained to 30°) costs about 1 cm on the IMUPoser recordings.
- An unknown mount costs the untuned model 2–3 cm, no heading alignment about 4.5 cm, a heading error of ±30° per device
  0.5–0.8 cm, 1°/s of drift about 1.2 cm over these recording lengths. The models tuned on calibrated data (label reward or
  IMU reward) are a little more robust but do not close any of these gaps.

### Label-free heading search in front of the frozen model (completed)

`scripts/3. Evaluation/calib_search.py`. Per recording, one device (the pocket phone) is the anchor and each other device
gets one unknown heading correction. A candidate is scored with no labels: the frozen specialist runs on the corrected
recording and the score is how well its own output agrees with the corrected sensors (mean angle between the predicted
device bones and the sensor orientations). Same score for every method: REINFORCE (von Mises policy per device, 8 samples
a step, leave-one-out baseline, 40 steps), gradient ascent through the frozen model (4 starts, 40 steps), uniform random
samples, a 12 × 12 grid. Joint cm (SIP); "true heading" restores the relative headings and leaves the shared one random.

| recordings | no correction | true heading | grid (144 passes) | random (320) | REINFORCE (320) | gradient (164, with backward) |
|---|---|---|---|---|---|---|
| DIP, heading arbitrary per device | 14.60 (36.2) | 10.64 (28.4) | 10.67 (29.2) | 10.71 (29.7) | 10.85 (29.5) | 10.77 (29.4) |
| IMUPoser selection, heading arbitrary | 12.87 (27.6) | 8.64 (18.0) | 8.62 (17.6) | 8.71 (17.5) | 8.52 (17.5) | 8.55 (17.5) |
| IMUPoser report, heading arbitrary | 14.77 (32.2) | 10.19 (20.3) | 10.13 (20.5) | 10.01 (20.1) | 10.00 (20.1) | 10.27 (21.0) |
| DIP, as recorded | 9.99 (27.4) | — | 10.08 (28.6) | 10.11 (28.6) | 10.19 (28.9) | 10.06 (28.6) |
| IMUPoser selection, as recorded | 9.07 (18.8) | — | 8.80 (17.7) | 8.55 (17.2) | 8.59 (17.2) | 8.68 (17.6) |
| IMUPoser report, as recorded | 10.24 (20.4) | — | 10.06 (20.3) | 9.92 (20.0) | 9.97 (20.2) | 9.95 (20.1) |

- **A label-free score recovers the relative heading well enough for the pose**: with headings scrambled, every search
  method lands at the true-heading result (DIP 10.6–10.9 against 10.64; selection 8.5–8.7 against 8.64; report 10.0–10.3
  against 10.19).
- **REINFORCE, gradient ascent, random sampling and the grid are indistinguishable.** With two unknown angles per recording
  there is nothing for a learned sampler to gain over blind sampling. Not a win for REINFORCE, not a loss either.
- The recovered headings differ from the injected ones by 12–16° (DIP) and 23–26° (IMUPoser) in the median while the pose
  is as good as with the true ones: on the IMUPoser recordings the search also absorbs the yaw part of the real mounting
  error. That is why it helps a little on the recordings as they are (selection 9.07 → 8.55–8.80, report 10.24 → 9.92–10.06)
  and costs a little on DIP (9.99 → 10.06–10.19, SIP +1.2°), which is well calibrated.
- "True heading" is not "as recorded" (DIP 10.64 against 9.99): the shared heading stays random there, and the
  calibrated-trained model uses it. Shared-heading probe on the selection participants and DIP (every device turned by the
  same angle): DIP is best at its own heading (9.97–10.07 cm from −90° to +60°, 10.6–10.9 cm at 120–240°); the IMUPoser
  selection recordings are worst at theirs (9.07 cm at 0°, 9.42 at −30°, 8.45–8.91 elsewhere). The IMU-tuned model is flat
  on the selection recordings (7.62–7.87 cm at every angle). Not followed up yet.

### Calibration policy trained three ways (completed)

`scripts/2. Train/calib_policy.py`, `src/imuposer/models/calib_policy.py`. A small recurrent network (2.8 M parameters)
reads a 5 s window of the uncalibrated sensors and outputs, per free device, a von Mises distribution over its heading
correction; the corrected window goes to the frozen specialist. Drift needs no extra output: at test time the policy runs
on sliding windows and the estimates are combined, either into one heading per recording or into a heading that varies in
time (kernel of 5 s; `calib_search.py --methods est,esttrack`). Training corruption: arbitrary heading and 1°/s drift per
device on the synthetic training windows. Arms: supervised on the injected heading (needs the injected error, so simulated
miscalibration only); the pose reward or the label-free IMU-consistency score as an ordinary loss through the frozen
model; the same rewards by REINFORCE (two sampled corrections, second as baseline); from scratch and, as in the paper,
from the supervised policy at a small constant learning rate.

Real recordings with the calibration removed, the calibrated-trained specialist frozen behind the policy; joint cm (SIP).
DIP / IMUPoser selection participants.

| policy (from scratch) | needs | heading arbitrary, one estimate per recording | heading arbitrary + drift 1°/s, one estimate | heading arbitrary + drift 1°/s, sliding estimate |
|---|---|---|---|---|
| no correction | — | 14.60 (36.2) / 12.87 (27.6) | 14.59 (36.2) / 12.58 (27.0) | — |
| true relative heading | — | 10.64 (28.4) / 8.64 (18.0) | 10.55 (28.3) / 8.61 (18.0) | — |
| supervised, 20,000 steps | injected heading as label | 10.55 (29.4) / 8.24 (16.6) | 10.60 (29.2) / 8.93 (18.1) | 10.63 (29.4) / 8.07 (16.4) |
| IMU consistency, REINFORCE, 10,000 steps | nothing | 10.64 (29.8) / 8.67 (17.3) | 10.83 (29.9) / 9.31 (19.0) | 10.73 (30.1) / 8.50 (17.2) |
| IMU consistency, loss, 10,000 steps | nothing | 10.76 (30.1) / 8.58 (17.1) | 11.03 (30.2) / 9.11 (18.7) | 10.80 (30.1) / 8.43 (17.0) |
| IMU consistency, REINFORCE, concentration capped at κ = 30 | nothing | 10.73 (29.7) / 8.82 (17.6) | 10.87 (29.9) / 9.15 (18.7) | 10.70 (29.6) / 8.52 (17.2) |
| −joint error, REINFORCE, 10,000 steps | pose labels | 10.51 (30.3) / 8.58 (17.2) | 10.81 (30.5) / 9.28 (18.8) | 10.81 (30.7) / 8.39 (17.0) |
| −joint error, loss, 10,000 steps | pose labels | 10.36 (29.6) / 8.39 (16.6) | 10.56 (29.5) / 8.98 (18.1) | 10.66 (30.5) / 8.21 (16.4) |
| joints within 10 cm, REINFORCE, 10,000 steps | pose labels | 10.56 (30.4) / 8.73 (17.6) | 10.76 (30.4) / 9.38 (19.0) | 10.97 (31.2) / 8.60 (17.4) |
| smooth stand-in exp(−error), loss, 10,000 steps | pose labels | 10.47 (29.8) / 8.33 (16.5) | 10.64 (29.7) / 8.96 (18.0) | 10.66 (30.2) / 8.10 (16.2) |
| control for the tuned arms: supervised + 5,000 more supervised steps at lr 1e-5 | injected heading | 10.51 (29.2) / 8.33 (16.8) | 10.60 (29.1) / 9.02 (18.3) | 10.64 (29.3) / 8.26 (16.8) |

On the synthetic validation windows (no correction 12.69 cm, true heading 7.92 cm): supervised 8.49 cm (median heading
error 13°), REINFORCE on the IMU score 8.77 cm (17°), the same score as a loss 8.71 cm (18°).

- **A policy trained with no heading labels at all removes the calibration**: both label-free arms bring the frozen,
  calibrated-trained specialist from 14.60 / 12.87 cm back to its true-heading accuracy (10.64–10.76 / 8.58–8.67 against
  10.64 / 8.64), on real recordings it never saw, from simulated motion only.
- **Drift is handled by estimating on sliding windows**: with 1°/s per device, one heading per recording leaves 0.5–0.7 cm
  on the IMUPoser recordings (9.11–9.31 against 8.61), the sliding estimate removes it (8.43–8.50; supervised 8.07).
- **REINFORCE and the same score as a loss are level** (10.64 / 8.67 against 10.76 / 8.58; sliding with drift 10.73 / 8.50
  against 10.80 / 8.43). The IMU score is differentiable through the frozen model, so the gradient is available and
  REINFORCE has nothing to add; it is also not worse, which was not obvious for a policy trained from scratch from two
  samples a step.
- **With pose labels, from scratch, the loss is 0.15–0.2 cm ahead of REINFORCE** in every column (at the edge of the noise
  floor), and it gets there sooner: REINFORCE spent its first 4,000 steps confidently wrong (60° mean heading error at
  3,000 steps with the concentration already at 170) before recovering to 8.65 cm on the synthetic windows, against 8.59
  for the loss, which was within 0.1 cm of that after 2,000 steps.
- **The thresholded reward, from scratch, is behind its smooth stand-in as a loss**: by 0.1–0.3 cm on DIP and 0.4–0.5 cm on
  the IMUPoser recordings in every column (8.73 against 8.33; sliding with drift 8.60 against 8.10), and 8.88 against
  8.60 cm on the synthetic windows, where REINFORCE peaked at 4,000 steps (8.73) and then lost ground as its
  concentration ran to the cap. This is the opposite of the pose-model result, where the threshold by REINFORCE was the
  best label arm.
- **The supervised policy is 0.2–0.4 cm better on the IMUPoser recordings** (8.24 against 8.58–8.67) and level on DIP. It
  beats "true heading" there (8.24 against 8.64) for the reason given under the search: on these recordings the estimate
  also absorbs the yaw part of the real mounting error.
- Noise floor for what follows: continuing the supervised policy at the small learning rate moves the IMUPoser numbers by
  0.1–0.2 cm (8.24 → 8.33, 8.07 → 8.26) and DIP by less than 0.05 cm.
- The REINFORCE policy's concentration ran to the cap (κ ≈ 500, under 3° of sampling noise) within 3,000 steps, after
  which its two samples are nearly the same correction. A rerun capped at κ = 30 (about 10° of sampling noise throughout)
  ends in the same place: 8.75 cm on the synthetic windows against 8.77, and within 0.15 cm of the uncapped run on the
  real recordings in every column. Keeping the policy exploring does not help it.
- The supervised policy fits its training windows to 5° and the validation windows to 13° (median): it memorises the 46 h
  of training motion. More varied training motion should help the estimator more than a different objective.

**The same policies on the IMUPoser report participants** (scored once, after every estimator arm above was finished;
the plain specialist behind them scores 10.24 cm on these recordings as recorded):

| policy (from scratch) | heading arbitrary, one estimate per recording | heading arbitrary + drift 1°/s, one estimate | heading arbitrary + drift 1°/s, sliding estimate |
|---|---|---|---|
| no correction | 14.77 (32.2) | 14.66 (31.9) | — |
| true relative heading | 10.19 (20.3) | 10.07 (20.1) | — |
| supervised | 9.97 (20.1) | 10.38 (20.7) | 9.89 (19.9) |
| IMU consistency, REINFORCE | 10.04 (20.0) | 10.32 (20.5) | 10.05 (20.0) |
| IMU consistency, loss | 10.05 (20.1) | 10.29 (20.6) | 10.05 (20.0) |
| −joint error, REINFORCE | 9.80 (19.7) | 10.24 (20.4) | 9.82 (19.6) |
| −joint error, loss | 9.77 (19.5) | 10.16 (20.2) | 9.86 (19.5) |

- The conclusions hold on the eight people nothing was chosen on: the two label-free policies bring the frozen model from
  14.8 cm back to the true-heading level (10.04–10.05 against 10.19) and to the level of the calibrated recordings
  (10.24); REINFORCE and the loss differ by at most 0.08 cm in any cell; the sliding estimate removes what drift costs a
  single estimate (10.3 → 10.05).
- Here the supervised policy is only 0.1 cm ahead of the label-free ones, and the policies trained on the pose error are
  the best by 0.2 cm.

**Tuned from the supervised policy** (the paper's recipe: lr 1e-5, 5,000 steps, start = the supervised policy; all
arms completed). Same three conditions, joint cm (SIP), DIP / IMUPoser selection participants; "synthetic"
is the joint error on the synthetic validation windows (start 8.49 cm).

| tuned with | synthetic | heading arbitrary, one estimate | + drift 1°/s, one estimate | + drift 1°/s, sliding estimate |
|---|---|---|---|---|
| control: 5,000 more supervised steps | 8.48 | 10.51 (29.2) / 8.33 (16.8) | 10.60 (29.1) / 9.02 (18.3) | 10.64 (29.3) / 8.26 (16.8) |
| −joint error, loss | 8.39 | 10.51 (29.3) / 8.27 (16.6) | 10.54 (29.2) / 8.90 (18.0) | 10.65 (29.4) / 8.11 (16.4) |
| −joint error, REINFORCE | 8.38 | 10.54 (29.4) / 8.28 (16.6) | 10.58 (29.2) / 8.93 (18.1) | 10.68 (29.5) / 8.18 (16.5) |
| smooth stand-in exp(−error), loss | 8.39 | 10.51 (29.3) / 8.26 (16.6) | 10.54 (29.2) / 8.90 (18.0) | 10.65 (29.4) / 8.11 (16.4) |
| joints within 10 cm, REINFORCE | 8.39 | 10.54 (29.4) / 8.28 (16.6) | 10.57 (29.2) / 8.95 (18.1) | 10.66 (29.5) / 8.18 (16.5) |
| IMU consistency (no labels), loss | 8.48 | 10.54 (29.1) / 8.52 (17.0) | 10.60 (29.0) / 9.14 (18.6) | 10.58 (29.2) / 8.35 (16.9) |
| IMU consistency (no labels), REINFORCE | 8.49 | 10.54 (29.1) / 8.53 (17.0) | 10.60 (29.0) / 9.15 (18.6) | 10.60 (29.2) / 8.36 (16.9) |
| IMU consistency on the selection participants' own unlabelled recordings, loss | 8.50 | 10.46 (28.9) / 8.42 (16.8) | 10.58 (28.9) / 9.14 (18.5) | 10.45 (28.8) / 8.34 (16.9) |
| IMU consistency on the selection participants' own unlabelled recordings, REINFORCE | 8.48 | 10.51 (29.0) / 8.39 (16.8) | 10.65 (29.0) / 9.07 (18.4) | 10.52 (28.9) / 8.19 (16.6) |

- −joint error: REINFORCE and the loss are the same within 0.07 cm everywhere, and both are within 0.15 cm of the
  control, i.e. at the noise floor. On the synthetic windows both gain 0.1 cm of joint error while the heading error gets
  slightly worse (median 13.5° → 14.4–15.3°): they move the correction towards what suits the pose model, not towards
  the injected heading. REINFORCE also raises the concentration (κ 112 → 154); the loss leaves it alone.
- The thresholded reward by REINFORCE and its smooth stand-in as a loss: the same again, and the same as the −joint error
  pair to 0.03 cm. The threshold's advantage on the generative pose model came from training a discrete choice of
  component; a heading estimator has no such choice to make, so there is nothing for it to add here.
- The label-free IMU score, tuned from the supervised policy: REINFORCE and the loss agree to 0.02 cm in every column, and
  neither improves on the control; on the IMUPoser recordings both are 0.1–0.2 cm behind it (8.52–8.53 against 8.33), which
  is the size of the noise floor. The supervised policy is already where this score can take a policy.
- The same score on real, unlabelled recordings (the two selection participants' own, so the IMUPoser half of those two
  rows is scored on recordings the policy was tuned on, with a different simulated corruption): again level, REINFORCE
  against the loss within 0.07 cm except the sliding estimate on the IMUPoser recordings (8.19 against 8.34), and both
  within 0.15 cm of the control. Tuning the estimator on the wearer's own recordings buys nothing measurable.

**Against plain augmentation.** The supervised policy (20,000 steps) in front of each frozen specialist, and the
calibration-free specialist with nothing in front of it, on the same corrupted recordings. Joint cm (SIP), DIP / IMUPoser
selection participants; with drift the policy rows use the sliding estimate.

| frozen pose model | in front of it | heading arbitrary | heading arbitrary + drift 1°/s |
|---|---|---|---|
| plain specialist | heading policy | 10.55 (29.4) / 8.24 (16.6) | 10.63 (29.4) / 8.07 (16.4) |
| trained with mount ≤ 30° | heading policy | 10.25 (27.9) / 7.74 (14.8) | 10.37 (28.0) / 7.58 (14.6) |
| trained with mount + shared random heading | heading policy | 9.98 (27.2) / 8.06 (16.2) | 10.13 (27.6) / 8.19 (16.4) |
| trained with mount, heading and drift removed | nothing | 10.30 (27.8) / 7.63 (15.5) | 10.36 (27.9) / 7.53 (15.3) |
| trained with mount, heading and drift removed | heading policy | 10.40 (28.0) / 7.57 (15.3) | 10.39 (27.9) / 7.56 (15.3) |

With the true relative heading instead of the policy's estimate: plain 10.64 / 8.64, mount-trained 10.30 / 7.91,
mount + shared heading 10.09 / 8.07 (heading arbitrary).

- **An explicit heading estimate and a model trained without calibration end up in the same place**, within 0.3 cm and
  0.7° of SIP. Which one is ahead depends on the data: the estimator in front of the shared-heading specialist on DIP
  (9.98 against 10.30), the calibration-free specialist or the estimator in front of the mount-trained one on the
  IMUPoser recordings (7.53–7.74). ArmPoser and MOSAIC report the same equivalence.
- **A heading estimate in front of the calibration-free specialist adds nothing** (10.40 / 7.57 against 10.30 / 7.63): that
  model has learned to ignore the relative heading, so correcting it gives it no information.
- The policy's estimate is as good as the true relative heading for every frozen model (within 0.15 cm on DIP, better by
  0.2–0.4 cm on the IMUPoser recordings, where it also absorbs the yaw part of the real mounting error).

### The pose model itself tuned on uncalibrated input (completed)

The most literal version of the question: take the `lw_rp_h` generative model that was trained on calibrated input and
tune it the paper's way (lr 1e-5, 5,000 steps, input dropout 0.2) on the synthetic training windows with the calibration
removed — mount up to 30°, arbitrary heading and about 1°/s drift per device, a fresh draw every time a window is used,
the label's root heading in the pocket phone's frame (`AUG_MISCALIB` in the loader; `reward_tune.py` now honours it).
Real recordings, joint cm (SIP), DIP / IMUPoser selection participants; the last column is the calibration-free specialist
trained from scratch with the same corruption (two seeds).

| condition | untuned | −joint error as a loss | −joint error by REINFORCE | from scratch, seed 1 / seed 2 |
|---|---|---|---|---|
| as recorded | 10.09 (28.0) / 9.51 (19.9) | 9.48 (28.0) / 7.54 (15.4) | 9.53 (27.3) / 7.36 (15.3) | 10.46 / 7.60, 10.34 / 7.86 |
| heading arbitrary per device | 15.97 (39.8) / 13.99 (31.0) | 9.66 (28.7) / 7.64 (15.7) | 9.68 (27.9) / 7.55 (15.6) | 10.30 / 7.63, 10.32 / 7.85 |
| heading arbitrary + drift 1°/s | 15.31 (39.2) / 13.78 (31.2) | 9.66 (28.6) / 7.61 (15.5) | 9.67 (27.8) / 7.60 (15.6) | 10.36 / 7.53, 10.32 / 7.85 |
| mount + arbitrary heading + drift | 16.93 (41.4) / 14.50 (32.4) | 9.92 (28.8) / 7.64 (15.7) | 10.04 (28.5) / 7.64 (15.8) | 10.38 / 7.79, 10.34 / 7.92 |
| IMUPoser report participants, as recorded | 10.42 (21.6) | 8.05 (16.2) | 7.95 (16.0) | 8.50, 8.37 |

Three seeds of each arm, mean with the range over seeds in brackets, joint cm, DIP / IMUPoser selection participants:

| condition | −joint error as a loss | −joint error by REINFORCE |
|---|---|---|
| as recorded | 9.48 (9.44–9.52) / 7.56 (7.54–7.59) | 9.49 (9.46–9.53) / 7.44 (7.36–7.50) |
| heading arbitrary per device | 9.76 (9.66–9.83) / 7.62 (7.57–7.64) | 9.68 (9.63–9.73) / 7.58 (7.55–7.61) |
| heading arbitrary + drift 1°/s | 9.67 (9.65–9.70) / 7.59 (7.54–7.62) | 9.66 (9.60–9.72) / 7.59 (7.56–7.62) |
| mount + arbitrary heading + drift | 9.94 (9.91–10.00) / 7.61 (7.58–7.64) | 10.04 (9.98–10.09) / 7.66 (7.64–7.69) |
| IMUPoser report participants, as recorded | 8.05 (8.02–8.07) | 7.98 (7.95–8.02) |

The other three arms (one seed each), joint cm (SIP), DIP / IMUPoser selection participants:

| condition | joints within 10 cm by REINFORCE | its smooth stand-in exp(−error) as a loss | control: continued likelihood training on the same windows |
|---|---|---|---|
| as recorded | 10.21 (27.8) / 7.63 (15.5) | 9.46 (28.2) / 7.51 (15.3) | 10.20 (27.9) / 9.13 (18.5) |
| heading arbitrary per device | 10.39 (28.0) / 8.00 (16.6) | 9.81 (29.0) / 7.66 (15.7) | 10.41 (28.8) / 8.99 (18.4) |
| heading arbitrary + drift 1°/s | 10.40 (28.2) / 7.98 (16.4) | 9.66 (28.9) / 7.61 (15.5) | 10.37 (28.5) / 8.94 (18.3) |
| mount + arbitrary heading + drift | 10.80 (29.1) / 8.09 (16.7) | 9.92 (29.1) / 7.64 (15.6) | 10.73 (29.1) / 8.73 (17.7) |
| IMUPoser report participants, as recorded | 8.01 (16.7) | 7.97 (16.1) | 9.44 (19.3) |

The control's jitter is 0.95–1.4 against 0.2–0.4 for the reward arms; at 2,000 steps it was at 9.95 / 8.77 cm (DIP / report
participants, as recorded).

On the synthetic validation windows with the calibration removed: 14.91 cm untuned; the loss 8.83 after 1,000 steps and 8.67
after 5,000; REINFORCE 8.79 after 3,000 and 8.65 after 5,000. At 2,000 steps on the real recordings both are 0.1–0.25 cm
behind their final values (heading arbitrary: loss 9.76 / 7.78, REINFORCE 9.79 / 7.79).

- **Yes: REINFORCE on uncalibrated input makes the calibrated-trained model calibration-free.** After 5,000 small steps it
  is flat across every condition (9.5–10.0 cm DIP, 7.4–7.6 cm IMUPoser) where the untuned model goes from 10.1 / 9.5 to
  16.9 / 14.5, on real recordings it never saw.
- **The same term as an ordinary loss does it equally well.** The two are within 0.12 cm on DIP and 0.18 cm on the IMUPoser
  recordings in every row, with no consistent sign in joint error. REINFORCE's output is steadier (jitter 0.19–0.25 against
  0.35–0.38) and its DIP angle error is 0.3–0.8° lower; the loss gets most of the way sooner. Over three seeds each the
  means differ by at most 0.12 cm and the sign changes from row to row, with seed ranges of the same size: a tie.
- **What removes the need for calibration is seeing uncalibrated input, whatever the objective.** Continued likelihood
  training on the same windows is flat across the conditions too (10.2–10.7 cm DIP, 8.7–9.1 cm IMUPoser, against
  15.3–16.9 / 13.8–14.5 untuned). The pose reward then decides the level: the −joint error arms are 0.65–0.8 cm better on
  DIP and 1.1–1.7 cm better on the IMUPoser recordings than that control, with far less jitter (0.2–0.4 against 0.95–1.4).
- **Here the thresholded reward by REINFORCE loses to its smooth stand-in as a loss**: 0.6–0.9 cm behind on DIP in every
  condition and 0.1–0.45 cm behind on the selection participants (level on the report participants as recorded, 8.01
  against 7.97). The stand-in lands where the −joint error loss does. My reading: the threshold's advantage on
  calibrated input (Results 3) was about committing to one mixture component; with the calibration removed, most of what
  there is to learn is where the components should be, and that is what a gradient gives.
- **Either is better than the model trained that way from scratch on DIP** (9.66–9.68 against 10.30–10.32 with arbitrary
  headings) and level with it on the IMUPoser recordings: starting from the calibrated model keeps what that model was
  better at.
- **It is also the largest gain on the recordings as recorded of anything in this study**: 9.51 → 7.36–7.54 cm on the
  selection participants and 10.42 → 7.95–8.05 cm (SIP 21.6 → 16.0–16.2) on the report participants, ahead of the
  IMU-consistency loss (8.91) and of the from-scratch specialists (8.22–8.72). As with the specialists, this is the mount
  part of the augmentation meeting the real mounting offsets of these recordings. What carries it is the input corruption;
  the way the pose error is fed back (loss or REINFORCE) makes no difference to it.
- Predicted motion falls to 0.5–0.6 of the labelled joint speed, as in the other tuned arms.

## IMU consistency on the campaign's own models (completed: gains on the two selection participants, worse on the eight report participants; not adopted)

The campaign's models are transformers for watch on each wrist + phone in the right pocket (`lw_rw_rp`, 25 fps): a small
control (S20, 3.3 M parameters) and the headline ensemble H5 = three regressors (L60 and L120, 25.6 M each; XL, 57.5 M) and
two flow models. Only the loss form of the IMU-consistency score is used here (it was the better form on every model
above): `reward_tune.py --reward imu --mode loss --dropout -1 --train_combo lw_rw_rp --lr 1e-6 --bs 64`, Adam, the model's
own dropout left on. Tuning data: unlabelled real recordings (`--real_files`, 125-frame windows; fig3 `tools/ci_run.sh`) or
the synthetic training set of this study (the 17 original AMASS sets, no real data; `tools/ci_syn.sh`). Scored like the
campaign's headline: SIP in degrees (also MPJRE, joint cm, mesh cm) on the two selection participants (33 recordings,
22,243 frames), inputs with MountNet v2's per-participant mount correction unless a row says "as recorded". Nothing in
this section was chosen on the report participants; they were scored once, at the end, with the protocol written down
beforehand, and **they reverse the result**: read the selection-participant tables below with that in mind.

**L60 alone, selection participants.**

| L60 | SIP ° | MPJRE ° | joint cm | mesh cm |
|---|---|---|---|---|
| untuned | 12.19 | 13.56 | 6.13 | 7.17 |
| tuned on the two selection participants' own unlabelled recordings (183 windows), 1,600 steps | 11.28 | 13.13 | 5.57 | 6.66 |
| each participant tuned and scored separately, 1,600 steps | 11.33 | | | |
| each participant scored with the model tuned on the *other* participant, 1,600 steps | 11.22 | | | |
| tuned on the synthetic training set only (no real recordings), 1,600 steps | 11.32 | 13.18 | 5.59 | 6.66 |
| same, second tuning seed | 11.32 | 13.18 | 5.58 | 6.65 |
| control: ordinary supervised fine-tune on the same synthetic data, 1,600 steps | 11.99 | 13.12 | 5.90 | 7.03 |
| consistency + the supervised term at about equal weight, synthetic data, 3,200 steps | 12.06 | 13.23 | 5.81 | 6.94 |
| same with the supervised term at a tenth of that weight, 2,400 steps | 11.69 | 13.13 | 5.65 | 6.75 |

Over the steps (SIP): on the real recordings 12.44 / 12.10 / 11.56 / 11.33 / 11.28 / 11.38 / 11.55 after 100 / 400 / 800 /
1,200 / 1,600 / 2,400 / 3,200; on synthetic data 11.95 / 11.57 / 11.32 / 11.46 / 11.70 after 400 / 800 / 1,600 / 2,400 / 3,200.
Per participant (untuned → own recordings → the other participant's): P1 14.06 → 12.64 → 12.69, P2 9.85 → 9.69 → 9.38.
Tuned on every other recording of both wearers: the tuned half 12.25 → 11.11, the unseen half 12.13 → 11.46.

The synthetic-tuned checkpoints on the inputs **as recorded** (no mount correction): 13.04 untuned → 13.78 / 13.75 / 13.95 /
14.37 / 14.73 after 400 / 800 / 1,600 / 2,400 / 3,200 steps. The supervised control: 13.23.

What did not help (L60, real recordings unless noted): SGD at lr 1e-3 instead of Adam 11.67 at best with MPJRE 13.90
(3e-3 worse); dropout off while tuning 11.94; an anchor to the pretrained output (weight 0.1) 12.57–12.66; training only
the input projection 12.12; only the output head 12.84–13.05; lr 1e-7 follows the same curve ten times slower (12.22 after
3,000 steps).

**All members and the ensemble, selection participants, SIP °.**

| | untuned | tuned on the selection participants' unlabelled recordings, 1,600 / 2,400 steps | tuned on synthetic data only, 1,600 / 2,400 / 3,200 steps |
|---|---|---|---|
| L60 | 12.19 | 11.28 / 11.38 | 11.32 / 11.46 / 11.70 |
| L120 | 12.20 | 12.13 / 12.06 | 11.90 / 11.86 / 11.97 |
| XL | 12.59 | 11.90 / 11.84 | 12.20 / 12.32 / 12.51 |
| the three regressors together | 11.96 | 11.58 / 11.59 | 11.58 / 11.67 / 11.87 |
| H5: tuned regressors + the two flow models untouched | 11.79 | 11.27 / 11.13 | 11.31 / 11.15 / 11.08 |

H5, other metrics (MPJRE ° / joint cm / mesh cm): untuned 12.91 / 5.85 / 6.83; synthetic-tuned 2,400 steps 12.88 / 5.58 /
6.65; tuned on the real recordings 2,400 steps 12.86 / 5.56 / 6.64. Dropping or re-timing members changes nothing beyond
0.1° (L60 at 1,600 + XL + flows 11.15; L60 at 2,400 + XL + flows 11.08; L60 + flows 11.44; the flows alone 12.48).

**The small control (S20)**, tuned on the selection participants' recordings: 12.20 → 11.84 after 300–400 steps, then worse
(14.26 after 2,000); on the inputs as recorded 14.64 → 14.94 (250 steps) → 16.44 (2,000). Its checkpoints were also scored
on the report participants in that first probe and were worse there (14.09 → 14.63 after 250 steps, 18.42 after 2,000), which
is why the larger models were then studied on the selection participants only. Writing the measured sensor orientations
straight into the output is worse (+0.14); 300 iterations of fitting the pose to the sensors gain 0.11.

On the selection participants:

- **The loss improves every member and the ensemble**: L60 12.19 → 11.3, the ensemble 11.79 → 11.1–11.3.
- **The effect is not an adaptation to the wearer or to the recordings.** The model tuned on the other participant, on
  half of the recordings, or on synthetic data with no real recording at all gains as much as the model tuned on the
  recordings it is scored on (11.22–11.33 against 11.28). It is a change to the model.
- **It depends on the input calibration.** On the recordings as recorded the same checkpoints are worse than the untuned
  model (13.04 → 13.95). The tuned model takes a sensor's orientation to be its bone's orientation; that is wrong by
  15–25° before MountNet's correction.
- **Reward up, accuracy down, on synthetic data only.** On held-out synthetic windows the tuned L60 gets worse while it
  gets better on real recordings (synthetic SIP 15.41 → 16.14 at 1,600 steps and 17.41 at 3,200; sensor mismatch 8.9° → 2.2°).
  Adding the supervised term repairs the synthetic side (14.59) and removes most of the real gain (12.06). So agreement with
  the sensors is not the whole explanation; the diagnostics further down point to the part the loss leaves free, the
  pelvis.
- The plain supervised fine-tune on the same clean synthetic data explains 0.2° of the 0.9° in SIP, and all of the gain
  in MPJRE (13.56 → 13.12).
- The first hundred steps make things worse (12.44 at 100 steps) before the gain arrives, at every learning rate, so a
  short run misleads. The individual regressors peak between 1,600 and 2,400 steps; the ensemble is still improving at
  3,200 while its members are past their own best.
- The gain needs the whole network: the input projection alone does nothing, the output head alone does harm.
- The two tuning seeds agree to the second decimal, as on the study's models.

**Protocol for the report participants, fixed before anything was scored on them** (commit b20b7fd). Primary: H5 with
its three regressors tuned for 2,400 steps on the synthetic training set (the checkpoints of the table above), flow models
untouched, MountNet v2-corrected inputs. Reported next to it, whatever they show: the same at 1,600 and 3,200 steps, and
the ensemble whose regressors were tuned on the selection participants' unlabelled recordings (2,400 steps). One run.

**Report participants (eight people, 134 recordings, 81,478 frames), that one run.**

| report participants, MountNet v2-corrected inputs | SIP ° | MPJRE ° | joint cm | mesh cm |
|---|---|---|---|---|
| H5 untuned (the headline; reproduced in this run) | 12.38 | 14.08 | 6.12 | 7.16 |
| **primary: H5, regressors tuned on synthetic data, 2,400 steps** | **13.09** | 14.57 | 6.33 | 7.43 |
| same, 1,600 steps | 12.93 | 14.52 | 6.27 | 7.37 |
| same, 3,200 steps | 13.25 | 14.64 | 6.40 | 7.50 |
| H5, regressors tuned on the selection participants' recordings, 2,400 steps | 12.94 | 14.53 | 6.31 | 7.40 |
| the three regressors, untuned | 12.70 | 14.32 | 6.23 | 7.27 |
| the three regressors, tuned on synthetic data, 2,400 steps | 14.57 | 15.15 | 6.76 | 7.85 |
| L60 untuned | 12.80 | 14.45 | 6.28 | 7.30 |
| L60 tuned on synthetic data, 1,600 / 2,400 steps | 13.99 / 14.59 | 15.08 / 15.31 | 6.61 / 6.84 | 7.68 / 7.92 |

- **Negative on the people it was not selected on.** The ensemble gets worse by 0.55–0.87° (12.38 → 12.93–13.25), L60 alone by
  1.2–1.8°, in every metric, and more with more steps. The same change improved the two selection participants by 0.5–0.9°.
  The campaign's headline stays 11.79 / 12.38 / 12.25 (selection / report / all).
- **Two participants were not enough to select this.** The gain on them was large against every noise estimate I had
  (two tuning seeds identical, three members, three sources of tuning data), and it held when one participant was tuned on
  the other; it still did not carry to the other eight. The small control's first probe had shown the same split
  (selection 12.20 → 11.84, report 14.09 → 14.63) and I gave it too little weight because that model then degraded quickly.
- Tuning on real recordings of other wearers instead of synthetic data makes no difference on the report participants
  either (12.94 against 12.93–13.09).

**Why the two groups differ** (diagnostics run after the report-split result; they use the labels and choose nothing).
L60 untuned → tuned on synthetic data for 1,600 steps, SIP °:

| participant, MountNet-corrected inputs | untuned | tuned | change |
|---|---|---|---|
| P1 (selection) | 14.06 | 12.74 | −1.32 |
| P2 (selection) | 9.85 | 9.54 | −0.31 |
| P3 | 13.13 | 15.38 | +2.25 |
| P4 | 12.74 | 14.50 | +1.76 |
| P5 | 9.83 | 11.38 | +1.55 |
| P6 | 14.68 | 15.83 | +1.15 |
| P7 | 12.17 | 12.80 | +0.63 |
| P8 | 13.63 | 14.75 | +1.12 |
| P9 | 14.08 | 16.20 | +2.12 |
| P10 | 11.91 | 11.15 | −0.76 |

| input | selection: untuned → tuned | report: untuned → tuned |
|---|---|---|
| as recorded | 13.04 → 13.95 | 14.40 → 16.95 |
| MountNet v2 correction (per participant, no labels) | 12.19 → 11.32 | 12.80 → 13.99 |
| ground-truth mount offset per participant | 12.02 → 11.14 | 12.65 → 13.60 |
| ground-truth mount offset per recording | 11.43 → 10.29 | 12.40 → 13.20 |
| ideal sensors (the labelled bone orientation as the sensor reading) | 10.72 → 9.25 | 11.24 → 11.74 |

Error of single bones, relative to the pelvis as the metric measures it (untuned → tuned, degrees):

| | forearms (sensed) | right thigh (sensed) | left thigh | upper arms |
|---|---|---|---|---|
| selection, MountNet-corrected | 15.2 → 15.0, 17.9 → 17.8 | 8.3 → 8.7 | 10.9 → 9.3 | 15.1 → 13.4, 14.5 → 13.9 |
| report, MountNet-corrected | 18.2 → 19.4, 16.3 → 18.0 | 10.7 → 11.6 | 9.6 → 10.1 | 15.6 → 17.1, 15.3 → 17.2 |
| selection, ideal sensors | 10.6 → 6.9, 10.3 → 6.8 | 6.3 → 6.4 | 10.2 → 8.7 | 14.9 → 11.9, 11.5 → 10.0 |
| report, ideal sensors | 12.8 → 9.8, 11.8 → 9.7 | 8.6 → 9.2 | 8.8 → 9.3 | 13.8 → 13.7, 13.8 → 14.8 |

- **Seven of the eight report participants get worse, one gets better; both selection participants get better.** Three of
  ten people gain, and the selection split happened to hold two of them.
- **It is not the quality of the mount correction.** The tuned model is worse on the report participants with the
  ground-truth mount offsets too, and even with ideal sensor orientations (11.24 → 11.74), where the selection participants
  gain 1.5°. MountNet's residual offsets do not separate the groups either (`mount_diag.py` on the corrected files: wrists
  6–17° for the selection participants, 3–18° for the others).
- **What the tuning does is tie the limbs to the sensors in the world frame, and the metric is taken relative to the
  pelvis, which no sensor observes.** With ideal sensors the tuned model's sensed forearms and thigh are right in the
  world, so their remaining error is mostly the error of its pelvis: 6.4–6.9° for the selection participants, 9.2–9.8° for the
  report participants. Where the pelvis is inferred well the whole arm chain improves (upper arms 14.9 → 11.9); where it
  is not, the pelvis error is passed on to every limb and the upper arms and thighs get worse. The untuned model follows
  its sensors less closely and so depends less on its pelvis estimate. This is the same limit that made fitting poses to
  the sensors at test time neutral earlier in the campaign.
- So the IMU-consistency score rewards agreement in a frame the evaluation does not use. My reading of why it helped
  the models earlier in this study and not these: those models disagreed with their sensors by 10–13° untuned, so the
  agreement itself was their larger error; the campaign's models start at a few degrees, and what is left is the pelvis.
  The earlier gains were also read on the same eight report participants, so they do not rest on the two selection
  participants.

**The selection-split gain was a constant shift (added 29 Nov, 15:55 ET; `shift_kind.py`, `subject_bias.py` on saved
predictions of L60 untuned and tuned 1,600 steps on synthetic data; uses the labels).** Tuning turns the predicted hip
and shoulder orientations by the same constant on both splits (left hip −4° about the flexion axis, each shoulder about
6°, right hip under 2°).

| SIP ° | selection: untuned → tuned | report: untuned → tuned |
|---|---|---|
| as scored | 12.19 → 11.32 (−0.88) | 12.80 → 13.99 (+1.19) |
| the untuned model with only that constant shift applied | 11.09 (−1.11) | 13.55 (+0.75) |
| each participant's own constant offset removed from both | 9.73 → 10.03 (+0.30) | 10.44 → 10.87 (+0.42) |

- The two selection participants share an offset between prediction and label that the report participants do not have
  (left hip +6° / +5° about the flexion axis, left shoulder −7° / −5° about its third axis). The tuned model's shift
  happens to cancel it: applying the shift alone to the untuned predictions gives more than the whole selection gain.
- With every participant's own constant taken out, the tuned model is no better on the selection split (+0.30, 14 of 33
  recordings better, 95 % interval −0.10 to +0.71) and worse on the report split (+0.42, 37 of 134 better, interval
  +0.23 to +0.63). So apart from a constant that suits two people, the fine-tune does not improve the motion estimate;
  the "three of ten people gain" above is the same constant suiting P1, P2 and P10 (P10 with its own constant removed:
  +0.27).
- **I should have run this check before spending the report run.** It is the filter adopted on 27 November for
  test-time settings (heading and acceleration-scale shifts failed it the same way), I did not apply it to a fine-tune,
  and it would have said "do not run" from selection-split data alone. The pre-registered run gave the same verdict.

## Appendix — the first set of runs (input dropout off while tuning)

The first runs of the shortcut policy tuned with the regressor's input dropout switched off, and the first generative
model was pretrained without it. That alone costs 0.6–0.9 cm on real data (ordinary training continued, dropout off:
DIP 14.02 → 14.65 at 2,000 steps → 14.93 at 10,000; with dropout on 14.28), which made every label arm look harmful.
The tables above are the reruns with dropout on. The dropout-off record (10,000 steps, lr 1e-6, 1 · 2 · 3 devices):

| run | DIP joint cm | IMUPoser joint cm |
|---|---|---|
| untuned | 14.02 · 11.75 · 10.01 | 13.47 · 11.69 · 9.80 |
| 1 −joint error, REINFORCE | 14.46 · 12.10 · 10.20 | 14.18 · 12.13 · 9.98 |
| 1 −joint error, loss | 14.70 · 12.20 · 10.19 | 14.50 · 12.41 · 10.21 |
| 2a within 10 cm, REINFORCE | 14.26 · 11.95 · 10.20 | 13.74 · 11.74 · 9.75 |
| 2b TAIHRI blend, REINFORCE | 14.30 · 12.03 · 10.18 | 13.95 · 11.92 · 9.83 |
| 3 IMU consistency, REINFORCE | 13.28 · 11.36 · 9.79 | 12.54 · 10.77 · 9.06 |
| 3 IMU consistency, loss | 12.70 · 11.04 · 9.45 | 10.58 · 9.64 · 8.67 |
| 3 loss, lr 1e-5 | 13.11 · 11.62 · 10.10 | 10.43 · 9.94 · 9.31 |
| 3 REINFORCE, lr 1e-5 | 14.05 · 12.73 · 11.32 | 10.93 · 10.42 · 9.84 |

First generative model (pretrained without dropout; lr 1e-5, 5,000 steps): untuned 15.87 · 12.63 · 10.20 /
15.73 · 13.37 · 10.72; within 10 cm REINFORCE 14.60 · 11.94 · 9.95 / 14.50 · 12.34 · 9.98; −joint error REINFORCE
14.67 · 12.03 · 9.94 / 14.59 · 12.58 · 10.18.
