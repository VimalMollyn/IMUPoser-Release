<!-- Saved by the lead from the team's hand-back message (sub-agents could not write report files); text unchanged from the heading on. -->

# Team D — model and objective redesign (16 December 2026)

Six-IMU pose (TransPose / PIP / DIP setting). Baseline for every comparison: `s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k` (4.8 M, 950 h, 10° twist, 90,000 steps): TotalCapture not adapted 11.09 / 11.18 SIP (two seeds), DIP-IMU test 12.36 / 12.35 after the fine-tune, 12.13 / 12.17 after joint training.

**In short.** Three options are implemented behind default-off flags in a copy of the trainer, smoke-tested on fig3 (CPU), with one launch line each:

1. `--ctx 4` — a summary of the whole recording, pooled across windows and fed back to every frame, trained with one mounting rotation per recording instead of per window. Aimed at sensor mounting, which a 2 s window cannot see.
2. `--stok 1` — a second learned vector for the kind of sensor signal (synthetic / measured), separate from the dataset vector, trained on measured Nymeria and its synthetic twin. Aimed at the synthetic-to-real gap on TotalCapture.
3. `--loss geo` — the scored angle as the loss (median-seeking) instead of the squared 6D error (mean-seeking). Aimed at poses the six sensors leave open.

What I expect: the first has a supported route to 0.3–0.5° SIP on TotalCapture (second run of two) and removes the twist recipe's cost in angular error; the second is a cheap test of a specific hypothesis with perhaps a one-in-five chance of 0.3° or more; the third is unlikely to reach 0.5° alone. **I found no model-side change with evidence for 0.5° on DIP-IMU test after adaptation** (finding 7). All gain figures below are estimates, not measurements: I ran no training and no evaluation of real models, only read finished results and ran CPU smoke tests.

---

## 1. Findings

Sources: `autoresearch/SIX_IMU_SCALING.md` (entries cited by their time stamp), the memory notes, and the `final.json` / `log.jsonl` files under fig3 `ckpt_six/` (read 17 Dec 01:50 UTC). SIP in degrees unless said otherwise.

### 1. More than half of the headline error is already there with perfect synthetic sensors

The synthetic validation set (285 held-out AMASS clips, clean bone-aligned sensors, AMASS labelling) is scored at every evaluation but rarely quoted in SIP. From the finals:

| model (twist recipe, 90,000 steps unless noted) | validation SIP | TotalCapture SIP | DIP-IMU test, joint |
|---|---|---|---|
| 4.8 M (baseline, two seeds) | 7.98, 7.97 | 11.09, 11.18 | 12.13, 12.17 |
| 4.8 M, 400,000 steps | 6.81 | 11.08 | – |
| 10.7 M (three seeds) | 7.40, 7.38, 7.34 | 10.84, 10.96, 10.90 | 11.77, 11.89, 12.11 |
| 10.7 M, 360,000 steps | 6.24 | 10.81 | 11.56 |
| 25 M + RoMo (two seeds) | 6.79, 6.69 | 10.68, 10.70 | 11.65, 11.51 |
| 25 M + RoMo, 180,000 steps | 6.02 | 10.90 | 11.65 |

Even the best models leave 6.0–6.8° on motion from the training distribution with exact sensors and matching labels: between a half and three quarters of the real-sensor numbers. The upper arms and upper legs are the bones no sensor sits on, and what the six sensors leave open about them is the largest single part of the error. The part specific to real sensors is 3–4° on TotalCapture and 4–5° on DIP-IMU test. (The validation clips share subjects and data sets with training, so 6–8° is a lower estimate of the synthetic-only part.)

### 2. What size and steps gain on synthetic data mostly does not reach real sensors; what temporal context gains does

Same finals, differences of means:

| change | validation SIP | TotalCapture | DIP-IMU test, joint | share reaching TotalCapture / DIP-IMU |
|---|---|---|---|---|
| look-ahead: online → offline, 4.8 M | 9.40 → 7.98 (−1.42) | 12.26 → 11.14 (−1.12) | 13.30 → 12.15 (−1.15) | 79 % / 81 % |
| look-ahead: online → offline, 10.7 M | 8.79 → 7.37 (−1.41) | 11.98 → 10.90 (−1.08) | 13.02 → 11.92 (−1.09) | 76 % / 77 % |
| steps: 90,000 → 400,000, 4.8 M | 7.98 → 6.81 (−1.17) | 11.14 → 11.08 (−0.06) | – | 5 % / – |
| steps: 90,000 → 360,000, 10.7 M | 7.37 → 6.24 (−1.13) | 10.90 → 10.81 (−0.09) | 11.92 → 11.56 (−0.36) | 8 % / 32 % |
| size: 4.8 M → 25 M | 7.98 → 7.00 (−0.98) | 11.14 → 11.02 (−0.12) | 12.15 → 11.83 (−0.32) | 12 % / 33 % |
| size: 4.8 M → 57 M (one seed) | 7.98 → 6.83 (−1.15) | 11.14 → 11.12 (−0.02) | 12.15 → 11.91 (−0.24) | 2 % / 21 % |

This is the plateau in one table: a degree gained on synthetic data by more capacity or more steps is worth 0.0–0.1° on TotalCapture and about 0.3° on DIP-IMU test, while a degree gained by giving the model more context is worth 0.8° on both. My reading (not tested): larger and longer-trained models get better at inverting the synthetic sensor signal itself, which real sensors do not reproduce; context adds information that survives the change of sensor. So the changes worth trying give the model information or conditioning that is valid on real sensors, rather than fitting the synthetic mapping more closely.

### 3. Mounting is constant over a recording and invisible in 2 s, so today the model can only hedge

- Fitted with labels on the plain 4.8 M model, one rotation per sensor and subject takes TotalCapture from 11.95 to 11.04 on sequences it was not fitted on (10.71 fitted per sequence); 0.54° of it is shared by all subjects, the rest individual ("Update 21:02 ET, 4 Dec", "23:02 ET, 4 Dec").
- Training with a random rotation per window gets part of it blind: twist only 11.54 → 11.09 / 11.18. The size of the twist hardly matters (5° 11.21, 10° 11.09 / 11.18, 15° 11.16), and rotations on every axis give nothing (6°: 11.98 against 11.91; 3° on the measured mix: 11.50 against 11.54). A blind rotation teaches the model to stop trusting that part of the sensor, not to correct it.
- The price is visible wherever sensors sit on the bones: validation angular error 3.77 → 5.21, DIP-IMU not adapted 8.82 / 8.72 → 11.40 / 11.53 angular, held-out public Xsens recordings +1.1 to +2.5° angular at every size ("04:03 ET, 10 Dec"), DIP-IMU after the fine-tune 6.32 → 6.54. The notes' own conclusion: "there is no setting that is best on both" ("14:02 ET, 5 Dec").
- The only label-free estimate tried is the untrained one (`six_selfcal.py`): 11.95 → 11.72, rotations in the right direction and too small, with the remark "a stronger label-free estimator would have to be trained for the purpose … not started" ("17:02 ET, 5 Dec"). In the three-sensor campaign a trained estimator pooled per wearer was the largest single gain (13.83 → 12.38, `mount-offset-headroom.md`).
- Not measured anywhere: what the label-fitted rotations still give on the twist baseline. Worth one run of `six_mount_oracle.py` on `s6_d256x6_noTC_AXdirBE_tok_mounttw10_90k` by the test-time team before the second run of proposal 1.

### 4. What the model learns about measured sensors is tied to Nymeria's dataset vector

With identical clips and labels, measured instead of synthetic Nymeria sensors are worth 1.52° (AnDy), 1.96° (Virginia Tech) and 0.80° (Emokine) on recordings from other laboratories, asked with Nymeria's vector, but 0.20° on TotalCapture, asked with the AMASS vector, and nothing on DIP-IMU test ("01:32 ET, 7 Dec", "21:32 ET, 6 Dec"). The notes explain the difference by the benchmarks. A second explanation fits the same numbers and has not been tested: the dataset vector carries two things at once, the labelling and the kind of sensor signal. The AMASS vector has only ever been trained with synthetic signals, so asking for "AMASS labelling" also asks for "synthetic sensors", which TotalCapture is not.

### 5. The loss asks for the mean pose, the metric rewards the median

The loss is the squared error of the 6D numbers; its minimiser is the mean of all poses compatible with the input. The metrics are mean angles; their minimiser is the median. The two differ where the compatible poses are skewed or fall in two groups, and by finding 1 the bones in question are exactly the scored ones. No result of ours measures how skewed they are; this is an argument, not an observation. The earlier negative result on loss shaping (`SIP_LOSS_W`, `NEWDATA_RESULTS.md` §13) weighted the four SIP joints more inside the same squared error (three sensors, not adapted): it changed which joints the mean is fitted to, not mean against median.

### 6. Window length is the one basic axis the study never varied

All 463 runs under `ckpt_six/` have T = 120. Evidence on whether longer would help is mixed. For: context is the lever that transfers (finding 2). Against: equal and Hann window weights score the same (11.10 against 11.11, "00:39 ET, 2 Dec"), so a frame near the edge of its window is predicted about as well as one in the middle, which suggests most of the look-ahead gain comes from the first fraction of a second; and most training clips are short (median 6.7 s AMASS, 5.7 s BONES-SEED, 3.7 s RoMo; only Nymeria at 15 min, Embody at 30 s and DIP-IMU train at 102 s can teach long context). The check costs no code (section 2, "Checks without new code").

### 7. DIP-IMU test after adaptation: nothing found on the model side

Rotations on the input do nothing there (12.53 → 12.55, "23:32 ET, 4 Dec"); size, data and steps all end at 11.56–11.65 ("23:32 ET, 15 Dec"); by finding 2 the synthetic route would need 1.5° more on validation for 0.5° here. The scored upper-arm and upper-leg labels of DIP-IMU come from sensors on those segments that the six-sensor input does not contain, so each test subject's label offsets cannot be inferred from the input. Whether that is the floor is for the error-decomposition team to measure (per-subject constants removed, after joint training). None of the three proposals is expected to move this number by 0.5°.

### 8. For the other teams (seen while reading, not followed up)

- "Pelvis sensor against the labelled root orientation: 1.6° (DIP), 6.2° (TotalCapture)" (checks at the top of `SIX_IMU_SCALING.md`). Every output is relative to the pelvis sensor and every label to the labelled root; unless those 6.2° are a frame offset shared by all sensors, they enter every joint. The baseline's twist recipe leaves the pelvis sensor exact. A split into constant per take and varying in time would say whether it can be calibrated.
- DIP-IMU has never been asked with Nymeria's (suit-skeleton) vector before adaptation. If it is far closer than the AMASS vector's 22.4°, starting the fine-tune from it (`--token_as nymeria`) costs nothing.
- The last nine input numbers are the pelvis orientation with its heading. One evaluation with the test recordings turned about the vertical shows whether predictions depend on it.

---

## 2. Proposals, ranked

### Files

| | |
|---|---|
| trainer copy with the three flags | `autoresearch/agents/model/six_imu.py`; fig3: `$B/agents/model/six_imu.py` (md5 `809add6f7c04c57794601cfd8a92ddf8` in both places) |
| patch against `scripts/2. Train/six_imu.py` | `autoresearch/agents/model/six_imu.patch` (111 lines added, 20 removed; one file for the three flags because they share the plumbing; applying it to the original reproduces the copy byte for byte) |
| launcher: pretraining, fine-tune, joint, as `q_chain.sh` | `autoresearch/agents/model/chain.sh`; fig3: `$B/agents/model/chain.sh` |
| smoke test, unit checks, step timing | `smoke.sh`, `checks.py`, `cost.py` (same two places); output: `autoresearch/agents/model/smoke_fig3.log` |

Which hunks belong to which flag. `--ctx`: `CTX_EVAL`, `Windows.batch(K)`, `Seq.ctx_run`, the summary pass in `predict`, the shared rotation in the training loop. `--stok`: `NG`, `sensor_of`, `Windows.gid`, the `stok` embedding, `tg` / `% NG` in `train`, `--sensor` in `eval`. `--loss geo`: `Net.pose_loss`. The first hunk (how the file finds the repository) only lets a copy outside the checkout run.

**Default path unchanged** (smoke test A): the original file and the copy, same arguments and seed, 6 steps: `weights after 6 steps identical: True | log.jsonl identical: True | final.json identical: True | meta.json identical: True`. Unit check 1: initial weights, batches, loss, outputs and `predict()` identical. A fine-tune or joint run takes all three options from its checkpoint, so `chain.sh` passes them to the pretraining stage only.

**Cost** (`cost.py`, 4.8 M, CPU, batches of 64): step 0.78 s baseline, 0.78 s `--ctx 4`, 0.77 s `--stok 1`, 0.81 s `--loss geo`; an evaluation pass 1.26× with `--ctx` (the summary pass), 1.0× otherwise. So each screening chain costs what the baseline chain cost: 8.4–11 h pretraining on a shared card, 0.2 h fine-tune, 0.8 h joint.

**Loading the new checkpoints elsewhere.** `six_eval_files.py`, `six_mount_oracle.py`, `six_blend.py` and `six_selfcal.py` import the trainer from `scripts/2. Train/`; they can load a `--ctx` or `--stok` checkpoint only once the patched file is installed there. For a `--stok` model they then ask for synthetic sensors unless `six.NG` is added to the group id of measured data.

---

### Proposal 1 — `--ctx 4`: a summary of the whole recording, and one mounting per recording

**Mechanism.** Training rows come as four windows of one recording that share one random mounting rotation; after the first third of the layers each window is reduced to its mean feature, the means are averaged over the recording (the four windows in training, every window of the recording at test time) and fed back to all frames through a small MLP that starts at zero. The model can then estimate what is constant over a recording from all of it and condition on it, instead of hedging inside every 2 s window.

**Why here.** Finding 3: the headroom is measured with labels (0.91° SIP on the plain model), the blind version gets half of it and pays 1.1–2.5° of angular error elsewhere, the untrained label-free estimate gets a quarter, a trained one was never built for six sensors, and it was the largest gain with three. Finding 2: it adds context, the kind of gain that has transferred. It is not the test-time team's job because the model has to be trained to use the summary.

**Two runs, in this order.**

1. *Same twist as the baseline, plus the summary* (the only change, so a clean comparison). This run asks whether the mounting can be identified from a recording at all, and has two readouts that the baseline log gives for free: angular error on DIP-IMU before adaptation and on validation, where the twist costs 2.6° and 1.4°.
   ```
   bash $B/agents/model/chain.sh <gpu> d256x6_noTC_AXdirBE_tok_mounttw10_ctx4_90k \
     "--d 256 --layers 6 --mount 10,0,0,10,0,0,0,10,0,0,10,0,0,0,0,0,0,0 --ctx 4"
   ```
2. *Only if run 1 passes its first test:* rotations on all axes and all six sensors, which is where the SIP margin on TotalCapture is (the twist alone was 0.20° of the 0.91°).
   ```
   bash $B/agents/model/chain.sh <gpu> d256x6_noTC_AXdirBE_tok_mountall_ctx4_90k \
     "--d 256 --layers 6 --mount 10,4,4,10,4,4,4,10,4,4,10,4,2.5,2.5,2.5,1.5,1.5,1.5 --ctx 4"
   ```
   The sizes follow the label-based TotalCapture diagnostic of 4 December (forearms 10–20°, lower legs 3–11°, head 3–5°, pelvis 0.5–4°), as the earlier per-sensor recipe did; that caveat goes with any number from this run.

Ablation that shows whether the recording is what helps (same checkpoint, summary of each window alone):
```
source $B/env.sh; cd $REPO; for m in seq win; do CUDA_VISIBLE_DEVICES=<gpu> uv run python $B/agents/model/six_imu.py eval \
  --data $IMUPOSER_DATA_DIR/six60 --ckpt $IMUPOSER_DATA_DIR/ckpt_six/s6_d256x6_noTC_AXdirBE_tok_mounttw10_ctx4_90k/best.pt --mesh 0 --ctx_eval $m; done
```

**Expected** (estimates). Run 1: TotalCapture not adapted −0.1 to −0.3° SIP and −0.3 to −0.6° angular; DIP-IMU after adaptation SIP unchanged, angular −0.1 to −0.2°; on well-mounted Xsens recordings most of the twist's 1.1–2.5° angular cost back. Run 2: TotalCapture −0.3 to −0.5° SIP against the baseline; the bound is what label-fitted rotations gave (0.91°) less what the twist already takes (0.45°). Cost 1.0× per run.

**What kills it.**
- Run 1 at step 30,000 (about 3 h): DIP-IMU angular error before adaptation still above 10.9 and validation angular error above 5.5. (Baseline at that step 11.42–11.46 and 5.86–5.89; the model without twist 9.29 and 4.70.) Then the summary does not find the mounting; stop and do not start run 2.
- Run 1 at the end: `--ctx_eval win` within 0.05° of `seq` on TotalCapture (the recording is not what helps).
- Run 2: TotalCapture not adapted at 10.95 or above (less than 0.2° below the baseline's two seeds), or DIP-IMU test after joint training above 12.45.

**Limits.** Four windows in training against a whole recording at test time. AMASS and BONES-SEED clips are a few seconds long, so for them the four windows overlap; what there is to learn about recordings comes from Nymeria and Embody. The summary can also carry who or which data set it is; nothing stops that.

**Smoke test** (`smoke_fig3.log`; d 64 × 3, 6 steps, so the errors mean nothing):
```
2 --ctx: feedback off = stock encoder (max diff 0.0e+00); run of K = explicit summary (0.0e+00); summary changes the output (0.44);
  predict() pools over the recording (0.0e+00; differs from per-window pooling by 0.28); 4 runs x 4 windows, each run inside one sequence, 16 distinct starts
[ctx]    step 6/6 loss 0.65218 | val sip 98.82 ang 113.73 | dip sip 98.13 ang 113.00 pos 44.93 | tc sip 104.58 ang 107.67 pos 40.64   SIX TRAIN DONE
[ctx_ft] step 4/4 loss 0.44724 | ... SIX TRAIN DONE      [ctx_jt] step 4/4 loss 0.45300 | ... SIX TRAIN DONE
[eval ctx --ctx_eval seq] dip sip 98.1291 tc sip 104.5815      [eval ctx --ctx_eval win] dip sip 98.1286 tc sip 104.5802
chain.sh dry run: s6_dry_ctx, ft_dry_ctx, jt_dry_ctx each 1 x SIX TRAIN DONE
```

---

### Proposal 2 — `--stok 1`: say what kind of sensor signal it is, separately from whose labelling

**Mechanism.** A second learned input vector says whether the signals are synthetic or measured; the dataset vector keeps selecting the labelling. Measured Nymeria and its synthetic twin (`nymeria_xdsyn`: same 1,012 clips, same labels, already cached) are both trained on, so the new vector is learnt from pairs that differ in nothing else, and TotalCapture is asked for "AMASS labelling, measured sensors", a combination no training set has.

**Why here.** Finding 4: the same measured data is worth 0.8–2.0° where the test is asked with Nymeria's vector and 0.2° where it is asked with the AMASS vector. If the cause is the vector and not the benchmark, the difference is available on TotalCapture, and DIP-IMU's vector would inherit what 264 h of measured Nymeria taught instead of what 1.1 h can. If the cause is the benchmark (TotalCapture's sensors sit 5° off its labels, as the notes say), nothing happens. The run decides between the two readings, and it decides inside one checkpoint.

**Screening command.** The twin doubles Nymeria's hours, so its share of every batch is held at the baseline's 27.8 % (half measured, half twin; 22.2 % in the joint phase next to DIP-IMU's 20 %); everything else is the baseline.
```
bash $B/agents/model/chain.sh <gpu> d256x6_noTC_AXdirXdsynBE_tok_mounttw10_stok_90k \
  "--d 256 --layers 6 --mount 10,0,0,10,0,0,0,10,0,0,10,0,0,0,0,0,0,0 --stok 1" 'nymeria_xdsyn/*.pt' nymeria:0.278 dip:0.2,nymeria:0.222
```
In training and in `final.json` the two real test sets are asked as measured, validation as synthetic. The deciding comparison (same checkpoint, asked both ways):
```
source $B/env.sh; cd $REPO; for s in real syn; do CUDA_VISIBLE_DEVICES=<gpu> uv run python $B/agents/model/six_imu.py eval \
  --data $IMUPOSER_DATA_DIR/six60 --ckpt $IMUPOSER_DATA_DIR/ckpt_six/s6_d256x6_noTC_AXdirXdsynBE_tok_mounttw10_stok_90k/best.pt --mesh 0 --sensor $s; done
```

**Expected** (a guess; I would not put more than one chance in five on 0.3° or more). TotalCapture not adapted 0 to −0.5°; DIP-IMU test after joint training 0 to −0.2°; other laboratories' Xsens recordings unchanged. Cost 1.0×.

**What kills it.** On the pretrained checkpoint, TotalCapture asked as measured is not at least 0.2° better than asked as synthetic (same weights, so no seed spread in this comparison); or asked as measured it stays at 10.95 or above. One confound to keep in mind when reading a gain: half of Nymeria's windows are now synthetic twins, which the baseline never saw; the `syn` evaluation of the same checkpoint is the control for that.

**Smoke test.**
```
3 --stok: zero vectors = plain model (0e+00); only rows asked as 'measured' change (0e+00 / 1.30);
  sensor kinds {'amass': 0, 'nymeria_xdir': 1, 'nymeria_xdsyn': 0, 'dip_train.pt': 1}; ids in a batch [0, 1, 9]
[stok]    step 6/6 loss 0.65834 | val sip 87.28 ang 99.23 | dip sip 89.92 ang 103.82 pos 31.39 | tc sip 89.79 ang 101.04 pos 33.59   SIX TRAIN DONE
[stok_ft] step 4/4 ... SIX TRAIN DONE      [stok_jt] step 4/4 ... SIX TRAIN DONE
[eval stok --sensor real] dip sip 89.9151 tc sip 89.7943      [eval stok --sensor syn] dip sip 89.8945 tc sip 89.7665
chain.sh dry run (shares nymeria:0.278, then dip:0.2,nymeria:0.222): s6_dry_stok, ft_dry_stok, jt_dry_stok each 1 x SIX TRAIN DONE
```

---

### Proposal 3 — `--loss geo`: train the scored angle, which seeks the median

**Mechanism.** The squared 6D error is replaced by a Huber loss on each joint's rotation angle between prediction and label (quadratic below 0.1 rad, linear above), plus a tenth of the old loss so that the 6D numbers keep unit scale (windows are averaged in 6D). Its minimiser is the median of the poses compatible with the input: where two poses fit, the model commits to the likelier one, and a wrong label pulls with bounded force.

**Why here.** Finding 1 (the error sits in what the sensors leave open) and finding 5. This is also my answer to the generative-head question: with a mean-angle metric the best single answer is the median, which this loss trains directly; a sampler can at most match it. The records agree: flow in token space scored about 20° and hurt the ensemble (`flowtok-verdict.md`), diffusion was best with one sampling step, which is regression (`ADDITIONAL_EXPERIMENTS.md`, "Transformer and Diffusion"), and the mixture model reached the regressor's level and no more (`reward-tuning-study.md`). It differs from the rejected `SIP_LOSS_W` as said in finding 5.

**Screening command.**
```
bash $B/agents/model/chain.sh <gpu> d256x6_noTC_AXdirBE_tok_mounttw10_geo_90k \
  "--d 256 --layers 6 --mount 10,0,0,10,0,0,0,10,0,0,10,0,0,0,0,0,0,0 --loss geo"
```

**Expected** (estimate; the weakest of the three, and I do not expect 0.5° from it alone). Validation SIP −0.1 to −0.4°; TotalCapture and DIP-IMU test 0 to −0.2°. Cost 1.03×. The three constants (0.1 rad, weights 0.1 and 0.1) are my choice and untuned.

**What kills it.** Validation SIP at 90,000 steps not below 7.8 (baseline 7.98 and 7.97; the two seeds agree to 0.01°, so 0.2° is decisive): then median and mean coincide on this problem and nothing can follow on real sensors.

**Smoke test.**
```
4 --loss geo: mean angle in the loss 2.20143 rad = evaluator's 2.20143 rad; gradients finite, also at zero error
[geo]    step 6/6 loss 0.29518 | val sip 81.81 ang 103.32 | dip sip 78.96 ang 105.44 pos 36.47 | tc sip 78.99 ang 105.56 pos 36.09   SIX TRAIN DONE
[geo_ft] step 4/4 ... SIX TRAIN DONE      [geo_jt] step 4/4 ... SIX TRAIN DONE
[all]    (--ctx 4 --stok 1 --loss geo together) step 6/6 loss 0.28146 | ... SIX TRAIN DONE
```

---

### Checks without new code

- **Window length** (finding 6), with the installed trainer. Half the windows per step, so the same number of frames:
  ```
  D='amass/[!T]*.pt,amass/TCD_handMocap.pt,amass/Transitions_mocap.pt,nymeria_xdir/*.pt,bones/*.pt,embody/*.pt'; N=d256x6_noTC_AXdirBE_tok_mounttw10_T240_90k; P=$B/imuposer_data/ckpt_six/s6_$N/best.pt
  bash $B/tools/six_run.sh <gpu> \
   "s6_$N|--d 256 --layers 6 --mount 10,0,0,10,0,0,0,10,0,0,10,0,0,0,0,0,0,0 --tok 1 --train $D --steps 90000 --bs 128 --T 240 --eval_every 5000" \
   "ft_$N|--train dip_train.pt --steps 1500 --lr 1e-4 --warmup 100 --bs 128 --T 240 --eval_every 250 --pick last --tok 1 --token_as amass --init $P" \
   "jt_$N|--tok 1 --share dip:0.2 --dip_token dip --steps 7500 --lr 1e-4 --warmup 100 --bs 128 --T 240 --eval_every 1500 --pick last --train $D,dip_train.pt --init $P"
  ```
  Not a clean comparison: clips shorter than 4 s drop out of training (4.7 % of AMASS frames, 10.5 % of BONES-SEED) and short validation clips are padded. T = 480 would lose 23 % of AMASS and 48 % of BONES-SEED, so I do not suggest it. Read TotalCapture and the joint DIP-IMU number; under 0.2° on both, context beyond 2 s is closed for this model. If it pays, the summary of proposal 1 extended to neighbours in time is the cheap way to go further (not built). I did not run this command.
- The three pointers of finding 8, and the label-fitted rotations on the twist baseline (finding 3), all evaluation only.

### Considered and not proposed

| idea | why not |
|---|---|
| generative head (flow, diffusion, tokens, mixture) | see proposal 3; three recorded failures and no route to a better mean angle than the median |
| joint positions, velocities, contacts, cascades; kinematic chain in the output | tested for six sensors and flat ("01:32 ET, 2 Dec"); the transformer does not lack the kinematics |
| predicted pose must reproduce the sensor signals (self-supervised, or as a refinement loop) | orientation: on TotalCapture the sensors are 5–11° from the labels, so following them is what the twist had to undo, and on DIP-IMU they are the labels already; acceleration: hurt twice with three sensors (`offline-fit-floor.md`; `ADDITIONAL_EXPERIMENTS.md` "acceleration-consistency loss"), and the three-sensor consistency fine-tune reversed on the report participants |
| heading-free input | no result points to it; one evaluation settles it (finding 8) |
| more of the same model | finding 2 |

---

## 3. Prior work checked

Searched: `autoresearch/SIX_IMU_SCALING.md`, `ADDITIONAL_EXPERIMENTS.md`, `autoresearch/NEWDATA_RESULTS.md`, the memory index and its files, `git log --all --grep` for each word, and the options of the trainer.

| looked for | found |
|---|---|
| recording-level context, calibration latent, trained mounting estimator (ctx, latent, MountNet, selfcal, pool) | six sensors: label-based diagnostic, blind rotations, untrained self-calibration (0.23°), trained estimator "not started". Three sensors: MountNet (works, pooled per wearer). No model that pools over a recording. |
| window length, context (T, window, context) | six sensors: never varied (463 runs, all 120). Three sensors at 25 fps: 5 s the best training window, longer windows worse on tiny fine-tune data, shorter evaluation windows a selection artefact (`NEWDATA_RESULTS.md` §7). |
| sensor-kind conditioning (sensor token, domain) | nothing. Dataset vectors only; the four-way measured / synthetic study and its held-out Xsens evaluation are the evidence used here. |
| loss form (geodesic, angle, L1, Huber, uncertain, heteroscedastic) | nothing for six sensors (only auxiliary heads). Three sensors: `SIP_LOSS_W` (weighting, worse), IK orientation loss (small gain on a transformer), position / velocity auxiliaries (worse or flat). No angle or median loss, no uncertainty output. |
| generative heads (flow, diffusion, token, mixture) | all three-sensor: flow-token failed, discrete tokens failed, diffusion equals regression at one step, mixture model no better than the regressor; flow members only helped as ensemble members. |
| sensor consistency, refinement, physics (consisten, refine, kinematic, physics) | three sensors: consistency fine-tune reversed on report participants; offline fitting neutral; acceleration terms harmful; rigid-body refinement neutral. Six sensors: none; the three-sensor reason (pelvis not sensed) does not carry over, but see the table above. |
| model types | six sensors: LSTM, cascade, in-network intermediates, auxiliary positions / velocities, online model: all behind or level with the direct transformer. |
| input realism (noise, simulation, twist) | six sensors: white noise trades accuracy for smoothness; GlobalPose simulation no gain on the best recipe; twist is the part in use. |

## What I ran on fig3

CPU only (8 threads, niced), nothing written outside `$B/agents/model/` (checked afterwards: no file elsewhere under `$B` newer than my start except other runs' checkpoints and logs): `checks.py` (unit checks), `smoke.sh` (tiny model, 6 steps, a private data folder of links to two small AMASS files, one Nymeria clip with its twin and DIP-IMU train, plus cuts of the two test sets to two sequences of 900 frames), `cost.py` (timed steps per option at 4.8 M, no weights kept), a dry run of `chain.sh` into the team folder. Read-only: `final.json`, `log.jsonl`, `meta.json` and cache index files. 30 MB in the team folder; no process left running. No GPU was used, nothing was committed, no existing repository file was edited.
