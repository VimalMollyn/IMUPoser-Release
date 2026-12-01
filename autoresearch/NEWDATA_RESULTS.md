# New motion data for lw_rw_rp @ 25 Hz — BONES-SEED + form-hoi + MotionMillion

**Status: RUNNING (started 2026-10-02; campaign extended 2026-10-03 to a 48 h scaling + SOTA push).** The live
results page (scaling laws, leaderboard, ablations, levers) is rendered by `scripts/3. Evaluation/newdata_report.py`
into `autoresearch/newdata_report.html`; every finished run is also appended to `autoresearch/results.jsonl`.
Section 5 below is a snapshot of the findings as of 2026-10-04 10:00 ET.

## 1. Question and design

Does adding ~400 h of new motion data to pretraining improve the current best lw_rw_rp (left watch, right watch,
right pocket) 25 Hz deliverable (dip_test SIP 17.32, curated-12 AMASS + Nymeria -> DIP fine-tune)?

Single variable, same two-stage protocol as the Nymeria study (`NYMERIA_RESULTS.md`):

| stage | control | treatment |
|---|---|---|
| 1. pretrain (AvatarPoser, 60 ep, AUG_CALIB_RAD=0.122, TRAIN_COMBO=lw_rw_rp, select on dip_train) | curated-12 + Nymeria (242.6 h) | control + BONES-SEED + form-hoi + MotionMillion non-GV + Motion-X |
| 2. fine-tune (60 ep on real DIP ftrain, lr 1e-4, select on fval) | ftrain | ftrain |
| eval | dip_test (s09/s10, held out), last FT ckpt | dip_test |

User decisions: MotionGV (video-estimated, 114 GB) skipped for now; Nymeria kept in both arms; BONES-SEED
originals only (no mirrors); the TCS raw-IMU zip ignored; Nymeria 25 fps rebuilt by stride-2 from the 50 fps
copy (the original 25 fps files had been reclaimed) — both arms use these same files so it cancels.

Scripts: `scripts/2. Train/run_newdata.sh` (base -> FT -> eval), `chain_treatment.sh` (auto-launch after the
control run + conversions), converters in `scripts/1. Preprocessing/{bones_seed,formhoi,motionmillion}_convert.py`.

## 2. Infrastructure that had to change

**Streaming loader** (`imuposer/datasets/shards.py`, on by default via `IMUPOSER_STREAM=1`). The old loader
held every window in RAM (~100 MB per hour of motion); curated-12 + Nymeria already took ~32 GB of the 62 GB box.
Each dataset is now packed once into flat float32 memmaps (acc, ori, pose as axis-angle, joint, tran + per-sequence
lengths) and windows are sliced lazily in the DataLoader workers; the page cache does the rest. Verified
bit-equivalent to the in-RAM loader (max |d output| 5e-7 over 400 random samples, all aux targets). Training is
GPU-bound anyway (97 % util at ~5.4 it/s on the TITAN V), so throughput is unchanged.

**fig2 and the 700-hour-plus recipes (fixed 2026-10-11 16:10).** Shards cost 828 bytes per frame, so a
treatment+MGVRAW_ recipe (~1,400 h) is ~110 GB of memmaps, far more than fig2's 62 GB of RAM can cache; every
random window became a USB-exFAT read and fig2 ran those recipes several times slower than the local box
(control-sized recipes, ~20 GB, were fine). Fix: fig2's root drive is an NVMe (Force MP600) with 139 GB free, so
all shards except the filtered MGV_* sets (110 GB; MGV_* are symlinks back to the USB drive) were copied to
`/home/vimal/imuposer_fast/shards_processed_imuposer_25fps` (29 GB left on that drive). The loader already honours
`IMUPOSER_SHARD_DIR` (`shards.py: shard_root_for`), and the queue runner forwards every queue-line variable, so a
fig2 queue line just appends `IMUPOSER_SHARD_DIR=/home/vimal/imuposer_fast/shards_processed_imuposer_25fps`.
First user: `allraw_l20` (treatment + raw MotionGV, no selection, L 20 ep) moved from the local GPU0 queue to fig2
GPU1 (after the XXL continuation). Its first-epoch it/s is the verification; a stand-alone loader benchmark was
not run.

**Speed-ups tested.** `PRECISION=16-mixed` is 2x *slower* on the TITAN X Pascal (no fp16 tensor cores); on the
Volta it was not tested so as not to disturb the control run. Both arms run fp32 with the identical recipe.

## 3. Converting the new datasets

None of the three are IMU datasets; all are motion, so IMU is synthesized exactly like AMASS/Nymeria (SMPL FK,
global orientation of the 5 worn bones, 2nd-difference accel of the sensor vertices, 60 -> 25 fps + 5-tap accel
average). Two things made this tractable overnight:

- **Mesh-free IMU synthesis** (`soma_retarget.imu_from_pose`): only the 6 sensor vertices are skinned, with their
  own LBS weights over all 24 joints. Identical to the full 6890-vertex ParametricModel mesh to ~1e-4 relative
  (checked on CMU and BMLmovi), 70x faster (1.6 M frames/s).
- **Closed-form SOMA -> SMPL retarget** (`soma_retarget.SOMAtoSMPL`). SOMA-X's PoseInversion mesh fit ran at
  ~270 frames/s on the Pascal (16 h for BONES-SEED alone) and left 7–13° of bone-direction error. Instead each
  SMPL joint copies its SOMA counterpart's *global* rotation (relative to the rig's reference T-pose) with a fixed
  per-joint offset. Direction-only offsets left 20–30° of *twist* error on forearms/pelvis; the offsets are
  therefore calibrated from the two T-pose **meshes** (SOMA-X bridges the SOMA mesh into SMPL topology; Kabsch per
  SMPL body part). Posed per-part rotation error vs the bridged SOMA mesh on form-hoi:

  | part | closed-form (mesh offsets) | SOMA-X PoseInversion fit |
  |---|---|---|
  | thighs | 1–3° | 4–6° |
  | head | 1° | 6° |
  | pelvis | 0–1° | 1–3° |
  | shins | 1–3° | 10–11° |
  | forearms | 6–10° | 9–14° |

  Forearm residual is SOMA's twist joints (ForeArmTwist1-4) that SMPL cannot represent. BVH forward kinematics
  of the BONES-SEED files lands in SOMA-X's joint frames (idle clips: legs/spine within 2–11° of the rest frames),
  so the same offsets apply. Sensor-frame sanity: the forearm sensor x-axis is 3.2° from the forearm direction on
  BONES-SEED, 3.2° on Nymeria and 3.9° on real DIP.

Per dataset:

| dataset | source format | conversion | notes |
|---|---|---|---|
| BONES-SEED | SOMA-uniform BVH, 120 fps, 71k originals (144 h) | stream tar -> parse -> BVH FK -> retarget -> IMU | mirrors (`*_M.bvh`) skipped; 120 -> 60 fps by stride 2; reader thread + bounded parse pool (Pool.imap read the whole 45 GB tar ahead -> OOM) |
| form-hoi | SOMA/MHR params, 30 fps, 4135 episodes (29 h) | SOMA-X FK (fk_only) -> retarget -> 30 -> 60 fps lerp -> IMU | world frame tilted 3.4° (camera rig): realigned with the ground-plane normal; pose_valid_mask + human-pose QC categories cut (object-only Chamfer/silhouette checks kept); segments < 2 s dropped; MHR identity prepared with batch 1 (SOMA-X caches per-batch buffers) |
| MotionMillion | 272-dim MotionStreamer rep, 30 fps | closed-form recovery (6D local rots, cumulative heading, integrated xz velocity, root height) -> 30 -> 60 lerp -> IMU | MotionGV excluded; the 7 Motion-X subsets reused from the SMPL-X originals already in the pipeline; their world is already y-up |

### 3e. StayStill (added 2026-10-06 21:30, user request)

[StayStill](https://enekoassets.github.io/staystill.html) (SCA 2026, Zenodo 18741736, MIT): 1634 BVH clips on the
LaFAN1 rig at 30 fps, 50 subjects, 6.0 h of *idle* motion (2-min standing idle, idle with a phone, 18 idle actions:
looking around, checking watch/phone, scratching, stretching, yawning, shifting weight). Markerless capture
(FreeMoCap) retargeted by the authors to LaFAN1; we use the `lafan/` folder. `scripts/1. Preprocessing/staystill_convert.py`
retargets to SMPL in closed form (`G_smpl[k] = G_rig[m] @ A[k]`). The LaFAN rig has no T-pose reference (its zero pose is
a straight line along +X), so the 22 constant joint frames `A[k]` are calibrated from the data: bone-direction alignment
fixes each frame up to a twist about the bone; the pelvis and chest twist are pinned by the hip-to-hip and
collar-to-collar axes, the upper arms by the elbow hinge plane (mean elbow bend 46–51°, a reliable hinge), and every
other joint by a zero-mean-twist rule (exact for hinge joints, an assumption for ball joints). The knee hinge planes
were tried and rejected: in idle data the shin motion is sideways sway, not flexion (mean bend 6°), and they put the
thighs 55–95° off. Checks on 6229 calibration frames: pelvis, thigh and chest +z face the rig's feet to within 1°
(head −4°), hip rotations 10–13°, elbows 67–95°, joint positions 4–11 cm from the rig (bone-length and hip-geometry
differences, not rotation errors). Output 1633 clips, 6.04 h, 2 shards; wrist |acc| p95 5.2 m/s² (actions) /
2.3 m/s² (idle) — the calmest data in the pool. Runs: `abl_staystill_s20` (control + StayStill) and
`abl_staystill4_s20` (repeated 4×) on local GPU0.

## 4. Data (hours at 25 fps)

*filled by the report script — see the web page.*

## 5a. Primary benchmark from 2026-10-06: zero-shot on the collected IMUPoser dataset

The CHI'23 IMUPoser dataset (Samsung T5: `CHI23/IMUPoser/CameraReady/dataset-release/imuposer_dataset`; 10
participants, 167 recordings, 1.15 h of real phone/watch/head IMU with MoSh'd SMPL GT) is closer to deployment than
DIP. Converted with `scripts/3. Evaluation/imuposer_dataset_to_eval.py`; every pretrained checkpoint is evaluated on it
with NO fine-tune (`base_<tag>/eval_imuposer_zs.log`). Finding that changed the protocol: **the DIP fine-tune improves
dip_test but costs 1–5° SIP on this set** (L60 control: 16.19 base vs 20.92 after FT), and the data recipes that helped
dip_test (DIP-like selection) transfer worse than plain control (base SIP 17.7–18.8 vs 16.2–17.3). All models beat the
paper's own DIP-fine-tuned LSTM on this set (22.21° angular / 8.56 cm / 10.12 cm without end effectors). The web page is
organised around this metric.

**Update 2026-10-08 22:00 ET — leader 14.66° / 8.43 cm; the spread between averaged stages is the knob.** A third XL
stage (+60 epochs from the continuation; alone 16.67 best / 16.28 averaged, dip_test 16.32) gives: stages 1+3 (120 epochs
apart) **14.66 / 8.43**, all three stages (9 checkpoints) 14.87 / 8.50, stages 2+3 15.71, stages 1+2 15.08. The farther
apart the averaged checkpoints sit on the trajectory, the better the transfer; nearby checkpoints (snapshots, soups of
adjacent stages) add nothing. The recipe holds at every size: M60 + M60c 15.60 (M60 averaged 16.40), L60 + L60c 15.46
(15.85), XL 14.66 (15.64). A fourth XL stage and a third L stage are queued to test whether the trend continues.

**Update 2026-10-07 19:15 ET — leader 15.08° / 8.57 cm (superseded).** XL60 control was continued for 60 more epochs from its
`last.ckpt` (fresh AdamW with warmup; fig2, 22 h). On its own the continuation is no better (best checkpoint 16.24, top-3
average 15.95, dip_test 16.50 vs 16.60), but the **uniform average of the six best checkpoints across both stages**
(XL60 epochs 28/29/51 + continuation epochs 9/20/29, i.e. combined epochs 28–89) scores **SIP 15.08°, MPJRE 17.48°,
MPJPE 7.16 cm, mesh 8.57 cm** (`base_swa_xl60_xl60c_ctrl/avg.ckpt`), −0.56° SIP and −0.26 cm mesh over the previous
leader. It is one weight set, no ensemble, and no choice was made on the dataset (all saved top-3 checkpoints of both
stages, equal weights). The spread of the averaged checkpoints along the trajectory is what matters: adding nearby
snapshots never helped (XL60 +last 15.60, L60 wd+cos +40/50 15.82, M120 +60/80/100/110 15.95), averaging across
60-epoch-apart stages did. Earlier averaged bases for reference: XL60 15.64, L60 wd+cos 15.77, M120 15.84, L60 15.85.
**2026-10-08 08:00 — the recipe generalises to L:** L60 continued +60 epochs (local, 10 h; alone: best checkpoint 16.07,
top-3 average 15.88, dip_test 16.26) and averaged with L60's top-3 = **15.46 / 8.68 cm** (L60 averaged alone 15.85), the
second-best zero-shot model at 25.6 M parameters. Averaging across two different runs is broken (L60 + L60 wd+cos 23.5,
M60 + M120 24.3), and adding more nearby snapshots always dilutes, so this is weight averaging along one trajectory with
60-epoch spread, not a model soup. XL60 with wd + cosine (fig2): dip_test 16.63 (= XL60), zero-shot 16.19 best / 16.25
averaged — the cosine tail makes the top-3 checkpoints too similar to gain from averaging; the levers that help at L do
not help at XL. Running: a third XL stage (fig2 GPU0, 9-checkpoint 180-epoch span), M60 continuation (local GPU1),
continuation of the XL wd+cosine run (fig2 GPU1).

State on 2026-10-06 16:00 ET (superseded leader):

- **Leader: the XL60-control base with its three best checkpoints averaged** (`base_swa_xl60_ctrl/avg.ckpt`): SIP 15.64°,
  MPJRE 18.11°, MPJPE 7.35 cm, mesh 8.83 cm, MPJVE 24.8 cm/s. With overlapping evaluation windows (stride 31, a setting fixed
  on the DIP validation split): 15.48° / 8.77 cm. Plain XL60 best checkpoint: 16.13° / 9.14 cm.
- **Checkpoint averaging helps transfer on all nine runs tried** (−0.21 to −0.91° SIP, −0.03 to −0.38 cm mesh) although it was
  neutral on dip_test after the fine-tune. Averaging top-3 + last (4 members) ties top-3 (15.60 on all, 13.73 vs 13.72 on the
  selection split): not adopted.
- **What transfers**: longer schedules (S120 16.47 vs S60 17.33), bigger models (XL60 16.13 < L60 16.19 < M60 17.31 — the
  opposite order to dip_test), weight decay 1e-2 (M60 16.67) and cosine (M60 16.33) over the plain M60 (17.31). The new-data
  recipes transfer worse than plain control at every size tried (dlall_l20 ~17.9, dlallraw_l20 18.50 despite the lowest val
  loss of any run). Val loss does not predict this benchmark (Spearman −0.23 over the bases).
- **Choices made on the dataset use a split** (`imuposer_split.py`: participants 1–2 select, 3–10 report). Ensembles of the
  averaged bases: XL+L+L20 selects best (13.54 vs XL alone 13.72) and reports 16.04 vs 16.17; with stride 31 the XL+L
  ensemble reports 15.87. Gains of 0.1–0.3°, nothing larger.
- **Post-processing does not improve pose** (all on the averaged L60, 15.85 / 8.94): PIP/MobilePoser's physics optimizer
  (`run_pip_physics.py`, 50 Hz, soft foot contacts, 0 QP failures) 15.89 with PIP's gains and 15.96 / jitter 107 with softer
  gains; orientation fit 16.08 (smoothed 15.96, jitter 42); orientation injection 15.85–16.09; reduced rigid-body refiner
  16.00. MobilePoser's physics gain comes with its own velocity/contact heads and translation, which our pose-only model
  lacks. Thread closed.
- Running for this metric: XL60 continued +60 epochs from `last.ckpt` with snapshots for averaging (fig2 GPU1), M120 control
  with snapshots (local GPU1), the L/XL data-recipe runs the user asked for (local GPU0).

## 5b. Results on dip_test (snapshot 2026-10-05 14:00 ET; dip_test SIP, lower is better; seed noise ~0.17)

**Update 2026-10-07 04:00.** The user's "L and XL on the best data recipe" ask paid off on this benchmark: **XL (57 M)
for 20 epochs on control + DIP-like mocap + DIP-like filtered GV (`dlall_xl20`) = 15.86, the best single model**, 15.67
with overlapping evaluation windows (stride 31); its epoch-10 snapshot 16.21; L on the same data 16.10, L on the raw-GV
version 16.07, M 16.04. The bigger model profits from the DIP-like data where it did not from control data (XL60 on
control was the worst 60-epoch model, 16.60). Ensembles rebuilt with it (stride 31, selected on fval): the fval pick is now
the 8-member data-diverse set + dlall_xl20 + dlall_l20 + dlallraw_l20 = **15.48** (previous pick 15.65; 2026-09-01
deliverable 17.32); the 7-member set without dlall_l20 reads 15.47 and the 3-model set L60 + dlall_xl20 + dlallraw_l20
15.52. None of this transfers to the real-device set: dlall_xl20 zero-shot 18.04 (plain XL60 control 16.13).
**2026-10-08:** XL on the raw-GV recipe (`dlallraw_xl20`) = 15.97 (15.77 with stride 31): raw and filtered GV tie at XL as
they did at L; zero-shot 18.37 / averaged 18.17. The fval-selected ensemble with it is now 9 members = **15.44**
(fval 12.65); the two XL data-recipe models alone reach 15.55 and the data-diverse 5 + both XL 15.44.

**Update 2026-10-26 — XXL "bigger leader" bet CONFIRMED DEAD: 120 ep is WORSE than 60 ep (16.14 vs 15.90). It's data capacity, not undertraining.**
The XXL 120-ep continuation (seed 1: 60 ep + a second warm-started cosine cycle; snapshot-avg snap10/20/30 + top-3)
scores **SIP 16.14 report / 15.65 overall** zero-shot — *worse* than XXL-60 (15.90 / 15.44), even though its synthetic
(AMASS/Nymeria) val loss **improved** (0.03227 → 0.03187). That divergence — lower synthetic val, worse zero-shot on the
real IMUPoser IMUs — is textbook **overfitting**, which **refutes the undertraining hypothesis**: the problem is **data
capacity**, i.e. 267 h of mostly-synthetic data is too little to train a 156 M leader without overfitting the synthetic→real
gap. So the whole bigger-leader ladder is settled: **L 14.26 < XL ~14.68 < XXL-60 15.90 < XXL-120 16.14** — bigger is
strictly worse here, and **L (25 M) is the sweet spot**. XXL not folded into the ensemble (it hurt at 60 ep already and is
worse at 120); the second XXL seed's 120-ep continuation was **cancelled** (same recipe → same result, GPU freed). The
ensemble headline stands at **13.83 report / 13.50 overall**. Next lever under test: a **context-window (MAX_SAMPLE_LEN)
sweep** on the L model — 2.5 / 5 / 10 s, zero-shot — to see whether more or less temporal context helps (both GPUs).

**Update 2026-10-24 — XXL "bigger leader" at 60 ep underperforms (15.90 single, hurts the ensemble); undertrained, 120-ep continuation launched.**
The XXL snapshot-averaging leader (seed 1, d1024/L8/FF4096, ~156 M, control 267 h, 60 ep; avg of snap10/20/30 + top-3
ep31/48/50) scores **SIP 15.90 report / 15.44 overall** zero-shot (stride 31, jitter 164 — clean, well-behaved). That is
**worse than the L single floor (14.26 report)**, and there is a clear **anti-scaling trend at fixed 60 ep**: L 14.26 < XL ~14.68
< XXL 15.90. Folded into the H ensemble it also **hurts** (H+XXL 14.06 report / 13.71 overall vs H 13.83 / 13.50; H reproduced
exactly as a sanity check). Diagnosis: a 156 M model is **undertrained** at 60 ep on 267 h — the same reason the L leader's 120-ep
variant beat its 60-ep one. Per the standing directive (favor longer training, compute is free), launched a **120-ep continuation**
(`scale_xxl60c_ctrl_snap`, a second warmup+cosine cycle warm-started from seed-1's ep31, own snapshots ep10–50) on GPU 0 as the
longer-training fix; a second XXL seed keeps running on GPU 1. Standing headline unchanged at **13.83 report / 13.50 overall**
pending the 120-ep result.

**Update 2026-10-23 — flow-token-M (last latent-flow point) scores 18.86 / 17.99; family closed with data.** `gen_flowtok_m60_ctrl`
(M, d384/L6) finished at epoch 54 and scores **SIP 18.86 report / 17.99 overall** zero-shot via the standard offline_fit harness
(stride 31, 8 steps; base auto-eval 19.54, jitter 3261 vs GT 57 — the same jitter pathology as flow-token-S). This is a mild
improvement over flow-token-S (20.29 → 18.86 report, ≈ −1.4°), so latent-flow *does* scale a little with model size — unlike the
plain token family, which got worse — but it is still ~5° above the regression/flow leaders (~14°) and well past the 16.7° cancel
line. **Not folded into the ensemble.** With S and M both measured and L/XL abandoned, the flow-token (latent-flow) bet is now
fully closed with data; the ensemble standing is unchanged at **13.83 report / 13.50 overall**. The XXL snapshot-averaging
regression leader (GPU 0) remains the only live shot at the plateau.

**Update 2026-10-22 14:00 — flow-token (latent flow) also fails; both decorrelation bets closed, ensemble saturated.**
`gen_flowtok_s60_ctrl` (S, FlowTokenIMUPoser = flow matching in the TokenHMR *latent* space) finished at **SIP ~20 zero-shot
on p3-10** (base auto-eval 20.78 / jitter 3434; the standard offline_fit harness AGREES at 20.29 report / 19.26 overall — not
a jitter artifact, the model is genuinely weak, and it overfits the 2-participant selection split badly: 15.54 sel → 20.29
report). 8 sampling steps is best; more steps slightly worse. Folded into the H ensemble it **hurts both headline splits**
(H+flowtokS 14.18 report / 13.71 overall vs 13.83 / 13.50) — past the pre-set >16.7 cancel threshold. **Cancelled** flow-token-L
(was fresh at ep6 on GPU0); left flow-token-M to finish (ep52/96%, nearly free). With the discrete-token family already closed
and latent-flow now closed, the two "decorrelate via a different output space" bets are both exhausted: **the ensemble is
saturated at 13.83 report / 13.50 overall**, which stands as the honest zero-shot headline. GPU0 freed for a new direction.

**Update 2026-10-22 04:15 — token-L 16.22 closes the token bet: all three sizes fail the ensemble.** `gen_token_l60_ctrl`
(L, d512, local; val loss stopped improving at ep 29) finished at **SIP 16.22 / 7.76 cm** zero-shot — so the token family
ranks S (15.44) < L (16.22) < M (16.44) < XL (16.54, fig2), no scaling (XL is the worst, confirming the trend). Folded into the ensemble on the headline splits, **every token combo is
worse than the H baseline**: H+token-L 13.98 report / 13.59 overall, H+token-S+token-L 14.02 / 13.59, 3ldr+both-tokens 14.26 /
13.80 (baseline 13.83 / 13.50). All three sizes tested, alone and stacked, degrade the ensemble — the **TokenHMR discrete-token
decorrelation bet is closed**. The remaining decorrelation mechanism is **flow-token** (flow matching in the TokenHMR *latent*
space, a continuous target rather than discrete CE): flow-token S/M are finishing on GPU1 and flow-token-L (d512) was launched
fresh on GPU0 to keep it busy. If flow-token also fails to help, the ensemble is genuinely saturated at 13.83 / 13.50.

**Update 2026-10-21 12:50 — token-M 16.44: token models do not scale (S beats M).** `gen_token_m60_ctrl` (M, d384, fig2)
finished at **SIP 16.44 / 7.83 cm** zero-shot — a full degree *worse* than token-S (15.44), the opposite of the flow family
where bigger helped up to L. So the TokenHMR-token recipe does not benefit from width at this range; the S model is the best
token single so far. Not folded into the ensemble: it is weaker than token-S *and* the same output space (so correlated with
it), and token-S already failed to help on the report split — a weaker correlated member of a family that did not help is not
worth the cross-machine fetch (its checkpoint lives only on fig2). The token decorrelation bet now rests entirely on **token-L**
(d512, stronger, training locally, due ~Oct 22); if it does not help either, the token approach is closed. Plateau holds at
13.83 report / 13.50 overall.

**Update 2026-10-20 18:30 — first token model (TokenHMR) scores 15.44 single, but does not break the ensemble plateau.**
`gen_token_s60_ctrl` (S, d256, IMU → TokenHMR pose tokens, CE + soft-decode) finished 60 epochs at **SIP 15.44 / 7.49 cm**
zero-shot — mid-pack as a single model (better than regression-S 16.53 and flow-S ~15.9, behind the 120-ep flows 14.6–14.8),
but it is a **different output space** from every current member, so the test was whether it decorrelates. It does on the
**selection split** — H + token-S = **12.07** vs H's 12.29 (−0.22), the first member to beat that baseline — **but the gain is
selection-split overfit** (2 participants): on the **report split it is neutral-to-worse (13.88 vs 13.83)** and **overall a tie
(13.49 vs 13.50)**. Leaner token combos were worse (leader+L120+TS 14.09 report, 3ldr+TS 14.11). So the ~13.8 plateau holds and
token-S does not join the leader ensemble — the S-size token model is simply too weak. This is a reminder to trust the report
split, not selection, for ensemble decisions. The remaining hope for decorrelation is the **larger token models** (L local, M/XL
on fig2) and the flow-token ladder, all still training; a stronger token model may help where S does not.

**Update 2026-10-18 16:00 — XXL flow continued to 120 epochs: 15.26; flow does not scale past L.** The XXL flow (m = -2) continued
60 more epochs on fig2 goes from 15.85 to **15.26 / 7.47 cm MPJPE** at 8 steps — the same ~0.6° the continuation buys, but it is the
**worst** of the 120-epoch flow family, which now ranks L (14.64) < M (14.73) ≈ L m=-1 (14.74) < XL (14.83) < XXL (15.26). Bigger flow
is worse here: the L flow at 25.6 M params beats every larger one, so flow saturates in both training length (past ~120 ep) and model
size (past L). As an ensemble member XXL-120 does not help — it is both weaker and correlated with the other flows. The accuracy lever
that is still open is **decorrelation**: the token and flow-token models (TokenHMR-latent targets, a different output space) now training
on both GPUs. Best ensemble remains **13.83 report / 13.50 overall** (3 regression leaders + L120 + XL120 flow); the newer flow members
have not broken that ~13.8 plateau.

**Update 2026-10-15 18:00 — M flow continued to 120 epochs: 14.73, the second-best single model at 10 M params; the IMU → TokenHMR-token
model is ready to train.** The M flow (m = -1) continued 60 more epochs on fig2 (fresh AdamW) goes from 15.72 to **14.73 / 7.29 cm MPJPE**
at 8 steps, the same −1.0° the L flow gained from its continuation (15.74 → 14.64): training the flow models longer pays at both sizes,
and the M at 120 epochs is within 0.1° of the L at a third of the parameters. As a fourth member of the leader ensemble (tiled windows)
it changes nothing: 13.96 report / 12.50 selection against 13.97 / 12.60 for the three-way, so the ensemble is saturated near 13.8–14.0
on the report split whatever is added (a second L regression average, a different-size flow model). Other arrivals: the S regression
with 16 attention heads reads 16.53 against 16.72 with 8 heads (−0.19, about seed noise; the 16-head flow S and the two
mixture-of-experts S runs are still training), and the XL flow at 60 epochs (m = -2, batch 32 × 8, lr 1e-4) reads 16.15, worse than the
L flow at 60 (15.74); its continuation is at epoch 18/60. TokenHMR (user ask): the official tokenizer (160 tokens × 2048 codes over the
21 body joints, non-commercial research licence, vendored under `src/imuposer/thirdparty/tokenhmr`) reconstructs the IMUPoser ground
truth at 0.58° / 0.30 cm, so the representation loses nothing for this benchmark. The IMU → token model (`TokenIMUPoser`: the S
backbone over the full window, a 64-dim factorised head giving 160 × 2048 logits per frame on 32 sampled frames per window,
cross-entropy plus the geometric loss on the softmax-weighted decode of 8 of them, the tokenizer frozen) costs 245 ms per 16-window
step, four times a regression step, in the token head and the decoder; encoding the targets on the fly was three times slower again,
so the tokens are precomputed per shard (`scripts/1. Preprocessing/precompute_tokens.py`, int16, 50 of 104 shards done). The S60
run launches when the precompute ends, an M-backbone variant follows, both zero-shot only. The page headline now ranks the
ensembles by the report split: the gated ensembles' whole-set numbers (13.21) include the two participants their gate was fitted on
and were leading the headline for the wrong reason (13.94 on the report split, behind the plain stride-31 ensemble's 13.84).

**Update 2026-10-15 14:00 — spatial inpainting: worse both ways; four-way ensemble: no gain.** The flow model trained in
global-rotation space with the three sensed joints as known columns (re-imposed at every sampling step, noised in 20% of training
windows) scores 17.39 with the measured orientations written into the output and 17.12 with the model's own prediction kept for
those joints, against 15.89 for the plain S60 flow. Hard-conditioning on the measured orientations hurts on real data for the same
reason the post-hoc injection did: the measured orientation carries the calibration error that is the domain gap. Together with the
history-conditioned result, both halves of the spatio-temporal inpainting formulation are now tested and set aside. Adding the
120-epoch single-run L average as a fourth member of the leader ensemble changes nothing (13.95 report / 13.52 overall with
overlapping windows, identical to the three-way), since the two L regression averages are not diverse enough.

**Update 2026-10-15 12:00 — one 120-epoch run vs 60 + 60: about equal; knob sweeps closed.** The L control trained 120 epochs in
a single run (`scale_l120_ctrl_snap`, snapshots every 10-20 epochs; dip_test 16.43) scores 15.93 best, **14.94 with its three best
checkpoints averaged** (the 60-epoch run's top-3 average was 15.85), and 14.39 with the early snapshots 10/20/30 added, against
14.26 for the same recipe on the 60-epoch run; adding mid or late snapshots does not help (14.56-14.77). So a longer single run
mostly moves the gain from the early + late trick into the top-3 average itself and ends at the same place. It is a differently
trained regression member, and is being tried as a fourth member of the leader ensemble. Flow knob sweeps closed at S60:
time shift m = -1 15.89 (best), m = -2 16.07, uniform t 16.27, default 16.89, m = -3 16.87; pose / FK / IK loss weight 0 -> 17.11,
1 -> 15.89, 3 -> 16.57, so the single-model recipe is fixed and the remaining levers are size, 120-epoch continuations at L and
above, and ensembling.

**Update 2026-10-14 21:00 — mixture of experts, two readings.** (1) A learned gate over the three frozen leader members
(72 per-joint weights, or a per-frame temporal gate on the IMU, fitted on participants 1-2 with the metric's own root-relative
loss) improves the fitted split by 1-2 degrees (12.37 -> 10.5-11.4) and is slightly worse on the held-out participants (13.83 ->
13.94-13.99): fifteen minutes of real data is enough to memorise, not to learn a transferable routing rule, so the uniform
average stays. (A first version of this study fitted absolute global rotations and positions and got nonsense; the evaluator sets
the root and the hand / foot joints to identity before scoring, so any loss used for selection must do the same.) (2) The LLM-style
mixture, routed expert feed-forwards trained jointly from scratch (4 experts, top-2, load-balancing loss), is training at S60 for
both the regression control and the shifted-time flow, against their dense references (16.72 / 15.89). With overlapping windows the
120-epoch L flow alone scores 14.17 (14.64 with tiled windows), so it benefits from overlapping evaluation even more than the
regression models. Also queued on request: 16 attention heads instead of 8 at S60 for both objectives.

**Update 2026-10-14 18:30 — NEW ZERO-SHOT LEADER, 13.82 / 8.28 cm: the regression leader ensembled with the 120-epoch L
flow model.** The 120-epoch L flow (`gen_flow_l60c_tlow_ctrl`, noise-end t) scores **14.64** at 8 Euler steps on its own, the best
single checkpoint of any kind (the regression leader is an average of six checkpoints). Averaged in output space 50/50 with that
regression leader (14.26) it gives **13.82 / 8.28 cm** on the whole dataset, and under the ensemble protocol 12.79 on the selection
split (participants 1-2) and 14.10 on the report split (3-10), against 14.40 for the previous leader on the report split. With
overlapping evaluation windows (stride 31, a setting fixed on the DIP validation split): 13.62 whole set, 13.92 report split.
A three-way ensemble adding the XL stages 1+4+snap20 average is the best on the selection split (12.60) and reports 13.97
(13.68 whole set); weighting the regression leader 2:1 changes nothing (13.82). So flow matching, which could not use the
regression models' weight averaging, contributes what the averaged regression models lack: the two families are complementary,
and the 60 -> 120 epoch continuation that hurt the S and M flow models was the step that made the L flow worth ensembling.
The three-way ensemble with overlapping windows reads **13.52 / 8.00 cm** on the whole set and 13.84 on the report split, the
best numbers of the study so far. In flight: a third L flow stage (120 -> 180), continuations chained onto the XL and XXL flow
runs, and the m = -1 L flow.

**Update 2026-10-14 16:30 — leader trajectory, third stage: saturated; flow L at 120 epochs reaches 14.99.** The third
60-epoch stage of the leader L trajectory (`scale_l60_ctrl_snap_c2`: dip_test 16.52, zero-shot 16.27 best / 16.04 top-3) gives
14.69 averaged with stage 1 (the far-apart-stage recipe that rescued the XL), 14.76 with all three stages and 14.89 with both stages'
early snapshots: every variant stays behind the leader's own 14.26. On the generative side the L flow continued to 120 epochs
(`gen_flow_l60c_tlow_ctrl`, fig2) scores **14.99** at 32 steps, 0.75 better than its 60-epoch parent, while the S and M
continuations had got worse: the larger flow models were the under-trained ones. Continuations are therefore chained onto the XL
and XXL flow runs, and the flow ensemble will be re-scored with the 120-epoch L.

**Update 2026-10-14 15:30 — flow training knobs at S60: the geometric loss matters, guidance hurts, m = -1 is the best time
shift.** Time-shift sweep (S60, 8 steps): none 16.89, m = -1 **15.89**, m = -2 16.07, m = -3 16.87. Dropping the FK / IK loss on
the x1 estimate (velocity objective only) costs 1.2 degrees (17.11). Condition dropout 0.1 costs 0.9 without guidance (16.82) and
classifier-free guidance then makes it worse monotonically (18.52 / 20.17 / 22.87 at w = 1.5 / 2 / 3): sharpening the conditional
distribution moves samples away from its mean, which is what a mean-error metric scores. Ensembles keep paying: four shifted-time
flow models (S m = -1, S m = -2, M, L) 15.05. The flow recipe is therefore fixed: 60 epochs, logit-normal t shifted by -1 to -2,
FK / IK loss on, no dropout, 8 Euler steps, whole-window sampling, and output-space ensembles across sizes. Still training: L with
m = -1 (local), M with m = -1, XL and XXL with m = -2 (fig2).

**Update 2026-10-14 08:30 — history-conditioned (autoregressive) flow, the DiffusionPoser / EgoEgo way: worse than
whole-window sampling for the offline metric.** The flow model was given per-frame time levels, trained with a random clean (or
slightly noised) pose-history prefix as context (`GEN_HIST=1`, 70% of windows; the rest whole-window), and sampled chunk by chunk
with the generated history fixed (`GEN_AR=1`). Same S60 checkpoint, zero-shot: whole-window 16.58; autoregressive 17.49 (62-frame
chunks), 17.63 (100-frame chunks), 18.41 (25-frame chunks). Re-noising the context to t = 0.8-0.9 and refining it together with
the new frames (SDEdit-style) is worse again (22.7-22.9 at 25 frames, 18.3 at 62), because overlapping frames get re-noised by
every later chunk. Two conclusions: conditioning on generated poses locks their errors in, so for an offline score the
bidirectional whole-window sampler (which still sees the whole window's IMU) wins, and the history training itself costs about
half a degree at whole-window evaluation (16.58 vs 16.07). The autoregressive form stays the right shape for a real-time system,
but it is not a lever for the zero-shot number.

**Update 2026-10-14 03:00 — L on all the raw data with no selection: dip_test 16.75, zero-shot 18.12.** The L trained 20 epochs on
treatment + raw MotionGV without the DIP-like selection (1,400 h; the first fig2 run to stream a 700-hour-plus set, from the NVMe
shard copy at 2.1 it/s) is worse on dip_test than both the selected recipe and the control-only L60 (16.31), and does not
transfer zero-shot (18.12). Unselected video-estimated motion hurts; the DIP-likeness selection is what makes the raw data usable.

**Update 2026-10-14 01:00 — XXL on all the raw data (user ask): dip_test 15.86, zero-shot 18.45.** The XXL (102 M) trained
20 epochs on the DIP-like selection of treatment + raw MotionGV (710.6 h kept of 1,400 h) gives dip_test **15.86**, the second-best
single model after the cosine XL on the same recipe (15.75) and ahead of the XXL60 control (15.91). Zero-shot it is 18.45 best /
18.37 top-3, the same non-transfer every data-recipe model has shown (XL on this recipe: 18.04). The data recipe buys dip_test only;
the zero-shot leaders stay the control-only runs.

**Update 2026-10-13 10:40 — flow ensembles: 15.17 for S + M + L; no gain on top of the regression leader.** Output-space
ensembling (r6d outputs averaged across members, the way every regression ensemble is scored) does work for flow models even though
weight averaging does not: S + L shifted-time flow 15.38, **S + M + L 15.17** (members 16.07 / 16.32 / 15.74), the best generative
result. Mixed with the averaged L60 regression leader (14.26): leader + L flow 50/50 14.31, leader + S/M/L flow 14.56, i.e. the flow
models carry no information the leader lacks. Where this leaves the campaign: flow matching, properly implemented and trained, beats
regression single checkpoints at equal size (15.74 vs 16.19 at L), prefers the noise-end time shift and few sampling steps, gets worse
with continuation and with weight averaging, improves with output ensembles, and is still 0.9 degrees behind the averaged regression
leader. Still running: the time-shift magnitude sweep at S (m = -1 / -3), the shifted-time M continuation, the L flow continuation
and shifted-time diffusion on fig2, and the XL flow on fig2.

**Update 2026-10-13 09:10 — flow matching at L with the noise-end time shift: 15.74 zero-shot, the best flow model.** The L
flow (`gen_flow_l60_tlow_ctrl`, d512 / 8 layers, 60 epochs on control, `GEN_T_M=-2`) scores **15.74 / 9.49 cm** at 8 Euler steps
(16.04 at 32: the shifted-time models prefer few steps), below the production L60 regression's single checkpoint (16.19) and the
L20 (16.47). The shifted-time S (16.07) and M (16.87 at 32 steps, 8-step pending) sit above it, and the S continuation to 120 epochs
again got worse (16.60), so for flow the recipe is "60 epochs, time sampling shifted to the noise end, few steps", and model size
helps a little at L. What flow still lacks is the regression leaders' averaging (14.26): weight averaging hurts it, so the only
averaging route left is an output-space ensemble of flow models (S + M + L shifted-time, being scored). A time-shift magnitude
sweep (m = -1 / -2 / -3) at S60 and the XL flow on fig2 are in flight.

**Update 2026-10-13 01:10 — the leader trajectory continued: no gain, 14.26 stands.** The L60 snapshot run that holds the
zero-shot lead (early 10/20/30 + top-3 = 14.26 / 8.33) was continued for 60 epochs (`scale_l60_ctrl_snap_c`: dip_test 16.46,
zero-shot 15.99 best / 15.78 top-3). Extending the leader recipe with the continuation gives 14.41 (continuation top-3 added,
nine), 14.49 (both stages early + late, twelve) and 14.60 (all continuation snapshots, fourteen): every variant is slightly worse
than the two-stage-free leader. The continuation rescued the weak XL snapshot trajectory (15.30 -> 14.68) but has nothing to add
to a trajectory whose early + late average is already good.

**Update 2026-10-12 22:00 — generative round 2 (60 epochs): flow matching edges regression at S; longer is not better; the
noise-end time shift is the lever.** Zero-shot SIP, all S size (d256 / 4 layers) on control unless noted, no fine-tune:
regression control S60 16.72; flow S60 default t 16.89 (8 steps) / 16.39 (32 steps); **flow S60 with t shifted to the noise end
(`GEN_T_M=-2`) 16.07** (8 steps; 16.24 at 32, so more steps do not help that variant); diffusion v2 S60 19.61; flow M60 default t
17.40 (8 steps), i.e. the bigger model did not help flow at 60 epochs with the default time distribution. Continuing the default-t
S60 flow for 60 more epochs made zero-shot worse (17.96 at 8 steps, 17.82 at 32) while its validation pose error kept improving,
the same overfitting-to-synthetic pattern the regression models show, and checkpoint averaging along the flow trajectory, the lever
that produced the regression leaders, hurts flow models (top-3 + snapshots 17.74; with the continuation's checkpoints 21.28).
Verdict so far: flow matching beats the regression control at S size by 0.3-0.65 degrees (16.07-16.39 vs 16.72) and the
production S20 (17.03) by about a degree, but it is still far behind the averaged regression leaders (14.26) and cannot use their
averaging trick. Running: flow M60 and S60 continuation with the shifted t (local), flow L60 and XL60 with the shifted t (fig2),
diffusion S60 with the shifted t (fig2).

**Update 2026-10-12 10:45 — XL snapshot re-run + continuation: 14.68 / 8.27 cm, the best mesh error so far.** The XL snapshot
re-run (`scale_xl60_ctrl_snap`, whose own early + late average was only 15.30) continued for 60 epochs on fig2
(`scale_xl60_ctrl_snap_c`: dip_test 16.49, zero-shot 16.31 best / 16.10 top-3). Averaging the stage-1 snapshots 10/20/30 + its
top-3 with the continuation's top-3 (nine checkpoints) gives **14.68 / 8.27 cm**: third on SIP behind the L leader (14.26 / 8.33)
and the original XL trajectory (14.43 / 8.36), but the lowest mesh error of any model. The one-trajectory early + late rule keeps
holding, and the continuation is what rescued this trajectory (15.30 -> 14.68).

**Update 2026-10-12 10:00 — flow matching beats regression once it is trained long enough: S60 flow 16.89 zero-shot.** The
60-epoch flow model (`gen_flow_s60_ctrl`, same S backbone, 8 Euler steps, one sample) scores **16.89 / 10.51 cm**, ahead of the
regression control at S20 (17.28), the production S20 (17.03) and the production M60 single checkpoint (17.31), and close to the
L20 regression (16.47). The user's call ("just train for longer") was right: the S20 flow model was simply under-trained. A second
lever surfaced in the same round: sampling t from a logit-normal shifted to the noise end (`GEN_T_M=-2`) gives 18.10 at 20 epochs
against 23.65 with the default distribution, i.e. most of the slow start was the time distribution starving the few-step regime of
training signal. Once trained, the sampler matters, which it did not at 20 epochs: the same S60 checkpoint scores 18.85 with one
step, 16.89 with 8, 16.55 with 16 and **16.39 with 32 Euler steps** (flattening), i.e. the multi-step flow integration is worth 2.5
degrees over the model's own one-step (regression-like) estimate; at S size that already beats the L20 regression (16.47). Running: the S60 flow continues to 120 epochs (chained), a 60-epoch flow run with the
shifted t (local), flow M60 / diffusion S60 / regression S60 on fig2 (each with a chained continuation to 120).

**Update 2026-10-12 04:30 — generative pose models re-implemented (user ask); first round at S20: behind regression, undertrained.**
The user judged the June diffusion test suspect and asked for flow matching as its own method, zero-shot only, no budget limit.
`src/imuposer/models/Transformers/GenIMUPoser.py` now holds three objectives on one DiT-style backbone (pre-LN transformer, adaLN-zero
time modulation, same TF_* size knobs): a regression control, flow matching (rectified flow, velocity target, logit-normal t,
Euler / midpoint) and diffusion v2 (VP cosine schedule, v-prediction, DDIM). Targets are standardised per r6d dimension (median std
0.105: the June model added unit noise to data a tenth that size), the FK / IK loss is applied to the implied x1 estimate, checkpoints
are selected on the pose error of a deterministic estimate, and `run_newdata.sh SKIP_FT=1` scores the base checkpoint zero-shot and
skips the DIP fine-tune. First round, S (d256 / 4 layers, 5.15 M with the modulation), 20 epochs on control, zero-shot SIP:
regression control 17.28 (production S20: 17.03, so the backbone is on par); diffusion v2 19.07 best (16 steps; 1 step 19.37,
8 steps 19.65); flow matching 23.05 best (8 midpoint steps; 1 step 23.84, 8 Euler 23.65). Sampling knobs move either model by
under a degree, so sampling is not the bottleneck: the velocity networks' validation pose error at epoch 19 was 0.076 (flow) and
0.067 (diffusion) against 0.035 for regression and still falling steeply, while regression had plateaued by epoch 10. Single
samples also swing with the noise seed (diffusion, 8 steps: 19.65 with seed 0, 24.19 with seed 1), i.e. the one-step estimate has not
learned to cancel its noise input, which is the signature of an under-trained generative model. Averaging four samples was worse
on the full dataset (22.00) although it beats every single seed on a 6-sequence check (15.70 vs 16.1-17.9) with the built-in,
r6d and chordal means agreeing, so the averaging code is right and the full-dataset number is being re-derived. Running now
(all zero-shot only): flow S60, flow S20 with t shifted to the noise end (local), regression S60 + diffusion S60 (fig2 GPU0),
flow M60 (fig2 GPU1).

**Update 2026-10-11 18:10 — XXL continuation: early + late works at XXL too, but XXL stays behind L and XL.** The
XXL60 control continued for 60 more epochs on fig2 (`scale_xxl60c_ctrl`, best val checkpoints at epochs 21/52/59):
dip_test 16.19 (stage 1: 15.91), zero-shot 16.69 best / 16.35 top-3, i.e. the continuation alone is worse than stage 1 on
both metrics, as it was for XL and L. Averaging across the stages recovers it: stages 1 + 2 (six checkpoints) 15.45 /
8.76 cm, and adding the stage-1 epoch-30 snapshot (seven) **15.13 / 8.63 cm**, the best XXL so far (stage-1 top-3 +
snapshot: 15.58). So the one-trajectory early + late rule holds at 102 M as well, but the XXL still trails the XL
(14.43) and the L leader (14.26) at a far higher cost (fp32 on fig2, 33 h per 60 epochs). XXL is not worth it for the
zero-shot target; its only lead is dip_test with the control data (15.91). Infrastructure: the fig2 NVMe shard copy is
verified in production (`allraw_l20` streams 1,400 h at 2.11 it/s, GPU 97 %, zero I/O wait), and 19.1 GB of finished
checkpoints were archived off the T7 drive (27 GB free) ahead of the XXL-on-raw run's checkpoints.

**Update 2026-10-11 17:05 — the curriculum does not pay at XL.** The DIP-like XL (`dlall_xl20`, dip_test 15.86,
zero-shot 18.04) was narrowed on control for 20 epochs (`curr_dlallctrl_xl20`: dip_test 15.77, zero-shot 16.32 best /
16.36 top-3, its best epochs being 0-2) and then for 40 more (`curr_dlallctrl_xl20c`: dip_test 16.01, zero-shot 16.00
best / 15.73 top-3). The two control stages averaged together (six checkpoints) read 15.96 / 8.64 cm, i.e. worse than the
same recipe at L (15.32 / 8.60) and far behind the plain XL control averages (14.43-14.89). At XL the data recipe's
head start is not recovered by narrowing; the leaders stay the control-only runs with early + late averaging.
dip_test is held (15.77 / 16.01 vs 15.75 best single), so the curriculum remains a dip_test-neutral, zero-shot-negative
lever at this size. The XXL on the DIP-like selection of the raw data (`dlallraw_xxl20`, 710.6 h kept) started on the
local GPU at 16:45 (3.4 it/s, ~95 min per epoch, ~32 h + FT).

**Update 2026-10-11 15:40 — leader 14.26 / 8.33 cm, and it is an L (26 M) from a single 60-epoch run.** The L60 control
re-run with 10-epoch snapshots (dip_test 16.55; top-3 at epochs 39/40/49) gives, zero-shot: best checkpoint 16.05; top-3
15.55; top-3 + late snapshots 40/50 15.35; **top-3 + early snapshots 10/20/30 14.26 / 8.33 cm** (angular 16.74, positional
6.95, velocity 22.0 cm/s, jitter 117: the best on every metric); all eight 14.42; early snapshots alone 14.73. The early +
late effect is much larger at L (−1.3 vs the top-3) than at XL (−0.6), and it needs no continuation stages: one run with
three extra snapshots beats the four-stage XL series (14.43). Queued: the same at M, and a far-apart second stage of this
L run for early + farther-late.

**Update 2026-10-11 11:00 — leader 14.43 / 8.36 cm (superseded).** Applying the early + late rule to the original XL trajectory: stages
1 + 4 (six best checkpoints) plus stage 1's epoch-20 snapshot, seven checkpoints averaged uniformly, zero-shot **SIP 14.43,
angular 16.58, positional 7.03 cm, mesh 8.36 cm** (previous leader 14.59 / 8.42). Within the first run alone, the top-3
plus that one snapshot reads 15.45 against 15.64 without it.

**Update 2026-10-11 10:00 — early + late, not spread: the averaging recipe resolved within one run.** An XL60 control
re-run saving a snapshot every 10 epochs (fig2; dip_test 16.36, its best-by-validation checkpoints are late: epochs 39/45/56)
gives, zero-shot: best checkpoint 16.71; top-3 15.94; top-3 + the LATE snapshots 40/50 15.73; top-3 + the EARLY snapshots
10/20/30 **15.30**; all eight 15.39; early snapshots alone 16.60. So what the cross-stage averages were buying is the
combination of early checkpoints (epochs 10–30) with late ones; late-only spread adds little and early-only is bad. A
single 60-epoch run with early snapshots recovers most of the two-stage gain (15.30 vs 15.08) at no extra training cost.
Next: the original XL trajectory's epoch-20 snapshot added to the 14.59 leader; the same test at L (local).

**Update 2026-10-10 23:00 — the curriculum L with two control stages: 15.32 / 8.60, best L-size model.** The narrowed
DIP-like L (`curr_dlallctrl_l20`) continued for 40 more epochs on control (`curr_dlallctrl_l20c`: dip_test 16.21, zero-shot
15.79 best / 15.53 averaged) and the two control stages averaged together read **15.32 / 8.60 cm**, ahead of the plain L
four-stage average (15.37 / 8.62) with a dip_test of 16.06–16.21 behind it. The cross-stage recipe therefore works on the
curriculum trajectory too, and this is the model to pick at 26 M parameters for both benchmarks.

**Update 2026-10-10 22:30 — cosine on the XL data recipe: best single model 15.75 (15.58 with stride 31).** `dlall_xl20_cos`
beats the constant-LR XL (15.86 / 15.67), as cosine did at M. Ensembles: the fval pick stays the 11-member set (12.62 →
15.42; adding this model reads 12.63 → 15.40); a 6-model set of the three XL data models' best two + M cosine + L treatment
+ L raw + the fine-tuned XXL control reads **15.31**, the lowest dip_test number so far, and the XXL is the first
control-data member that helps a data-recipe ensemble. Zero-shot 17.71 / 18.01: a dip_test-only win like every data recipe.

**Update 2026-10-10 14:30 — XXL (102 M, d1024 / 8 layers / FF 4096), 60 epochs on control (user ask).** dip_test
**15.91**: the best control-data model on the DIP benchmark (XL60 16.60, L60 16.31, M60 16.32), level with the best
data-recipe singles (15.86 / 15.92). Zero-shot: epoch-30 snapshot 15.83 / 9.12, best-by-validation checkpoint (epoch 54)
16.01 / 9.02, top-3 average (epochs 42/54/56) 15.91 / 8.94, top-3 + the epoch-30 snapshot **15.58 / 8.80**. The XXL's
three best checkpoints are all late, so its plain average gains less than the XL's (whose top-3 spans epochs 28–51);
adding the one early snapshot recovers the gain, the same early-plus-late pattern as the XL stages. Its 60-epoch
continuation is running on fig2 for the cross-stage pair (expected ~2026-10-11 evening).

**Update 2026-10-10 12:30 — the S20 data-mix and ablation block (fig2, re-converted data).** dip_test: new mocap at 0.5×
its natural share 17.06, 2× 16.87 (natural 16.62); control + form-hoi 17.32, + MotionMillion mocap + Motion-X 16.56,
+ BONES-SEED + form-hoi 16.91; reweighted treatment (form-hoi ×3, Nymeria ×2) 16.50; control + the 13 leftover AMASS-style
sets (~45 h) 17.35; control S20 17.50 / 17.32. So at S every new-mocap arm helps dip_test by 0.2–1.0 and the mix ratio is
flat; the DIP-like selected set (16.13) remains the best S recipe. Zero-shot all 17.4–19.8 (control S20 17.03): none
transfers, the same as every other new-data arm. Ensembles of the best trajectory averages (XL 1+4, L all-four, M, curriculum
L) add only ~0.1 on the split (14.73–14.82 on P3–10 vs 14.85 for the leader alone; 14.49 on all).

**Update 2026-10-10 11:30 — fourth L stage closes the L series at ~15.4.** Stage 4 alone 16.43 best / 16.14 averaged
(dip_test 16.33). Cross-stage: all four stages (12 checkpoints) **15.37 / 8.62**, 2+4 15.44, 1+3 15.44, 1+2 15.46, 1+3+4
15.47, 1+4 15.62, 2+3 15.79. At L every reasonable combination lands between 15.4 and 15.6; the XL's extra gain from the
far-apart pair (14.59) does not appear at L. Final picture of the recipe: top-3 averaging always helps; averaging across
continuation stages helps a lot more at XL (−1.0 vs the single average) than at L (−0.4) or M (−0.8 from 16.40 to 15.60).

**Update 2026-10-09 23:30 — fourth XL stage: leader 14.59 / 8.42, and the trend saturates.** Stages 1+4 (180 epochs apart)
average to **14.59 / 8.42 cm**, 0.07 better than 1+3; 1+3+4 14.84, all four stages (12 checkpoints) 14.89, 2+4 15.47,
3+4 16.19, stage 4 alone 16.44 best / 16.30 averaged (dip_test 16.41). Pair spacing 60 / 120 / 180 epochs gives 15.08 /
14.66 / 14.59, so the gain flattens near 14.6. Every good pair contains stage 1: its epoch-28..51 checkpoints carry the
transfer, and the recipe is early checkpoints plus one far-away late stage rather than spread by itself. No further XL
stages are planned; the XXL (102 M) is the remaining size experiment.

**Update 2026-10-09 19:30 — third L stage.** L60 → +60 → +60 (dip_test 16.31 / 16.26 / 16.34; the third stage alone
16.20 best / 15.95 averaged zero-shot). Cross-stage averages: 1+3 **15.44 / 8.62**, 1+2+3 15.45, 1+2 15.46, 2+3 15.79. At
L the recipe saturates near 15.45 once two stages are averaged; the extra spread that took XL from 15.08 to 14.66 adds
nothing here. A fourth L stage is running anyway (local GPU1) to close the question; the fourth XL stage lands tonight.

**Update 2026-10-09 18:20 — the curriculum works at L: one model good on both benchmarks.** The DIP-like L20
(`dlall_l20`: dip_test 16.10, zero-shot 18.67) continued for 20 epochs on control only (`curr_dlallctrl_l20`) reads
**dip_test 16.06 and zero-shot 16.12 / 8.76 cm** as a single checkpoint, i.e. the dip_test of the data recipe with the
transfer of a control model (XL60 control: 16.60 / 16.13 / 9.14). Its mesh error is the lowest of any single checkpoint.
Its top-3 average reads **15.63 / 8.72 cm**, equal to the averaged XL60 control (15.64 / 8.83) at 25.6 M parameters, with
a dip_test of 16.06 behind it. Averaging the broad stage's checkpoints with the narrowed stage's does not work (16.61):
stages trained on different data do not share a basin. The XL version and a second narrowing stage are queued.

**Update 2026-10-09 18:00 — the M data recipe catches the XL; ensemble 15.42.** On the DIP-like recipe at M (20 epochs):
cosine schedule 15.92, grad-clip + accel-clamp 15.88 (constant-LR baseline 16.04, XL 15.86). L on the full treatment set
(676 h, no selection) 16.02 vs 16.99 for L on control. The fval-selected ensemble is now 11 members = **15.42** (fval
12.62); a 5-model set (both XL data models + M cosine + L treatment + L raw) reads 15.36, and three models (both XL + M
cosine) 15.43. None of these transfer: zero-shot 17.8–19.1. The combined cosine + stability M recipe and a cosine XL
recipe are queued.

**Update 2026-10-09 06:00 — the original question, re-converted data, S at 60 epochs:** control + ALL new mocap (676 h,
natural mix, `treatment2_s1`) = **16.43** vs 17.32 / 17.50 for control S60: the new data now helps the small model by
about a degree on dip_test (the first-conversion arms had been neutral; the matrix-space interpolation fix is what
changed). The DIP-like recipe at S (`dlall_s20`, 20 epochs) reads 16.13, close to M (16.04) and L (16.10). A control-only
second stage after the broad pretraining (`curr_trt2ctrl_s20`) gives 16.47, no gain on dip_test, but it restores the
zero-shot transfer that the new data costs (treatment2_s1 19.61 → 16.84, vs 17.33 for control S60): the narrowing stage is
the first thing that makes new data and real-device transfer compatible, and it is worth trying at L/XL.

**Headline (2026-10-05).** Selecting data by closeness to DIP beats adding hours. On the S model at 20 epochs,
control + ALL of MotionGV filtered (636 h) = 17.06, control + a RANDOM 256 h of it = 16.80, control + the 256 h
within 20° of DIP's mean pose (moderate accel, non-static) = **16.04**; threshold sweep 15° (61 h) 16.96, 20° 16.04,
25° (347 h) 16.20. Unfiltered MotionGV (724 h, no smoothing) = 16.57 beats the filtered set: the smoothing hurt.
The M model at 20 epochs on control + DIP-like mocap (186 h) + DIP-like GV (256 h) = **16.04 (15.94 with
overlapping inference windows)**, the best single model; M on the full 676 h treatment = 16.30 at 20 AND 60 epochs
(the model converges by epoch 15 on that much data). Best overall: fval-selected 7-member ensemble = **15.65**.

**Scaling (control data = curated-12 + Nymeria, 267 h).** Model size helps and then saturates: S (3.3 M) 60 ep
16.55, M (10.9 M) 60 ep **16.32**, L (25.6 M) 60 ep **16.31**; at a 20-ep budget S 17.50/17.32, M 16.73, L 16.99
(L needs the full schedule). Longer schedules do not help S (120 ep 16.73). Data helps: curated-12 only (35 h) is
~1.3 worse than control at every size.

**New data.** The first conversion of form-hoi / MotionMillion / MotionGV lerped axis-angle poses across the ±π wrap
(accel spikes in 2–11 % of frames); every treatment result from it is invalid and was rerun after re-conversion
in matrix space. With clean data: BONES-SEED alone helps the S model at 20 ep (control+BONES 16.73 vs 17.50/17.32)
but is neutral once trained to convergence (S60 16.72 vs 16.55; M60 16.46 vs 16.32). **The FULL new-data mix does
help the M model: M 20 ep on treatment (676 h) = 16.30 vs 16.73 on control (−0.43, 2.5× the noise), tying the best
60-ep models at a third of the epochs** (2026-10-04 13:50). M 60 ep on treatment is running (SOTA candidate; the
40-ep snapshot gives a second point). Still queued: S60 treatment, mixing ratio (new data ×0.25/×0.5/×2), a
DIP-like subset of the new data (186 of 409 h), the 13 leftover AMASS sets, a treatment→control curriculum,
MotionGV filtered / unfiltered / DIP-like (256 of 636 h).

**Recipe levers on the best base.** Checkpoint averaging before FT: neutral (M 16.40, L 16.36). Inference windows
longer than the 125-frame training window: much worse (no length extrapolation). Overlapping windows with averaged
predictions (stride 31): free −0.1…−0.2 (L60 16.31 → 16.13, M60 16.32 → 16.21), selected on fval. Cosine LR in
pretraining and an FT-recipe sweep (seed noise, lr, schedule, length) are running.

**Best overall so far: 15.78** = fval-selected ensemble of five existing fine-tuned checkpoints (M60, L60,
M60+BONES, S60, M20-treatment; r6d-averaged) with stride-31 inference. −0.53 vs the best single model, −1.54 vs
the previous deliverable (17.32), no new training. The 3-member M60 + L60 + M20-treatment ensemble gets 15.79.

| model / data | 20 ep | 60 ep |
|---|---|---|
| S control | 17.50 / 17.32 (2 seeds) | 16.55 (120 ep: 16.73) |
| M control | 16.73 | 16.32 |
| L control | 16.99 | 16.31 |
| S control + BONES-SEED | 16.73 | running |
| M control + BONES-SEED | – | 16.46 |
| S / M / L curated-12 | – | see page |

## 6. Caveats to keep honest

- Seed-to-seed std on this recipe is ~0.17° SIP; one seed per arm cannot resolve a difference under ~0.3°.
- The treatment epoch is ~2.5x more steps; the Nymeria compute-matched control (curated x174 ep = no gain)
  argues this is not a compute confound, but it was measured on a different data mix.
- Shape: all new data uses the neutral SMPL body (betas = 0), like Nymeria.
- 30 fps sources (form-hoi, MotionMillion, MotionGV) are upsampled to 60 fps by interpolating rotations in
  matrix space (`synth_imu.resample_pose_aa`); the original axis-angle lerp produced spikes across the ±π wrap and
  invalidated the first treatment results. QC rule: under 0.2 % of frames with any sensor |acc| > 50 m/s².
- Ensembles and stride-31 inference are reported separately from single-model numbers; all single-model
  comparisons use the original 125-frame tiling.

## 7. Context-length (window) sweep — 2026-10-27

Question (user): does more or less temporal context help? Two distinct knobs turned out to be tangled here and
had to be separated: the **training** window (`MAX_SAMPLE_LEN`) and the **eval** window (`TF_EVAL_WINDOW`). The
model is length-agnostic (sinusoidal PE recomputed per T), so the same weights run at any eval window.

### 7a. The naive (native-window) sweep — and why its headline was WRONG

First pass: train at window W, evaluate at the *same* W (L model d512/L8/FF2048, control, seed1, 60 ep, single
ckpt, stride = W/4):

| native window | report (test8) | overall (all) |
|--------|-------:|------:|
| 2.5 s (62 f) | 16.60 | 16.12 |
| 5.0 s (125 f) | 16.88 | 16.38 |
| 10 s (250 f) | 17.58 | 16.93 |

This *looked* monotone ("less context is better") and was first committed as such (commit `9d4b5a4`).
**That headline is RETRACTED** — it conflated the training and eval windows, because each model was scored at
its own native (= short, for the 2.5 s run) eval window.

### 7b. Decomposition (single ckpt, same-day data, matched eval window)

Cross-evaluating the *same-day* runs (no data-vintage confound) at matched windows:

| train ↓ / eval → | eval 62 f | eval 125 f |
|---|---:|---:|
| 2.5 s-trained | 16.60 / 16.12 | 18.71 / 18.06 |
| 5.0 s-trained | **16.39 / 15.97** | 16.88 / 16.38 |

- **Training window: shorter does NOT help.** At the *same* eval window (62 f) the 5 s-trained model (16.39)
  beats the 2.5 s-trained one (16.60). A model must also be scored near its training length (2.5 s-trained at
  125 f collapses to 18.71). So "train on less context" is a loss, consistent with L/5 s being the sweet spot.
- **Eval window: there is a real U-shaped effect** — for a fixed model, scoring at ~62–93 f beats 125 f on
  test8/overall (5 s SWA leader: 125→14.40, 93→14.18, **62→14.13**, 47→14.19, 31→14.23 report).

### 7c. The eval-window gain does NOT survive model selection (the important caveat)

Tempting result: re-score the fixed **ensemble H** (same 5 checkpoints, inference only) at a shorter window.

| ensemble H eval | sel (p1-2) | report/test8 (p3-10) | overall (p1-10) |
|---|---:|---:|---:|
| win 125 / s31 (default) | **12.29** | 13.83 | 13.50 |
| win 93 / s23 | 12.59 | **13.53** | 13.33 |
| win 93 / s8 | 12.57 | 13.51 | **13.31** |
| win 62 / s15 | 12.80 | 13.53 | 13.37 |
| win 47 / s12 | 13.22 | 13.70 | 13.60 |
| win 31 / s8 | — | 13.99 | 13.88 |

The win-125 row reproduces the standing 13.83/13.50 **exactly**. test8 and overall have a U-min at ~93 f
(13.83→13.53 report) — *but the selection split (p1-2) is monotone the OTHER way* (125 best = 12.29, every
shorter window worse). **The window preference reverses between participant groups.** Under the correct
protocol (pick the eval window on the selection split, report on test8) the choice is **win 125 → test8 = 13.83**.
The short-window "–0.30 free gain" is a **test-selection artifact**: it only appears if you choose the window by
peeking at the decider split. **Ensemble headline is UNCHANGED at 13.83 / 13.50.**

### 7d. Net

- Context length is not a free accuracy lever. Training on less context hurts; evaluating on less context helps
  the test participants but hurts the 2 selection participants, so it is not selectable a priori.
- The real, systematic eval-window effect on p3-10 (clean U-curve) is a genuine participant-heterogeneity
  observation and a candidate for a future **participant-level cross-validated** selection (vs the current
  2-person sel set), which could legitimise a small inference-time gain. Not claimed here.
- Dominated follow-ups were stopped: the sub-2.5 s *training* chain (1.25/0.6/0.3 s) was killed once 7b showed
  shorter training is a loss; the 2.5 s-leader seed-2 was stopped to free a GPU for this analysis.

## 8. OmniEgoDB (real Xsens IMU) — does not help, leans mildly negative (2-seed PAIRED, finalized 2026-10-30)

**FINALIZED 2026-10-30 (2-seed paired A/B).** The original single-seed verdict (commit da743a7, "DEAD, hurts
+0.26") had the **direction right but the precision wrong** — a single seed cannot pin a sub-degree delta on a setup
whose *unpaired* control spread is ~1° (see the seed-variance note at the bottom). The 2-seed **paired** A/B (same
seed → same init, so most of that variance cancels within a pair) now settles it: **OmniEgoDB is worse in all four
cells (2 seeds × 2 metrics).** The matched table below replaces the old single-seed one.

OmniEgoDB (NeurIPS'26 SNU egocentric dataset, HF `cscandkswon/OmniEgoDB`): all 50 seqs converted MVNX→SMPL
(real per-frame Xsens `sensorFreeAcceleration`/`sensorOrientation` → IMUPoser `lw_rw_rp`; accel-mag correlation
0.75–0.91 vs re-synthesised IMU, L/R not swapped), yielding `OmniEgoDB_000.pt` (50 seqs, 3.2 h @25fps).

**Matched A/B** (same control pool, same L-25M recipe, snap10/20/30+top-3 early-SWA, zero-shot). Treatment =
control + `OmniEgoDB_000` at ×5 repeat. Native 25 fps eval.

| arm | report s1 | report s2 | **report mean** | overall s1 | overall s2 | **overall mean** |
|---|---|---|---|---|---|---|
| baseline (control) | 15.96 | 14.91 | **15.44** | 15.61 | 14.58 | **15.10** |
| + OmniEgoDB ×5 | 16.22 | 15.44 | **15.83** | 15.67 | 15.24 | **15.46** |
| **Δ (treat − base)** | +0.26 | +0.53 | **+0.38 (worse)** | +0.06 | +0.66 | **+0.36 (worse)** |

**Verdict: OmniEgoDB does not help — leans mildly negative (~+0.37° on both metrics), consistent across seeds.**
Treat is worse in every cell; the paired deltas vary in size (overall +0.06 / +0.66; report +0.26 / +0.53) so the
*magnitude* is soft, but the *sign* is stable. Matches the prior: redundant with DIP's real Xsens IMU (already
used, ~18.4 floor), wrong modality vs consumer iPhone/Watch, and tiny (3.2 h). Dropped from the pool.

**Reproducibility caveat (flagged, unresolved):** these fresh control runs read ~15.6 overall, **~1.3° above the
archived Oct-11 control leader's 14.26** at *identical* eval (the leader avg reproduces 14.26/14.55 exactly through
the same command). Ruled out: eval-window (same for all), averaging recipe (6-member early-SWA 15.61 beats
top-3-only 16.00), CMU data (stable, Oct-2 shards). The leader's raw checkpoints + config are archived/gone, so the
offset could not be sourced (candidates: Nymeria-shard vintage, a trainer-default drift, or larger-than-expected
run-to-run variance). The offset affects both A/B arms equally, so the matched delta — and the DEAD verdict — stand;
but it means these runs are **not** new leaders, and current-pipeline control reproducibility deserves a separate look.

> **[RESOLVED 2026-10-30]** The separate look happened (see the update note at the top of this section): the offset
> is **seed variance** (25 Hz control seed-2 = 14.58 ≈ archived 14.26). The pipeline is healthy; seed-1 here just
> drew an unlucky early-SWA average. That ~1° is the *unpaired* control spread; the A/B is *paired* (same seed),
> which cancels most of it — which is why the 2-seed paired finalize (top of section) still resolves a stable
> "leans worse" sign even though a single unpaired seed could not. Net: "no benefit" holds firmly; "mildly worse"
> holds in direction (2/2 seeds); the original single-seed "+0.26 exact" precision does not.

## 9. Sampling rate — 50 fps vs 25 fps training+inference (2026-10-29/30) — NO clear benefit

Question (user): does recording/modelling at 50 fps instead of 25 fps change zero-shot SIP? Caveat accepted up
front: IMUPoser is 25 fps-native, so the 50 fps *eval* is upsampled (training data is real 50 fps). The 25 fps and
50 fps training sets are the **same motions** (25 fps is exact stride-2 of 50 fps; CMU & Nymeria max|Δ|=0.0). Same
effective batch (256), same 5 s window (125 f @25 / 250 f @50), same L-25M recipe, same early-SWA. 50 fps eval scored
**real-frames-only** (`GT_SUBSAMPLE=2`) so the frame count matches 25 fps exactly.

| recipe | report (test8) SIP | overall SIP |
|---|---|---|
| 25 Hz seed-1 | 15.96 | 15.61 |
| 25 Hz seed-2 | 14.91 | 14.58 |
| **25 Hz mean** | **15.44** | **15.10** (spread 1.03) |
| 50 Hz seed-1 | 14.93 | 14.61 |
| 50 Hz seed-2 | 14.90 | 14.50 |
| **50 Hz mean** | **14.92** | **14.56** (spread 0.11) |

**Verdict: no clear fps benefit.** A *pre-registered* criterion (logged in `results.jsonl` with the seed-1 rows)
said: if 25 Hz seed-2 landed ~14.3 the baseline is high-variance and 50 Hz ≈ 25 Hz; if ~15.6 the ~1° gain is real.
25 Hz seed-2 came in at **14.58** — right next to the 50 Hz runs — so the baseline is high-variance and the earlier
single-seed "50 Hz helps ~1°" was almost entirely the *unlucky* 25 Hz seed-1. The nominal mean edge (~0.5° overall)
sits inside the 25 Hz seed spread (1.03°). Keep 25 Hz as default — not worth 2× data/compute.

**One honest wrinkle:** the 50 Hz seeds are much tighter (spread 0.11° vs 1.03°), hinting 50 fps *might* lower seed
variance. n=2 cannot establish a variance claim, so this is logged as a hypothesis, not a result.

Eval-artifact controls (seed-1, still valid): (a) a 25 Hz model run ON upsampled 50 fps got *worse* (19.30/18.50) —
refutes "upsampling eases eval for everyone"; (b) real-frames-only == full-upsampled scoring — refutes "interpolated
GT is easier." (MPJVE/jitter are miscaled at 50 fps because `offline_fit` hardcodes `FPS=25`; SIP is fps-robust, so
the comparison is sound.)

**Meta-lesson (shared with §8):** on this single-model early-SWA setup, run-to-run seed variance is ~1°, so any
single-seed A/B delta under ~1° is noise. Conclusions here now require ≥2 seeds (or the 5-model ensemble, which
averages the variance away).

## 10. New-architecture ensemble member — S4D diagonal SSM (MambaIMUPoser) — DEAD (2026-10-31)

**Hypothesis.** Every lever that ever moved the 13.83/13.50 plateau was adding a *decorrelated* ensemble member;
every same-class addition (XXL, extra seeds, tokens, flow-token) hurt. So train a genuinely different model
*class* — a bidirectional S4D diagonal state-space model (Vandermonde kernel + FFT long-conv, pure PyTorch,
Volta-safe) — hoping its errors decorrelate from the transformer/flow members. 26M params (L sweet spot),
subclasses `AvatarPoserModel` for an identical loss/optimizer/checkpointing A/B. 2 control seeds, 60ep, zero-shot.

**Bug found & fixed first (important).** Seed-1 converged to val_loss 0.0317 — same band as the transformer/flow
members — yet scored **33° SIP** solo. That gap (good val, 2x-bad SIP) was an eval-harness mismatch, not a bad
model: `offline_fit` feeds each member the *full* multi-thousand-frame test clip (offline_fit.py ~271), and the
S4D member had a length-agnostic `forward` that ran the net on the whole sequence — far outside its 125-frame
training window (`window = max_sample_len*fps//60 = 300*25//60 = 125`), where the S4D kernel fails to generalise.
Fix: removed the override so `MambaIMUPoser` inherits the parent's windowed forward (`windowed_inference`, W=125 =
the training window). Solo SIP then dropped 33 -> 16, confirming the model was fine and the harness was wrong.

**Corrected results (select-on-sel, then read test8/all; win125 is sel-best for both ensembles).**

| config | sel | test8 (report) | all (overall) |
|---|---|---|---|
| H5 baseline @win125 | 12.29 | **13.83** | **13.50** |
| SSM solo (windowed, W=125) | 13.93 | 16.29 | 15.78 |
| H6 = H5 + SSM, uniform 1/6 @win125 | 12.37 | 14.06 | 13.69 |
| H6 @win93 | 12.63 | 13.70 | 13.47 |

**Weight sweep on sel (win125), SSM weight W; 5 H members at weight 1.** Sanity anchors both exact: W=0 -> 12.29
(=H5), W=1 -> 12.37 (=H6 uniform). Curve is **monotonically increasing** from W=0: 0.15->12.30, 0.25->12.30,
0.33->12.31, 0.5->12.32, 1->12.37. **The SSM's sel-optimal weight is ZERO** — every nonzero weight only hurts.

**Verdict: DEAD.** The SSM is a legitimate ~16° solo model (not broken), but its errors are not usefully
decorrelated from the existing members: adding it at *any* weight worsens the selection split, and it hurts
report/overall under uniform averaging (13.50 -> 13.69). Same data + same loss drive even a different architecture
class to a similar error structure, so the diversity hoped for did not materialise. Confirms (again) that H is a
tight optimum; the "new architecture member" lever is exhausted. **2-seed confirmation (2026-10-31):** seed-2 is a
robust twin of seed-1 (solo 13.98 sel / 16.23 all vs seed-1 13.93 / 15.78), and H7 = H5 + BOTH SSM seeds, weight
W on each, is again monotonic on sel (w=0->12.29, 0.25->12.32, 0.5->12.36, 1->12.45) -> 2-seed-SSM sub-ensemble
also has sel-optimal weight ZERO. Dead across seeds.

**Keepers (committed regardless of the negative result):** (a) `MambaIMUPoser` S4D model, fully integrated
(model dispatch, dataset allowlists, offline_fit detect+rebuild-from-weights) — a reusable different-class
backbone; (b) the windowed-inference fix; (c) **weighted-ensemble support in `offline_fit.py`** (`--weights`,
default uniform) — the foundation for the next lever (optimising the ensemble combination operator itself).

## 11. Ensemble combine operator — chordal rotation mean vs 6D mean — negligible (2026-10-31)

**Idea (lever after the SSM).** The ensemble has always averaged the members' raw 6D rotation vectors
(`offline_fit.py`) and then Gram-Schmidt-orthonormalised — which is NOT the mean rotation. Replace it with a
proper **chordal/projected rotation mean**: per-member 6D->R, weighted sum of rotation matrices, SVD-project
back to SO(3). Member-set-agnostic, eval-only, sel-selectable, never examined before. Added as `--avg chordal`
(default `sixd` = original; both backward-compatible, and `--weights` from §10 applies to either).

**Result (H5, select-on-sel => win125 for both operators).**

| operator | sel | test8 (report) | all (overall) |
|---|---|---|---|
| sixd (6D mean, original) @win125 | 12.29 | 13.83 | 13.50 |
| chordal (SVD rotation mean) @win125 | 12.27 | **13.82** | **13.49** |
| sixd @win93 | 12.61 | 13.52 | 13.33 |
| chordal @win93 | 12.58 | 13.51 | 13.31 |

**Verdict: negligible (-0.01 report / -0.01 overall).** Chordal is the *correct* operator and is never worse, so
the option is kept — but the gain is within metric noise. The reason is itself informative: the 6D-mean and the
true rotation-mean diverge only where members *disagree*, and these members agree almost everywhere, so the
operator barely matters. Another confirmation that H's members are highly correlated. Lever exhausted.

**Pattern across the whole campaign.** Scale, longer training, context window, real-IMU data (OmniEgoDB), fps,
tokens, flow, flow-token, multi-seed, LOO pruning, a different architecture class (S4D SSM, §10), and now the
averaging operator — all dead or negligible. The errors are driven by the inherent ambiguity of 3-IMU -> full-body
pose, not by model/init/operator variance, so same-data+same-loss members make the same mistakes and no model-side
diversity decorrelates them. 13.83/13.50 is looking signal-limited. Last untried decorrelation mechanism = DATA-level
member diversity (members trained on different data-source mixtures/subsets).

## 12. Data-level member diversity — member trained on a DIFFERENT motion mixture — sel mirage, does NOT transfer (2026-10-31)

**Idea / why.** Architecture swaps (S4D SSM, §10) and the combine operator (§11) both failed to decorrelate H's errors. The last untried decorrelation mechanism is DATA-level: train an extra member with H's exact L60 regression recipe (d_model512/8L/ff2048, 25.6M, 60→30ep, zero-shot, early-SWA of snap_ep10/20/30 + top-3 val) but on a DIFFERENT data mixture than control (CURATED-12 + Nymeria). Different training distribution → (hoped) decorrelated errors on the IMUPoser test motions.

**Member #1 (MM-mix):** CURATED-12 + MotionMillion + MotionX, NO Nymeria (seed 2). Trained on NVME, GPU0.
- Solo zero-shot (win125/stride31, lw_rw_rp, iters0, select-on-sel config): **14.63 sel / 17.29 test8 / 16.72 all** — a legit model, in the §5a non-control-data band (~17-18 all), clearly worse than any H member solo.
- H6 = H5 + MM, weight W on MM, **sel** sweep: w=0 → 12.29 (=H5 sanity), 0.25 → 12.24, 0.5 → 12.21, **1 → 12.20 (sel min)**, 1.5 → 12.22, 2 → 12.27, 2.5 → 12.33, 3 → 12.39. **Sel-optimal weight ≈ 1.0, a −0.09° sel "gain"** — unlike the SSM (§10), which only ever got worse on sel.
- BUT at the sel-optimal w=1, the **report split (test8, THE decider)** gets WORSE: H5 13.83 → H6 **14.07 (+0.24°)**. And `all`: 13.50 → **13.67 (+0.17°)**. The test8 curve rises monotonically from w=0 (0.5→13.94, 1→14.07, 1.5→14.21, 2→14.35), so ANY positive MM weight hurts the report; the only report-optimal weight is 0.
- **Verdict: sel gain is overfit to participants 1-2 and REVERSES on held-out P3-10 → REJECT.** Textbook "sel gains are usually overfit; decide membership on report." Headline stays 13.83 / 13.50.

**Takeaway.** Even a genuinely different training distribution does not produce usefully decorrelated errors on the held-out report participants — the shared 3-IMU→full-pose ambiguity dominates, so the member's independent signal shows up only as P1-2-specific noise that the sel split rewards and the report split penalizes. (BONES-mix member result appended below when it lands.)

**Member #2 (BONES-mix) — CONFIRMS, even more clearly (2026-11-01):** CURATED-12 + BONES + BONESM + FORMHOI, no Nymeria/MM (seed 3, full 60ep). Solo: **14.57 sel / 17.53 test8 / 16.89 all** (weakest mixture; BONES/FORMHOI noisier). H6=H5+BONES **sel** sweep: 0 → 12.29, 0.25 → 12.29, 0.5 → 12.30, 1 → 12.35, 1.5 → 12.42, 2 → 12.49 — **NO sel improvement at any weight** (sel-optimal ≈ 0); BONES does not even reproduce MM's sel mirage. Report: test8 0.5 → 13.91, 1 → 14.02 (H5 13.83); all 0.5 → 13.56, 1 → 13.66 (H5 13.50) — every positive weight worse, monotonic. **REJECT.** Two independent disjoint mixtures (MM, BONES) now agree: a member on a different motion distribution yields no report-transferable decorrelation. (GV-mix member pending as a 3rd confirmation.)

**Member #3 (GV-mix) — 3rd confirmation, mirrors MM (2026-11-02):** CURATED-12 + MGV (video-estimated MotionMillion), no Nymeria/MM/BONES (seed 4, full 60ep). Solo: **13.90 sel / 16.99 test8 / 16.33 all**. H6=H5+GV **sel** sweep: 0 → 12.29, 0.25 → 12.25, 0.5 → 12.22, 1 → 12.19, 1.5 → 12.19, 2 → 12.21 — **sel min ≈ 12.19 at w≈1-1.5 (−0.10 sel "gain")**, same sel mirage as MM. Report: test8 0.5 → 13.89, 1 → 13.98, 1.5 → 14.08 (H5 13.83); all 0.5 → 13.53, 1 → 13.59 (H5 13.50) — every positive weight worse, monotonic → **REJECT**.

**CATEGORY CLOSED — data-level member diversity is DEAD across 3 independent disjoint mixtures** (MM MotionMillion+MotionX; BONES BONES+FORMHOI; GV video-estimated MotionMillion). Two give a small sel mirage (−0.09/−0.10, overfit to the 2-participant sel split) and one gives no sel gain at all; **all three reverse on the report split** (test8 +0.15 to +0.24 at their sel-optimal weight), so the report-optimal weight is always 0. Headline stays **13.83 / 13.50**. Combined with §10 (new architecture) and §11 (combine operator), EVERY ensemble-decorrelation mechanism is now exhausted: architecture diversity, loss diversity via flow (already in H), seed diversity, data diversity, and the averaging operator. The shared 3-IMU→full-pose ambiguity dominates each member's error, so additional members — however different their training — add only participant-specific noise, not report-transferable signal. Further zero-shot SIP gains require a different problem framing (better/more real IMU data, or more sensor input), which is a direction call for the user. (Last in-category thing still running: a loss-SHAPING member that trains directly for the SIP metric via SIP_LOSS_W — §13.)

## 13. Loss-shaping — train directly for the SIP metric via SIP_LOSS_W — does NOT help (2026-11-02)

**Idea / why.** Every DECORRELATION mechanism is exhausted (§10 arch, §11 operator, §12 data, + seed/flow). Different axis: the regression loss is plain full-pose r6d-MSE + FK-position + IK-consistency, with NO term targeting the SIP joints we are judged on. `AvatarPoserModel` has a built-in `SIP_LOSS_W` knob (default 0) adding MSE on the 4 SIP joints [1,2,16,17]. `SIP_LOSS_W=4` was the proven FINAL single-model recipe back on 2026-06-05 (results.jsonl exp 87) but is NOT in the current AvatarPoser newdata recipe (run_newdata.sh control stage sets no SIP_LOSS_W → default 0, so all H members = 0). So this trains a member directly for the metric: two ways to win — a better solo leader, or a loss-shaped ensemble member. L60 control recipe (CURATED+Nymeria, early-SWA), seed 1, GPU1.

**Solo A/B at H's win125 config (vs the control L60 member, SIP_LOSS_W=0, same early-SWA recipe):**
- Control L60 (W=0): **13.04 sel / 14.40 test8 / 14.11 all**
- SIP_LOSS_W=4: **14.21 sel / 15.15 test8 / 14.95 all** → **WORSE by +1.17 sel / +0.75 test8 / +0.84 all.**
- Aggressively upweighting the 4 SIP joints degrades overall pose enough that even SIP itself worsens. (Solo A/B carries ~1° seed uncertainty — control member's seed may differ — but the degradation is consistent across all 3 splits and the fold-in verdict below is seed-robust.)

**Fold into H (H6 = H5 + SIP4, weight W):** sel sweep 0 → 12.29, 0.25 → 12.30, 0.5 → 12.31, 1 → 12.36, 1.5 → 12.42, 2 → 12.48 — **monotonically worse on sel → sel-optimal weight = 0.** Report: test8 0.5 → 13.80, 1 → 13.80 (H5 13.83, −0.03); all 0.5 → 13.48, 1 → 13.49 (H5 13.50, −0.02) — a hair better in the favorable direction, BUT within noise AND sel disagrees (sel-optimal is 0), so by the select-on-sel rule it is NOT claimable (a test-selection artifact).

**Verdict: SIP_LOSS_W=4 does NOT help** — hurts solo, and its sel-optimal ensemble weight is 0. The June result does not replicate in the current newdata AvatarPoser regime; here the default W=0 is already optimal, which validates the current recipe dropping it. Headline stays 13.83 / 13.50. (SIP_LOSS_W=8 running on GPU0 as the aggressive end of a 0/4/8 curve; expected monotonically worse — appended below.)

**SIP_LOSS_W=8 (aggressive end) — confirms monotonic degradation (2026-11-02):** solo at win125 = **15.73 sel / 15.98 test8 / 15.93 all**. The 0/4/8 test8 curve is cleanly monotone — W=0 (control) 14.40 → W=4 15.15 → W=8 15.98 — so more SIP-joint weighting strictly hurts, and W=0 (the current newdata default) is optimal. Loss-shaping via SIP_LOSS_W is dead; no fold needed (W=4 already folded to weight 0, W=8 is strictly worse). Headline stays 13.83 / 13.50.

## 14. Sim-to-real input augmentation — does matching synthetic IMU to real sensor imperfections help the SOLO model? (2026-11-02)

**Idea / why.** All DECORRELATION levers are dead (§10-12) and loss-shaping is dead (§13). Different axis entirely: training IMU is PERFECT synthetic FK (from AMASS), the test is REAL IMU. The control recipe already adds one realism knob (AUG_CALIB_RAD=0.12217, per-sensor mounting rotation) but leaves accelerometer imperfections, orientation noise, gyro drift, and heading randomization OFF. If closing a real sim-to-real gap, augmentation could improve the SOLO model on real-IMU test (a direct headline lever, not just decorrelation). Each member = H's L60 control recipe (seed 1) + one augmentation axis; A/B vs the control L60 member (solo win125 = 13.04 sel / **14.40 test8** / 14.11 all).

**Member A — AUG_YAW (heading invariance): HURTS, big (−reject).** AMASS is heading-canonicalized; AUG_YAW rotates each window by a random world-yaw to force heading invariance (root-relative metric → target unchanged). Solo win125: **15.04 sel / 16.79 test8 / 16.42 all → +2.0/+2.39/+2.31 vs control** — a large degradation. Fold into H: sel sweep 0 → 12.29, 0.25 → 12.31, 0.5 → 12.34, 1 → 12.42, 2 → 12.59 (monotone worse, sel-opt weight 0); test8 0.5 → 13.91 (H5 13.83). **REJECT.** Lesson: the test set's heading distribution is consistent/canonical enough that randomizing it removes a cue the model legitimately uses — randomizing something the test does NOT randomize just makes training harder. (Note: the physically-grounded realism knobs below are different — they model imperfections that ARE present in the real test IMU.)

**Member B — AUG_ACC (accelerometer realism: bias/scale/white-noise + orientation noise): HURTS (−reject).** `AUG_ACC_BIAS=0.02 AUG_ACC_SCALE=0.03 AUG_ACC_STD=0.05 AUG_ORI_STD=0.05` — models the real accelerometer's constant offset (~0.6 m/s²), gain error (~3%), white noise, and small orientation jitter, all imperfections genuinely present in the real test IMU (unlike AUG_YAW). Solo win125: **14.33 sel / 16.44 test8 / 15.99 all → +1.29/+2.04/+1.88 vs control** — a large degradation, same magnitude as AUG_YAW. Fold into H: sel sweep 0 → 12.29, 0.25 → 12.26, 0.5 → 12.25 (min, −0.04 mirage), 1 → 12.26, 1.5 → 12.29, 2 → 12.34; at the sel-optimal w=0.5, test8 = 13.90 (H5 13.83 → **+0.07 worse**), all = 13.55 (H5 13.50 → +0.05 worse). The sel gain is a mirage that reverses on the report split. **REJECT.** Lesson: even a *physically-grounded* imperfection hurts — the perfect-FK training signal is already the right target distribution, and injecting sensor noise just degrades the mapping the model must learn. The real-IMU gap is not an input-noise gap that train-time augmentation can close.

**Member C — AUG_GYRO (gyro-integration drift, yaw-only): HURTS (−reject, cleanest).** `AUG_GYRO_N=0.015 AUG_GYRO_RW=0.002 AUG_GYRO_YAWONLY=1` — real IMU orientation is the integral of a noisy gyro → sqrt-time random-walk drift, corrected in pitch/roll by gravity (ESKF) but NOT in yaw → yaw-only drift, an imperfection genuinely present in the real test IMU. Solo win125: **14.10 sel / 15.87 test8 / 15.49 all → +1.06/+1.47/+1.38 vs control** (hurts, slightly less than YAW/ACC). Fold into H: sel sweep 0 → 12.29, 0.25 → 12.32, 0.5 → 12.36, 1 → 12.44, 1.5 → 12.52, 2 → 12.59 — **strictly monotone worse from w=0, sel-optimal weight 0, no mirage at all** (cleaner reject than ACC); every positive weight worsens test8 (0.5 → 13.93 vs H5 13.83). **REJECT.**

**§14 axis conclusion — sim-to-real input augmentation is DEAD (all 3 members reject).** Heading randomization (YAW, +2.39 test8), accelerometer realism (ACC bias/scale/noise, +2.04), and gyro-integration drift (GYRO, +1.47) ALL hurt the solo model, and none improves the ensemble (sel-optimal weight 0 or a −0.04 mirage that reverses on report). Triply-confirmed lesson: **the perfect-FK synthetic training signal is already the correct target distribution for the real-IMU test; injecting input imperfections only degrades the learned mapping.** The real-IMU gap is NOT an input-noise gap that train-time augmentation can close — it is the inherent 3-IMU→full-pose ambiguity. (The one realism knob that DOES help, per-sensor mounting rotation AUG_CALIB_RAD=0.12217, is a geometric calibration uncertainty, not sensor noise; its magnitude is swept separately in §16.)

## 15. Inference-time test-time augmentation (TTA) via eval-stride — is there a free gain from denser overlap-averaging? (2026-11-03)

**Idea / why.** `windowed_inference` averages overlapping per-frame r6d predictions (denser `TF_EVAL_STRIDE` → more windows cover each frame → variance reduction). Unlike the eval-window *length* axis (settled: shorter-window gain is a sel-reversing test artifact), stride is a pure smoothing/variance-reduction op that changes no receptive field, so it should transfer across splits if it helps at all. Pure inference on the H5 headline, window fixed at 125; **select stride on sel, report test8 at that stride.** Baseline stride=31 = 12.29 sel / 13.83 test8 / 13.50 all.

**Verdict: NEUTRAL — no free lever.** sel sweep: stride 10 → 12.27, 15 → 12.28, 20 → 12.28, 25 → 12.27, 31 → 12.29, 40 → 12.31, 62 → 12.34, 125 → 12.52. The sel-optimum (stride 10/25, 12.27) is a −0.02 flicker over 31; at the sel-best stride=10, **test8 = 13.83 and all = 13.50 — identical to the headline**. Coarser strides (62/125 = less averaging) monotonically hurt. So stride=31 already sits on the flat variance-reduction plateau (W125/stride31 ≈ 4× per-frame coverage, past the averaging knee); denser overlap buys nothing and sparser overlap costs. H's inference config is confirmed well-chosen — no accuracy left on the table at inference. (Consistent with the settled "context-window investigation DONE — no free lever.")

**Addendum — ensemble family-weight balance (flow vs regression): also NEUTRAL.** Second inference-config lever: H5 = 3 regression + 2 flow members, uniform-weighted. Swept one free ratio wf on the flow pair (regression fixed at 1), select on sel: wf 0.5 → 12.35, 0.75 → 12.31, 1.0 → 12.29, 1.25 → 12.28 (min), 1.5 → 12.29, 2.0 → 12.30 — a shallow bowl centered at wf≈1, sel-opt a −0.01 flicker. At the sel-best wf=1.25, test8 = 13.83 and all = 13.50 — **identical to the uniform headline**. Uniform weighting is already optimal. Both inference-config levers (stride, family weight) are flat at H5's current settings → the inference pipeline is confirmed well-tuned, no accuracy left on the table.

## 16. AUG_CALIB_RAD magnitude sweep — is the one known-good realism knob already optimally tuned? (2026-11-03)

**Idea / why.** Per-sensor mounting-rotation augmentation (AUG_CALIB_RAD) is the ONE realism knob in the control recipe and the only augmentation known to help (all sim-to-real NOISE knobs hurt, §14) — but its magnitude has been pinned at 0.12217 (~7°) the entire campaign, never swept. Mounting-orientation uncertainty IS present in real data, so the optimum need not be at 7°. Each point = H's L60 control recipe (seed 1), only AUG_CALIB_RAD changed; solo A/B vs control L60 7° (13.04 sel / **14.40 test8** / 14.11 all) + H6 fold.

**Verdict: 7° is the optimum — already well-tuned, no free lever.** Solo test8 forms a clean interior-minimum U-curve: **5° = 15.90, 7° = 14.40, 10° = 15.07, 15° = 15.43** (every other point worse; left arm 5→7 improves, right arm 7→10→15 monotone worsens). Note the split divergence — on SOLO sel, SIP *decreases monotonically* with more aug (5° 13.15, 7° 13.04, 10° 12.84): a sel mirage (more aug happens to suit the 2 sel participants), while the held-out report (test8) shows the true U with the minimum right at the incumbent 7°. H6 folds all reject the same way: calib10 as a 6th member drives sel monotone down (w=2 → 12.17, wants high weight) but at that sel-selected weight test8 = 13.91 / all = 13.54 (both worse than H5 13.83/13.50); calib5 identical pattern. Report-optimal fold weight 0 in every case. **The control recipe's AUG_CALIB_RAD=0.12217 was already at its optimum** — no accuracy left on this knob. (4-point curve 5/7/10/15° complete — 15° solo 14.00 sel / 15.43 test8 / 15.12 all confirms the upper tail; 7° is the definitive minimum.)

## 17. Loose-sensor (pocket-phone) augmentation — does targeting the one genuinely-loose sensor help? (2026-11-04)

**Idea / why.** Uniform calib is optimal at 7° (§16) — raising it to 10° hurt by over-augmenting the tightly-worn watches. But the right-pocket phone (slot 3 = `rp` in `lw_rw_rp`) is genuinely LOOSER than the watches: it sits at a larger/variable mounting angle and physically SHIFTS mid-use, discrepancies uniform calib cannot express and no existing member models. The loader's Loose-Inertial-Poser knobs (per-sensor override, loader L330/L347) let the pocket get more while the watches stay at the optimal 7°. Clean 2×2 factorial on the pocket, isolating the GEOMETRIC mounting axis (which helps, §16) from the sensor-NOISE axis (which died, §14): {extra static calib 10°} × {mid-window reseat step}. Each = H's L60 control recipe (seed 1); solo A/B vs control L60 (13.04 sel / **14.40 test8** / 14.11 all) + H6 fold.

**Cell: reseat-only (pocket 7° static + 10° mid-window reseat, no extra static): HURTS (−reject).** `AUG_LOOSE_SENSORS=3 AUG_LOOSE_RESEAT_RAD=0.175`. Models the pocket phone re-settling at a random time (a step change in its orientation from that frame on) — the one phenomenon uniform calib can't do. Solo win125: **13.58 sel / 15.96 test8 / 15.45 all → +0.54/+1.56/+1.34 vs control** — hurts clearly. Fold into H: sel sweep 0 → 12.29, 0.5 → 12.22, 1 → 12.18, 1.5 → 12.17 (min, −0.12 mirage), 2 → 12.18; at the sel-selected w=1.5 test8 = 13.97 (H5 13.83 → +0.14 worse), and every positive weight worsens test8. **REJECT.** The mid-window pocket-shift, though a real test phenomenon, degrades the mapping just like every other input perturbation.

**Cell: static+reseat (pocket 10° static calib + 10° mid-window reseat, watches stay 7°): HURTS (−reject).** `AUG_LOOSE_SENSORS=3 AUG_LOOSE_CALIB_RAD=0.175 AUG_LOOSE_RESEAT_RAD=0.175`. The full targeted recipe: extra static mounting angle on the pocket (per-sensor override, loader L330 REPLACES global for slot 3 only — watches keep the optimal 7°) plus the mid-window re-seat step. Solo win125: **13.29 sel / 14.94 test8 / 14.59 all → +0.25/+0.54/+0.48 vs control** — hurts, but notably *less* than reseat-only (+1.56 test8), so the static-calib piece is near-neutral and the reseat does most of the damage; combining them even partly offsets the reseat harm. Fold into H: sel sweep 0 → 12.29, 0.25 → 12.29, 0.5 → 12.29 (flat tie), 1 → 12.31, 1.5 → 12.33, 2 → 12.36 (monotone worse above 0.5); sel-optimal weight ≈0, and at the most generous tied weight (w=0.5) test8 = 13.85 (H5 13.83 → +0.02 worse). Every positive weight worsens test8. **Report-optimal weight 0 → REJECT.** Per-sensor targeting (watches at optimum, pocket over-augmented) hurts less than uniform-10° (§16) but still never beats the incumbent.

**Cell: static-only (pocket 10° static calib, watches 7°, no reseat): HURTS (−reject).** `AUG_LOOSE_SENSORS=3 AUG_LOOSE_CALIB_RAD=0.175`. Isolates the per-sensor GEOMETRIC mounting axis — extra static angle on the pocket only, no mid-window motion. Solo win125: **13.02 sel / 15.22 test8 / 14.74 all → −0.02/+0.82/+0.63 vs control** (sel tied — the familiar sel mirage; test8 clearly worse). Fold into H: sel sweep is **monotone decreasing** (0 → 12.29, 0.25 → 12.24, 0.5 → 12.20, 1 → 12.15, 1.5 → 12.13, 2 → 12.12) — the same mirage signature as calib-10 (§16): sel wants unbounded weight, no interior optimum. Under honest sel-selection the weight pins at the max tested (w=2), where test8 = 13.89 (+0.06 worse) / all = 13.51 (worse). The apparent w=0.5 test8 = 13.82 (−0.01) / all = 13.47 (−0.03) is only visible if you PEEK at test8 — not sel-selectable, and within the ±0.03 noise floor anyway. **REJECT.**

**§17 axis conclusion — loose-sensor pocket augmentation is DEAD.** The 2×2 factorial on the genuinely-loose right-pocket phone is complete, and all three non-control cells hurt the held-out report: **control 14.40 (incumbent) · reseat-only 15.96 (+1.56) · static-only 15.22 (+0.82) · static+reseat 14.94 (+0.54)** (solo test8). None folds into H with a report-positive weight under honest sel-selection (every cell shows the sel-mirage — sel wants more aug, test8 rejects). The harm ordering (combo < static < reseat) is within the ~0.5–1° single-member noise, not a real interaction; the robust signal is that **every** loose-pocket config degrades test8 by +0.5 to +1.6. This confirms §14's lesson on new ground: the perfect-FK synthetic training signal is already the correct target for the real-IMU test, so even *physically-motivated, per-sensor-targeted* input perturbations (watches held at the §16 optimum, only the loose pocket augmented) still degrade the learned mapping. Per-sensor targeting reduces the harm vs uniform-10° (§16) but never reverses its sign. **The entire input-augmentation lever family — noise (§14), uniform calib magnitude (§16), and targeted loose-sensor geometry/motion (§17) — is now exhausted and dead.** The headline H5 stays **12.29 sel / 13.83 report / 13.50 overall**.

## 18. RoMo-SMPL (CVPR'26) — is it useful, and is it better than MotionMillion? Data probe (2026-11-25)

**What it is.** `RoMoDataset/RoMo-SMPL` (arXiv 2605.26241): 813,931 in-the-wild video clips at 30 fps as native SMPL parameters (global orient + 21-joint body pose + per-clip betas + translation), recovered with **GVHMR** — the same video-estimated class as MotionMillion's MotionGV part. Five captions + a 3-level taxonomy per clip (54 categories / 691 subcategories / 2,473 atomic actions in two shards). CC BY-NC 4.0, ~45 GB parquet, not gated. Clips average 5.4 s (median 3.9 s) → **≈1,230 h** (extrapolated from 4,096 clips); 71 % of the time sits in clips ≥ 5 s (a full 125-frame training window). World frame is already y-up with a consistent floor, so it drops into `synth_imu` with no 272-dim recovery step (unlike MotionMillion). Top categories by time: Fitness 17 %, Communication 12 %, Gestures 11 %, Sport 8 %, Pet Care 5 %.

**Probe** (`scripts/1. Preprocessing/romo_probe.py`): 2,048 RoMo clips (one train shard) pushed through our exact synthesis path (30→60 fps matrix-space resample → 6 virtual IMUs → 25 fps; the 1,074 clips ≥ 4 s enter the table), then scored with the `diplike_select.py` definitions plus wrist-signal measures, next to the packed reference sets and the REAL watch signals of the test set. Medians over one random 4 s window per sequence:

| source | pose dist to test set (°) | dist to DIP (°) | static frames | wrist \|acc\| median (m/s²) | wrist ang. vel (°/s) | wrist ang. acc (°/s²) | acc power > 6 Hz | elbow twist std (°) |
|---|---|---|---|---|---|---|---|---|
| **IMUPoser test set (real IMU)** | 12.3 (self) | 19.5 | – | **2.95** | **115** | **1079** | 0.059 | 7.9 |
| DIP-train | 18.4 | 12.8 | 0 % | 2.05 | 83 | 1072 | 0.005 | 8.9 |
| Nymeria (control) | 20.8 | 20.1 | 0 % | 1.40 | 64 | 1041 | 0.011 | 6.7 |
| AMASS CMU (control) | 14.6 | 16.9 | 0 % | 2.25 | 86 | 1149 | 0.015 | 6.7 |
| MotionMillion mocap (MM_) | 20.1 | 19.2 | 0 % | 1.56 | 80 | 1002 | 0.050 | 7.5 |
| MotionGV filtered (MGV_, 637 h) | 19.0 | 19.9 | 28 % | 0.46 | 33 | 338 | 0.010 | 5.2 |
| MotionGV raw (MGVRAW_, 724 h) | 19.3 | 20.1 | 15 % | 0.69 | 35 | 439 | 0.038 | 5.1 |
| **RoMo-SMPL** | **22.5** | 21.9 | 4 % | 1.06 | 45 | 616 | **0.066** | 7.2 |

**Reading.**
- **Better curated than MotionGV on every motion-content axis:** 4 % static frames vs 15–28 %, ~1.5–2× the wrist motion energy, forearm twist at mocap level (7.2° vs 5.1°), ~1.7× the hours we hold of MotionGV, native SMPL, and a taxonomy to select with. Its curation ("aggressively removes static and artifact-prone sequences") is visible in the data.
- **Same systematic limit as every GVHMR source:** wrist rotational dynamics are ~55 % of real mocap / real IMU (616 vs ~1050 °/s²; MotionGV is ~30–40 %). Mocap-derived synthetic IMU matches the real watch signal on this measure; video-estimated does not.
- **Two things are worse than MotionGV:** (1) pose distribution is the FARTHEST from the test set of any source (22.5° vs 19.3°; Fitness/Pet Care/Driving-style floor and seated poses dominate), and (2) it is the jitteriest (acc power > 6 Hz 0.066 vs 0.038 raw GV; 0.66 % of 25 fps frames exceed 50 m/s² against our < 0.2 % rule; 16 % of clips have a 60 fps frame > 120 m/s²) — spike filtering / `ACC_CLAMP` is mandatory.
- Our DIP-like rule (dist ≤ 20°, acc95 ≤ 22, div ≥ 4) keeps 27–32 % of RoMo time ≈ **330–390 h** (MotionGV raw: 258 h).

**Prior from our own record (zero-shot IMUPoser, S20, control = 17.03):** MotionGV all-raw 19.20, filtered 17.97, random 256 h 18.19, DIP-like filtered 17.69, **DIP-like raw 16.87 (the only tie)**; MotionMillion mocap 18.75; every larger new-data recipe 17.7–18.8. So video-estimated data has been neutral at best for this metric. RoMo is the better dataset of the two, but the decisive question is whether "better curated GVHMR" changes that sign — only a training A/B answers it. **Next: convert RoMo, then replicate the MotionGV grid at S20 (control + all-RoMo, control + DIP-like RoMo) for a like-for-like comparison; promote to an L60 early-SWA member only if it reaches parity.**

## 19. Seed replicas of the L60 control member — seed-averaging the L vote does not help; single-model seed spread is 2.7° (2026-11-25)

**Question.** H5 has architecture diversity but each member is one seed. The 10-30 test added seeds as EXTRA members (hurt). Untested: weight-PRESERVING seed-averaging of the single L60 vote. Trained exact replicas of H's L60 control recipe at seeds 2 and 3 (seed 1 = the H5 member), early-SWA each (snap 10/20/30 + top-3), evaluated at H's config (win125 / stride31).

**Solo (sel / test8 / all):** seed 1 **13.04 / 14.40 / 14.11** · seed 2 **13.12 / 14.77 / 14.42** · seed 3 **14.20 / 17.12 / 16.49**. A 2.7° report-split range for one recipe. Seed 3's single best checkpoint is NOT bad (whole-set 15.78 at the default eval, better than seed 2's 16.10); its early-SWA average is (16.49 > 15.78, i.e. averaging HURT, where it helps seeds 1–2 by ~1.7°). Its top-3 checkpoints sit at epochs 55/56/57 (seed 1: 39/40/49, seed 2: 45/47/48): the later the top-3, the farther they are from the epoch-10/20/30 snapshots they are averaged with. So a large part of the "seed variance" of this recipe is variance in WHERE the best checkpoints fall, which the fixed early+top-3 averaging rule is sensitive to.

**Inside H (weights over L60 seed1/seed2/seed3; other four members at 1):**

| config | sel | test8 | all |
|---|---|---|---|
| H5 (1, 0, 0) | 12.29 | **13.83** | 13.50 |
| avg of seeds 1+2 (½, ½, 0) | 12.25 | 13.83 | 13.49 |
| avg of seeds 1+3 (½, 0, ½) | 12.18 | 13.88 | 13.51 |
| avg of all three (⅓ each) | 12.18 | 13.86 | 13.50 |
| + seed 2 (1, 1, 0) | 12.28 | 13.85 | 13.51 |
| + seed 3 (1, 0, 1) | **12.17** | 13.95 | 13.57 |
| + both (1, 1, 1) | 12.18 | 13.96 | 13.58 |
| + both at ½ | 12.20 | 13.88 | 13.52 |

**Verdict: no gain → seed lever CLOSED.** Selection prefers every variant containing seed 3 — the model that is 2.7° worse alone on report — and each of those is worse on report (+0.03 to +0.13). The only neutral variant (seeds 1+2) ties H5. Same sel-mirage as §12/§14/§16/§17. Headline stays 12.29 / 13.83 / 13.50.

**Consequence for every single-model A/B (incl. the RoMo test, §18):** one run per arm cannot resolve differences below ~1–2° on the report split. The control reference is now a 3-seed band (test8 14.40 / 14.77 / 17.12, median 14.77), and a candidate recipe needs ≥ 2–3 seeds, read both as single-best-checkpoint and as early-SWA. Worth testing separately: a fixed-epoch averaging rule (e.g. snapshots 10/20/30 + 40/50/60) that does not depend on where the validation-best checkpoints land.

## 20. RoMo pretraining, interim read at epoch 5 (2026-11-25, 15:10 ET)

**fig3 status (6.7 h in):** `romo_pre_l15` and `romo_pre_l15_s2` 7/15 epochs (57 min/epoch, finish ≈ 22:30 ET); `mix_romo_l20` 4/20 (≈ 33 h total); `mix_romo_s20` 14/20 (finish ≈ 18:00 ET) → `dl_romo_s20`; `ctrl_l60_fig3_s1` 25/60 (finish ≈ 01:30 ET). `diplike_select` on RoMo: keeps **313.6 h of 996.6 (31 %)**, keep-list written.

**RoMo-only model at epoch 5, zero-shot, single unaveraged checkpoint (sel / test8 / all):** **16.86 / 19.83 / 19.19**. Reference single unaveraged control checkpoints (`l60_seed2`): epoch 10 15.31 / 19.33 / 18.47, epoch 20 14.35 / 18.19 / 17.37. In optimizer updates RoMo epoch 5 ≈ control epoch 26, so RoMo-only is ≈ 0.5–1.6° behind control on report (1.5–2.5° on sel) — a model that has never seen mocap or real IMU. Output is jitterier (180–198 vs 83–151). Not a verdict on the two-stage idea; it says the starting point is not far off.

**Launched locally (GPU0):** `romo5_ctrl_l60` = the unchanged local control L60 recipe (seed 1, batch 256) warm-started from that epoch-5 snapshot, snapshots 10/20/30/40/50/60. Directly paired with local control seed 1 (13.04 / 14.40 / 14.11); gives the 5-epoch dose point about 9 h before fig3's 15-epoch chain.

**17:20 ET — `mix_romo_s20` finished (S model, control + all RoMo, 1,264 h, 20 epochs, single stage): whole-set zero-shot SIP 18.13.** S20 control band 17.03–17.74 (4 runs) → **+0.4 to +1.1° worse**. MotionGV grid for comparison: raw 19.20, filtered 17.97, DIP-like raw 16.87. So RoMo mixed in raw is 1.07° better than MotionGV raw and level with filtered MotionGV, but mixing video-estimated data into the control set still hurts zero-shot. Jitter 279 (control S ≈ 150–200). `dl_romo_s20` (control + DIP-like RoMo, 313.6 h kept → 580.6 h, 510,987 windows) started automatically, ≈ 3.8 h.

**21:06 ET — `dl_romo_s20` finished (S model, control + DIP-like RoMo, 313.6 h of RoMo kept → 580.6 h, 20 epochs): whole-set zero-shot SIP 17.41.** Inside the S20 control band (17.03–17.74) → **neutral**; the selection recovers 0.72° of the 18.13 all-RoMo result but does not repeat MotionGV DIP-like's 16.87. Single-stage mixing verdict for RoMo: raw hurts, DIP-like subset is neutral. A same-machine S20 control (`ctrl_s20_fig3`) was started on the freed GPU to anchor both screens (≈ 1.5 h).

**22:12 ET — both RoMo-only pretrains finished.** In-run whole-set zero-shot (best-val checkpoint): seed 1 **19.24**, seed 2 **19.55**. Same evaluation on seed 1's snapshots: epoch 5 **19.16** (jitter 226), epoch 10 **19.35** (279), epoch 15 19.24 (292) → RoMo-only **saturates by epoch 5** and only gets jitterier. Control-only single best checkpoints by the same evaluation: 15.78–16.10 → RoMo alone is ≈ 3.5° behind (this supersedes the 15:10 "1–2° at a similar stage" reading). Stage 2 (unchanged control recipe from these weights, fig3): `romo_ctrl_l60` (seed 1, pretrain 1; ETA 09:00 ET), `romo_ctrl_l60_p2` (seed 1, pretrain 2's best-val checkpoint = epoch 11; ETA 07:10 ET), `romo_ctrl_l60_s2` (seed 2, pretrain 1; GPU3; ETA ≈ 14:00 ET), `romo_ctrl_l60_s3` (seed 3; auto-starts on GPU1 after `ctrl_l60_fig3_s1`, via `tools/launch_after.sh`). New stage-2 runs save snapshots 10–60.

**23:00 ET — `ctrl_s20_fig3` (same-machine S20 control anchor): 17.42 whole-set**, inside the local band 17.03–17.74 → fig3 and local agree at S20. Against it: all-RoMo mix +0.71 (18.13), DIP-like RoMo mix −0.01 (17.41, neutral). Jitter 170 (control) vs 279 / 268 (RoMo mixes).

**23:23 ET — `ctrl_l60_fig3_s1` (fig3 control baseline, seed 1, batch 128 × 2):** early-SWA **13.89 / 15.66 / 15.28** (sel / test8 / all), single best checkpoint 14.48 / 16.86 / 16.35. Inside the local control band → the control reference is now four runs, report **14.40 / 14.77 / 15.66 / 17.12** (median 15.2). Same seed as local seed 1 but 1.26° worse on report, i.e. the seed does not pin the outcome across machines. Scored on fig3 with `tools/score_run.sh` (same averaging rule and eval settings as local). `romo_ctrl_l60_s3` auto-started on the freed GPU at 23:23 ET.

## 21. RoMo → control, first two-stage results (2026-11-26, 01:15 ET)

**`romo5_ctrl_l60` (5 RoMo epochs → unchanged local control L60 recipe, seed 1): no gain.** Early-SWA by the standing rule **14.59 / 16.34 / 15.96** (sel / test8 / all); paired control seed 1 13.04 / 14.40 / 14.11; control band on report 14.40 / 14.77 / 15.66 / 17.12. Single best checkpoint (epoch 48) 14.05 / 16.22 / 15.75 ≈ control single best (fig3: 14.48 / 16.86 / 16.35).

**Fold into H5 (sel / test8; H5 = 12.29 / 13.83):** + avg 12.50 / 14.07 · + avg at ½ 12.39 / 13.95 · + best 12.38 / 14.05 · + best at ½ 12.33 / 13.94 · swap L60 for avg 12.51 / 14.12 · swap for best 12.37 · mean(L60, avg) 12.38. Every variant is worse on sel (and on report) → not added; headline unchanged.

**Why averaging gained nothing — a property of the snapshot rule.** `SNAPSHOT_EPOCHS` copies the *best-so-far* checkpoint at epoch N, not the weights at epoch N. A from-scratch control run keeps improving through epoch 30, so its three snapshots are three different epochs (7 / 18 / 29). A warm-started run reaches its best validation loss within a few epochs: here snap_ep10 = snap_ep20 = the epoch-8 checkpoint and snap_ep30 = snap_ep40 = epoch 28, so the "six-member" average was {8, 8, 28, 45, 48, 50}.

**What the RoMo start does give: a head start.** The epoch-8 checkpoint alone scores 14.30 / 17.61 / 16.90, against 15.31 / 19.33 / 18.47 (epoch 7) and 14.35 / 18.19 / 17.37 (epoch 18) for control seed 2.

**Early read of the 15-epoch-pretrain stage-2 runs on fig3 (still training), single best-val checkpoints (sel / test8 / all / dip_test):**

| checkpoint | sel | test8 | all | dip_test |
|---|---|---|---|---|
| `romo_ctrl_l60_p2`, epoch 5 | 13.77 | 16.38 | 15.82 | 23.27 |
| `romo_ctrl_l60`, epoch 6 | 14.27 | 17.15 | 16.53 | 23.32 |
| `romo_ctrl_l60_s2`, epoch 6 | 13.45 | 16.30 | 15.69 | 23.14 |
| `romo_ctrl_l60_p2`, after 20 epochs | 14.26 | 16.57 | 16.08 | 23.54 |
| control fig3, single best (epoch 43) | 14.48 | 16.86 | 16.35 | 24.33 |
| control fig3, early-SWA | 13.89 | 15.66 | 15.28 | 24.05 |

About 5 control epochs after RoMo pretraining already equals a fully trained control single checkpoint on IMUPoser and is ≈ 1° better on DIP; validation loss (dip_train) is 0.0277–0.0285 against 0.0308 for control and rises afterwards. The other 55 epochs at constant LR 3e-4 add nothing, and all four runs have their top-3 validation checkpoints in epochs 1–14, so the standing rule will average near-identical early checkpoints. `tools/keep_last.sh` now keeps real mid-training weights (every 10 epochs) on fig3.

**Follow-up launched (local GPU0):** short annealed fine-tunes from the 15-epoch RoMo weights — `romo15_ft15_cos` (15 epochs, cosine 3e-4 → 3e-6), `romo15_ft30_cos` (30 epochs), `romo15_ft15_lr1e4` (15 epochs from 1e-4). Variant chosen on sel only.

**Addendum (2026-11-26, 07:50 ET) — second two-stage result, a checkpointing gap, and the restart.**

- **`romo_ctrl_l60_p2`** (15 RoMo epochs with pretrain seed 2 → unchanged control L60, seed 1, fig3) finished: standing-rule average **13.81 / 16.27 / 15.74**, single best (epoch 5) 13.77 / 16.38 / 15.82, in-run default eval 15.91. Its top-3 are epochs 5, 8 and 14. **No gain** (control band on report 14.40–17.12, median 15.2).
- **Checkpointing gap.** On Lightning 2.6.5 `last.ckpt` is only rewritten when a top-3 checkpoint is, so the `traj_ep*.ckpt` files kept by `keep_last.sh` were md5-identical copies of the last top-3 file. The table row "after 20 epochs" above is really the epoch-14 checkpoint, and no late-epoch weights exist for any warm-started run (nor the final annealed weights of the first-pass cosine fine-tunes).
- **Fix:** `KEEP_EPOCHS=5,10,…` in the trainer (`_KeepEpochs` callback → `traj_ep<N>.ckpt` = the actual weights after epoch N). Smoke-tested on fig3: `traj_ep3` equals the epoch-3 checkpoint's weights, `traj_ep1` differs.
- **Restarts.** fig3 `romo_ctrl_l60` / `_s2` / `_s3` were stopped at epochs 50 / 32 / 30 (nothing further could be saved) and resumed in place from their `last.ckpt` (epochs 10 / 8 / 19) with `KEEP_EPOCHS` every 5. New `ctrl_l60t_fig3_s1` (control from scratch, seed 1, same setting) is the same-rule reference. Local `romo15_ft15_cos` resumed at epoch 13 and `romo15_ft30_cos` at epoch 20 with their final weights kept; `romo15_ft15_lr1e4` runs fresh. First-pass `romo15_ft15_cos`: best mid-anneal checkpoint (epoch 8) = 16.13 whole-set by the in-run eval.
- **Same-rule comparison available today** (uniform average of each run's top-3 checkpoints only; sel / test8 / all / dip_test):

| run | top-3 epochs | sel | test8 | all | dip_test |
|---|---|---|---|---|---|
| `romo5_ctrl_l60` | 45, 48, 50 | 13.95 | 16.16 | 15.68 | 23.38 |
| `romo_ctrl_l60_p2` | 5, 8, 14 | 13.98 | 16.38 | 15.87 | 23.05 |
| control fig3 seed 1 | 43, 47, 60 | 14.10 | 16.01 | 15.60 | 23.51 |

RoMo-started and control runs are level on IMUPoser under one rule. The DIP edge is 0.1–0.5°, not 1°: averaging closes most of control's single-checkpoint gap (24.33 → 23.51).

**Addendum (2026-11-26, 08:15 ET) — `romo15_ft15_cos` (RoMo15 weights → 15 control epochs, cosine 3e-4 → 3e-6): no gain.** sel / test8 / all / dip_test: best single (epoch 8, the sel-chosen variant) **13.68 / 16.64 / 16.01** / 23.33; final annealed weights 13.90 / 17.12 / 16.43 / 23.22; top-3 average 13.78 / 16.72 / 16.09 / 23.16; top-3 + final 13.81 / 16.78 / 16.14 / 23.15. Annealing left the final model worse than the mid-anneal best, so the head start does not become a better finish this way either.

**Addendum (2026-11-26, 10:00 ET) — `romo15_ft30_cos` (the same with 30 control epochs): no gain, same as 15 epochs.** sel / test8 / all / dip_test: top-3 average (epochs 8, 10, 19; the sel-chosen variant) **13.66 / 16.66 / 16.02** / 23.11; best single (epoch 10) 13.81 / 16.81 / 16.17 / 23.18; final annealed weights 14.26 / 17.19 / 16.56 / 23.28; average of the real weights at epochs 20, 25, 30: 14.17 / 17.10 / 16.47 / 23.29; top-3 + those three 13.89 / 16.82 / 16.19 / 23.18. In both annealed fine-tunes the late weights are worse on IMUPoser than the early validation-best ones, i.e. more control training after the RoMo start moves the model away from, not toward, the collected dataset.

**Addendum (2026-11-26, 11:30 ET) — interim trajectory read with real weights (runs at epoch 20–30 of 60).** Uniform averages of `traj_ep<N>.ckpt`; sel / test8 / all / dip_test:

| run | epochs averaged | sel | test8 | all | dip_test |
|---|---|---|---|---|---|
| `romo_ctrl_l60_s2` | 10, 15, 20 | 13.35 | 16.17 | 15.56 | 23.50 |
| `ctrl_l60t_fig3_s1` (control) | 10, 15, 20 | 13.90 | 17.28 | 16.56 | 26.59 |
| `romo_ctrl_l60` | 15, 20, 25, 30 | 13.90 | 16.46 | 15.91 | 23.48 |
| `romo_ctrl_l60_s3` | 20, 25, 30 | 13.80 | 16.37 | 15.82 | 23.49 |
| `romo_ctrl_l60` single | 30 | 14.12 | 17.38 | 16.68 | 24.06 |
| `ctrl_l60t_fig3_s1` single | 20 | 14.27 | 18.35 | 17.47 | 25.42 |

At equal training time the RoMo start is ~1.1° ahead on test8 (and 3° on DIP) at epoch 20, but the RoMo-started runs are flat from epoch 20 to 30 (16.2–16.5) while control keeps improving to the end (finished control: 14.40–17.12; fig3 seed 1 = 15.66). Interim only; the final rule is chosen on sel when the runs finish.

**Addendum (2026-11-26, 12:40 ET) — `romo15_ft15_lr1e4` (15 control epochs, cosine from 1e-4): no gain; fine-tunes folded into H5: not adopted.**

- Solo, sel / test8 / all / dip_test: average of the real weights at epochs 5, 10, 15 (the sel-chosen variant) **13.55 / 16.71 / 16.03** / 23.28; top-3 average 13.59 / 16.82 / 16.13 / 23.30; top-3 + trajectory 13.57 / 16.76 / 16.07 / 23.29; best single (epoch 8) 13.64 / 16.94 / 16.23 / 23.47; final 13.78 / 16.90 / 16.23 / 23.45. The three short fine-tunes land at 16.64 / 16.66 / 16.71 on test8: schedule length and starting LR make no difference.
- Folded into H5 as a sixth member X (sel SIP; H5 = 12.29):

| X | +1 | +0.5 | +0.25 | split L60 vote | replace L60 |
|---|---|---|---|---|---|
| `romo15_ft15_cos` best single | 12.28 | 12.27 | 12.28 | 12.25 | 12.25 |
| `romo15_ft30_cos` top-3 avg | 12.29 | 12.28 | 12.28 | 12.26 | 12.26 |
| `romo15_ft15_lr1e4` trajectory avg | 12.25 | 12.25 | 12.27 | 12.23 | **12.21** |

The sel-best configuration (low-LR fine-tune replacing the L60 control member) scores **14.15 on test8 and 13.73 on all**, against 13.83 / 13.50 for H5: the 0.08° sel gain does not transfer (the same sel-mirage pattern as §12). Headline unchanged.
- Local GPU: `ctrl_l60t_local_s1` (control from scratch, seed 1, `KEEP_EPOCHS` every 5) started 12:32 ET as a second sample for choosing the averaging rule.

**Addendum (2026-11-26, 17:10 ET) — `romo_ctrl_l60` finished with real weights for the whole control stage: no gain.** sel / test8 / all / dip_test:

| variant | sel | test8 | all | dip_test |
|---|---|---|---|---|
| top-3 + traj 15–60 (sel-chosen) | **13.91** | **16.26** | **15.75** | 23.27 |
| traj 15–60 (10 points) | 14.01 | 16.39 | 15.88 | 23.46 |
| traj 30–60 | 14.13 | 16.65 | 16.11 | 23.53 |
| traj 45–60 | 14.23 | 16.73 | 16.19 | 23.36 |
| top-3 (epochs 6, 13, 14) | 14.00 | 16.66 | 16.09 | 22.79 |
| standing rule | 14.02 | 16.63 | 16.07 | — |
| best single (epoch 14) | 14.23 | 16.84 | 16.28 | — |
| epoch 60 single | 14.56 | 17.21 | 16.64 | 23.50 |

Trajectory averaging helps a RoMo-started run by only ~0.3° and the late weights are worse than the early ones, so the checkpointing gap was not hiding a gain. Control: 14.40–17.12 on test8 (fig3 seed 1 = 15.66). New runs on fig3: `romo_nym_l60` (RoMo15 → Nymeria only, GPU2, started 16:47 ET), `nym_l60_fig3` (Nymeria-only reference, GPU4 after `ctrl_l60t_fig3_s1`), `ctrl_l60t_fig3_s2` (control seed 2 with `KEEP_EPOCHS`, GPU1 after `romo_ctrl_l60_s3`).

**Addendum (2026-11-26, 17:35 ET) — `mix_romo_l20` (control + all RoMo in one stage, L, 20 epochs): no gain.** sel / test8 / all / dip_test: snapshots 5/10/15 + top-3 (the sel-chosen variant) **13.82 / 17.20 / 16.47** / 23.23; top-3 (epochs 15, 18, 20) 13.98 / 16.88 / 16.26 / 23.04; best single (epoch 20) 14.42 / 16.90 / 16.36 / 23.63; the epoch-9 checkpoint 14.15 / 16.76 / 16.20 / 23.62. The run is flat on IMUPoser from epoch 9 to 20 although its DIP validation loss kept falling (0.0303 → 0.0290), so it is not extended (99 min/epoch). Across today's runs, DIP validation loss and DIP test improve with RoMo while IMUPoser does not. GPU5 now runs `ctrl_l60t_fig3_s4` (control seed 4, `KEEP_EPOCHS` every 5). Note for seed selection: the four finished control runs rank identically on sel and test8 (13.04/14.40, 13.12/14.77, 13.89/15.66, 14.20/17.12).

**Addendum (2026-11-26, 18:15 ET) — like-for-like verdict: control from scratch beats RoMo → control by ~1° once both are averaged the same way.** `ctrl_l60t_fig3_s1` (control, seed 1, fig3 RTX 2080 Ti, real weights every 5 epochs) against `romo_ctrl_l60` (same machine, seed and settings, started from RoMo15); sel / test8 / all / dip_test:

| variant | control from scratch | RoMo15 → control |
|---|---|---|
| standing rule (snap 10/20/30 + top-3) | **12.87 / 15.01 / 14.55** | 14.02 / 16.63 / 16.07 |
| traj 15–60 | 13.03 / 15.37 / 14.86 / 24.10 | 14.01 / 16.39 / 15.88 / 23.46 |
| top-3 + traj 15–60 | 13.08 / 15.31 / 14.83 / 23.93 | 13.91 / 16.26 / 15.75 / 23.27 |
| traj 30–60 | 13.52 / 15.94 / 15.42 / 23.90 | 14.13 / 16.65 / 16.11 / 23.53 |
| traj 45–60 | 13.97 / 16.44 / 15.91 / 23.98 | 14.23 / 16.73 / 16.19 / 23.36 |
| top-3 | 14.07 / 16.27 / 15.80 / 23.55 | 14.00 / 16.66 / 16.09 / 22.79 |
| best single | 14.25 / 16.53 / 16.04 | 14.23 / 16.84 / 16.28 |
| epoch 60 single | 15.26 / 18.20 / 17.57 / 24.73 | 14.56 / 17.21 / 16.64 / 23.50 |

- The RoMo start gives better **single** weights (≈1° at epoch 60) and a small DIP edge, but its trajectory is short (the model barely moves after the first epochs), so averaging adds ≈0.3°; control's long trajectory gains 1.5°+ from averaging and ends ≈1° ahead on test8.
- For control, the earlier the averaged span starts, the better (45–60: 16.44; 30–60: 15.94; 15–60: 15.37; standing rule reaching back to epoch 8: 15.01). Spans from epoch 5 / 10 are being scored; rule to be chosen on sel across several control runs (`ctrl_l60t_local_s1`, `ctrl_l60t_fig3_s2`, `ctrl_l60t_fig3_s4` in progress).
- Control band on test8 is now 14.40 / 14.77 / 15.01 / 15.66 / 17.12. This run has the best sel of any single L60 model (12.87 vs 13.04 for H5's member) but a worse test8 (15.01 vs 14.40).

**Addendum (2026-11-26, 18:20 ET) — averaging-span sweep on the control reference: the standing rule stays best.** `ctrl_l60t_fig3_s1`, sel / test8 / all / dip_test: standing rule **12.87 / 15.01 / 14.55**; traj 10–60 12.89 / 15.20 / 14.70 / 24.44; traj 10–60 every 10 12.93 / 15.13 / 14.66 / 24.59; standing + traj 15–60 12.94 / 15.12 / 14.65 / 24.38; top-3 + traj 5–60 13.03 / 15.09 / 14.65 / 24.61; traj 5–60 13.09 / 15.33 / 14.85 / 25.03; traj 5–30 (early only) 14.46 / 17.07 / 16.51 / 26.88. Every wide span plateaus at ≈12.9–13.1 sel / 15.0–15.4 test8, so dense real-weight saving is not a new lever on this run. H5 members were copied to fig3 (`$OUT_DIR/h5/`) with `tools/fold_h5.sh` so ensemble folds can run there.

**Addendum (2026-11-26, 18:55 ET) — `romo_ctrl_l60_s3` done: no gain; new control run folded into H5: tie.**

- `romo_ctrl_l60_s3` (seed 3, real weights from epoch 20), sel / test8 / all / dip_test: top-3 (the sel-chosen variant) **13.64 / 16.47 / 15.86** / 23.16; top-3 + traj 20–60 13.74 / 16.17 / 15.65 / 23.23; traj 20–60 14.00 / 16.29 / 15.80 / 23.37; standing rule 13.78 / 16.47 / 15.90; best single 14.45 / 16.73 / 16.24; epoch 60 single 14.64 / 16.98 / 16.48 / 23.93. All four RoMo → control runs land at 16.2–16.5 on test8 (low spread), against 14.40–17.12 for control (median 15.01).
- `ctrl_l60t_fig3_s1` (best sel of any single L60, 12.87) folded into H5 on fig3 (H5 baseline reproduces 12.29 on sel there). sel: +1 12.24, +0.5 12.26, +0.25 12.27, split L60 vote 12.23, **replace L60 12.19**. The sel-best scores **13.88 on test8 and 13.52 on all** against 13.83 / 13.50 (MPVPE 8.00 / 7.90 cm against 8.11 / 8.04): a tie on SIP, so the headline configuration is unchanged.


## 22. Physics-tracked virtual IMU — re-performing RoMo with a pretrained physics tracker (PHC+), ground-truth check on real IMU (2026-11-26)

**Idea (user).** Train RL controllers that track each RoMo clip in a physics simulator and distill from them: a simulated body must balance and step with contact forces, so its motion (and the IMU derived from it) is physically valid. A pretrained general tracker gives the same thing without per-clip training: **PHC+** (`ZhengyiLuo/PHC`, Isaac Gym Preview 4; `phc_comp_3` = rotation + keypoint model, `phc_comp_kp_2` = keypoint model "for video"). Setup on fig3 under `/mnt/mx500-2/vimal_imuposer/physimu` (see `scripts/1. Preprocessing/physimu/README.md`); a recorder patch stores every body's position + rotation after each physics step (60 Hz); the rollout is converted back to SMPL pose + translation (FK of our skeleton reproduces the simulated bodies to 0.1 mm) and pushed through the unchanged `synthesize_sequences` + `amass_dir_to_25fps`.

**One RoMo clip** (`0HQm9g765bxSSvveXBK2j_segment_3`, "man walks and gestures", 8.7 s): both models hold it to the end (global MPJPE 34 mm `phc_comp_3`, 38 mm `phc_comp_kp_2`; 23 mm on PHC's own sample). Kinematic → physics, 25 fps training format: wrist |acc| median 2.30 → 2.64 / 2.82 m/s², wrist angular acceleration 1028 → 1114 / 1355 °/s², thigh |acc| 0.96 → 1.17 / 1.21, share of power above 6 Hz at the wrist 0.041 → 0.015 / 0.024 and at the thigh 0.027 → 0.048 / 0.059. More energetic, more footstep content, less wrist jitter — but RoMo has no real IMU, so this cannot separate realism from tracker wobble.

**Ground truth: TotalCapture `s1_walking1`** (61 s, AMASS mocap with translation + REAL Xsens IMU from the DIP release; TransPose sensor layout). Acceleration RMSE in m/s² / correlation against the real sensor at 25 fps:

| input | source | l forearm | r forearm | l shank | r shank | head | pelvis |
|---|---|---|---|---|---|---|---|
| clean mocap | kinematic (ours) | 1.03 / 0.97 | 1.24 / 0.96 | 1.65 / 0.94 | 3.08 / 0.81 | 0.63 / 0.94 | 0.76 / 0.94 |
| clean mocap | PHC+ `phc_comp_3` | 1.78 / 0.92 | 1.66 / 0.93 | 2.24 / 0.88 | 3.09 / 0.81 | 1.27 / 0.81 | 1.12 / 0.90 |
| clean mocap | PHC+ `phc_comp_kp_2` | 2.55 / 0.87 | 2.26 / 0.88 | 2.46 / 0.86 | 3.21 / 0.80 | 1.91 / 0.64 | 1.36 / 0.85 |
| clean mocap | PHC+ `phc_comp_3` + 8 Hz | 1.67 / 0.93 | 1.57 / 0.94 | 2.02 / 0.90 | 2.96 / 0.83 | 1.21 / 0.83 | 0.97 / 0.92 |
| clean mocap | ProtoMotions v3.1 SMPL + 8 Hz | 1.47 / 0.94 | 1.43 / 0.94 | 1.97 / 0.91 | 3.17 / 0.80 | 1.52 / 0.72 | 1.13 / 0.86 |
| RoMo-like | kinematic (ours) | 2.19 / 0.84 | 2.22 / 0.83 | 2.86 / 0.82 | 3.74 / 0.74 | 1.75 / 0.51 | 1.80 / 0.59 |
| RoMo-like | kinematic + Savitzky–Golay | 2.00 / 0.88 | 1.98 / 0.89 | 2.75 / 0.85 | 3.63 / 0.78 | 1.29 / 0.73 | 1.75 / 0.64 |
| RoMo-like | PHC+ `phc_comp_3` | 2.83 / 0.72 | 2.88 / 0.69 | 3.81 / 0.63 | 4.26 / 0.62 | 1.99 / 0.51 | 2.12 / 0.51 |
| RoMo-like | PHC+ `phc_comp_3` + 8 Hz | 2.56 / 0.76 | 2.64 / 0.74 | 3.26 / 0.71 | 3.79 / 0.70 | 1.75 / 0.57 | 1.79 / 0.61 |
| RoMo-like | PHC+ `phc_comp_3` + 5 Hz | — | 2.54 / 0.76 | — | 3.71 / 0.72 | — | 1.71 / 0.65 |
| RoMo-like | ProtoMotions v3.1 SMPL + 8 Hz | 3.13 / 0.67 | 3.50 / 0.60 | 4.18 / 0.59 | 5.14 / 0.47 | 3.18 / 0.34 | 2.66 / 0.30 |

"RoMo-like" = the same clip degraded to RoMo's two measured signatures (§18): a 1 Hz zero-phase low-pass (wrist angular acceleration 58 % of clean; target 57 %) plus 0.1° / 0.5 mm per-frame jitter (wrist power above 6 Hz 0.060; target 0.066). I.e. RoMo behaves like real motion with everything above ~1 Hz removed.

**Reading.**
- **A tracker adds its own error.** On clean mocap the physics rollout (20 mm tracking error) is further from the real sensor than plain kinematics at every sensor, and overshoots magnitude (forearm |acc| median 3.96 vs 3.51 real, kinematic 3.75).
- **It restores strength, not truth.** On RoMo-like input the kinematic signal is 25–50 % too weak (pelvis median 0.99 vs 1.99 real; shank p95 4.7 vs 9.8); physics brings it back (pelvis 1.70, shank p95 7.8) because the body must really step and balance, but correlation with the real sensor drops (forearm 0.83 → 0.70): the restored content is plausible, not recovered. Dynamics the video estimate never had cannot come back.
- **Controller wobble is the main artifact**, and a light low-pass removes it: unfiltered rollouts carry 9–14 % of their 25 fps power above 6 Hz (real < 4 %); 8 Hz brings that to 2–5 % and makes physics level with kinematics at shank / pelvis (still behind at the forearm) while keeping the stronger magnitudes.
- **PHC+ beats ProtoMotions on noisy input.** ProtoMotions' SMPL tracker (v3.1, trained in Isaac Lab, run here in Isaac Gym) is level on clean mocap but chases the jitter on RoMo-like input (10–19 % of power above 6 Hz even after 8 Hz filtering; pelvis correlation 0.30). Its MaskedMimic model is untested.
- **Per-clip fidelity is not the criterion for training data**: each rollout is a self-consistent (IMU, pose) pair of a physically valid motion. Whether that helps the pose model needs a training A/B.

**Batch pipeline** (`scripts/1. Preprocessing/romophys_convert.py`, `physimu/romophys_worker.sh`): RoMo parquet shard → PHC motion pickle (the clips the kinematic converter kept) → `phc_comp_3` with 1,024 envs → clips the tracker lost (> 0.5 m) or tracked worse than 100 mm are dropped → 8 Hz low-pass → our IMU pipeline → `ROMOPHYS_<split>_<idx>` shards (+ unfiltered 60 fps motion in `romophys_raw/`). Shard `train_00007`: 2.28 h in 347 s on a GTX 1080 (**24× real time**; ≈ 7 min per shard end to end); tracker success **75.5 %** (1,214 / 1,607; loss by category: Repair 50 %, Maintenance 40 %, Fitness 38 %, Daily Life 31 %, Sport 28 %, Gestures 24 %, Communication 17 %, Dance 6 %); tracking error of the successes: median 44 mm, p90 136 mm. Same clips, kinematic → physics (8 Hz): wrist |acc| median 0.88 → 1.08, wrist angular acceleration 643 → 795 °/s², thigh |acc| p95 2.39 → 3.13, head power above 6 Hz 0.120 → 0.031. The real watch signal sits at 2.95 m/s² and 1,079 °/s², so most of RoMo's gap is content, not physics.

**Status.** Full run over all 359 RoMo shards started 2026-11-26 20:05 ET on fig3 GPUs 1 and 5 (the two extra control seeds `ctrl_l60t_fig3_s2` / `_s4` were stopped for it); GPUs 2–4 join as their runs end. Next: S20 screen `control + ROMOPHYS_` against `control +` the same clips from kinematic RoMo (references: control 17.42, control + all RoMo 18.13, control + DIP-like RoMo 17.41).

**EveryWear / Ego-Elec** (arXiv 2512.21209; phone + watch + earbuds + camera glasses, 9 h, 56 daily activities, mocap ground truth) would be real-sensor data in exactly our device set, but as of 2026-11-26 the dataset is not released (project page has no link; the GitHub README lists "Release dataset" as an open to-do).

**Addendum (2026-11-26, 20:35 ET) — PRISM (GRIP, CVPR 2026) downloaded; real Apple Watch vs mocap-derived signals.** Raw `PRISM.zip` (3.7 GB) and `prism_preprocessed.zip` (4.8 GB) are on fig3 under `/mnt/mx500-2/vimal_imuposer/datasets/` (`PRISM/data/PRISM/<subj>/<take>.pkl`, `GRIP/data/preprocessed/`), with both repos and GRIP's pretrained models. 150 takes, 6 subjects, 100 fps, ≈3.5 h (walking 23 takes, stepping 18, jogging 15, balancing 14, sitting 13, sports 20, ...): SMPL pose + betas + translation, real IMU at 8 sites (wrists = Apple Watch; head, pelvis, knees, feet), pressure insoles, Aria SLAM head trajectory. No thigh / pocket sensor.

`physimu/prism_probe.py` — the dataset's own mocap-derived sensor signal (`imu_gt`) against the real sensor (`imu`, filtered, world frame), frames with synthesized watch data excluded, at our 25 fps format:

| site | takes | acc corr | acc RMSE (m/s²) | \|acc\| median real / mocap | orientation offset (°) |
|---|---|---|---|---|---|
| L wrist (Apple Watch) | 125 | 0.972 | 1.23 | 4.02 / 4.09 | 19.6 |
| R wrist (Apple Watch) | 57 | 0.959 | 1.79 | 3.70 / 3.85 | 21.9 |
| head | 150 | 0.986 | 0.38 | 1.64 / 1.63 | 12.0 |
| pelvis | 150 | 0.989 | 0.35 | 1.64 / 1.58 | 11.8 |
| knees | 150 | 0.97 | 0.78–0.84 | 2.4 / 2.3 | 25–37 |
| feet | 150 | 0.87–0.88 | 2.1–2.6 | 2.6 / 2.5 | 26 |

With good mocap, kinematic acceleration already matches a real Apple Watch (corr 0.96–0.97, the same as Xsens on TotalCapture); only the feet, where ground impacts dominate, are clearly worse. This agrees with the TotalCapture check: the virtual-IMU step is not the weak link at the wrist — RoMo's problem is the motion estimate. The real orientations carry a 12–37° constant mounting offset to the bone frames, so using PRISM as real-sensor training or test data needs a per-take orientation calibration, and the pocket sensor would have to stay virtual.

**Addendum (2026-11-26, 21:35 ET) — `romo_ctrl_l60_s2` done: no gain; the RoMo → control series is complete.** Seed 2, sel / test8 / all / dip_test: top-3 (the sel-chosen variant) **13.12 / 16.04 / 15.41** / 22.78; top-3 + traj 15–60 13.42 / 15.82 / 15.31 / 23.14; traj 15–60 13.64 / 15.86 / 15.38 / 23.17; standing rule 13.21 / 15.96 / 15.37; best single 13.45 / 16.30 / 15.69; epoch 60 single 14.25 / 16.53 / 16.04 / 23.21. All five RoMo → control runs: test8 16.34, 16.26, 16.27, 16.47, 16.04 (mean 16.28, spread 0.4); five control runs: 14.40, 14.77, 15.01, 15.66, 17.12 (mean 15.39, median 15.01). A RoMo start costs ≈0.9° on test8 on average and makes runs much more alike. Queued on the local GPU: `ctrl_l60_half_s1` (control on a fixed half of every dataset, same optimizer steps) as a direct test of whether the L model is limited by the amount of motion data.

**Addendum (2026-11-26, 22:20 ET) — `ctrl_l60t_local_s1` (control, local, real weights every 5 epochs): averaging sweep confirmed, and one seed varies by ~1.5°.** sel / test8 / all / dip_test: standing rule **14.17 / 15.85 / 15.49**; top-3 + traj 15–60 13.98 / 15.89 / 15.48 / 23.87; traj 15–60 14.02 / 15.96 / 15.54 / 24.12; traj 10–60 14.10 / 15.82 / 15.45 / 24.33; top-3 14.17 / 16.32 / 15.86 / 23.42; best single 14.09 / 16.23 / 15.77; epoch 60 single 14.33 / 17.11 / 16.52 / 23.74. Every wide variant is within 0.15° on test8, as on `ctrl_l60t_fig3_s1`: dense real-weight averaging is not a lever. This run shares machine and seed with H5's L60 member (13.04 / 14.40 / 14.11), so run-to-run nondeterminism alone is ≈1.5° on test8. Control band (standing rule, six runs): 14.40, 14.77, 15.01, 15.66, 15.85, 17.12 (mean 15.47) against 16.28 for the five RoMo → control runs. `ctrl_l60_half_s1` (half the control data, 133.9 h, same steps) started 22:00 ET on the local GPU.

**Addendum (2026-11-27, 02:27 ET) — RoMo → Nymeria alone: a small gain over Nymeria alone, both far behind control.** `romo_nym_l60` (RoMo15 weights → Nymeria only, L60, seed 1) against `nym_l60_fig3` (Nymeria only from scratch), standing rule, sel / test8 / all: **19.13 / 25.99 / 24.52** against **20.43 / 26.79 / 25.43** (−1.30 / −0.80 / −0.91); best single checkpoints 19.26 / 26.07 / 24.61 against 19.96 / 26.88 / 25.40. One run each, so the difference sits inside the ≈1.5° single-run variation measured on control, but it is the only RoMo comparison that leans positive: a RoMo start adds something when stage 2 is one narrow dataset and nothing once the 267 h control mix is used (control ≈15.5 on test8, ≈10° ahead of both). No effect on the headline.

## 23. Mounting offsets in the real test data (2026-11-27) — a 1.8–2.0° headroom the models are not trained for

**How it was found.** PRISM (§22 addendum) was converted to our format (`scripts/1. Preprocessing/prism_convert.py`: real Apple Watch wrists where the take has them, pocket and head virtual, plus an all-virtual twin `PRISMV_00000`; eval files `prism_real*.pt` / `prism_virtual*.pt`). Its real watch orientation needs TWO constant rotations per take against the forearm bone, `bone(t) ≈ R_w · raw(t) · R_m` (sensor-side mount offset `R_m`, world-side tilt `R_w` ≈ 11°): residual 12.1° with `R_m` only → 5.4° with both, stable across halves of a take (5.9°), and `R_w` fitted on orientation alone halves the acceleration error (RMSE 1.46 → 0.74 m/s², corr 0.97 → 0.99). Converted set: 150 takes / 3.74 h, real left watch 118 takes (2.83 h), real right watch 52 (1.04 h), both 47 (0.94 h); residual 6.3° / 6.8°, acc corr 0.992 / 0.993.

**H5 on PRISM, zero-shot (never trained on), lw_rw_rp, H eval config.** 47 both-watch takes: real **11.19** vs virtual **10.76** (L60 alone 12.52 vs 12.20); all 150 takes: 10.98 vs 10.71 (L60 12.06 vs 11.85). Calibrated real watch signals cost 0.3–0.4°, and the ensemble is ≈3° better than on our report split (13.83) — which sent the same measurement to our own test data.

**Measurement on the IMUPoser recordings** (`scripts/3. Evaluation/mount_diag.py`; orientation gap between stored real sensor orientation and the ground-truth bone, time-weighted mean, °):

| model of the gap | sel lw | rw | rp | test8 lw | rw | rp |
|---|---|---|---|---|---|---|
| M1 one world rotation per recording, sensors bone-aligned (= the training convention) | 23.5 | 25.4 | 17.6 | 25.4 | 30.3 | 15.8 |
| M2 + one constant mount offset per sensor and recording | 7.4 | 7.5 | 5.1 | 9.7 | 9.5 | 6.5 |
| M4 + own world rotation per sensor | 6.3 | 6.3 | 4.4 | 8.6 | 8.2 | 6.0 |
| M3 world-side constant per sensor, no mount offset | 10.5 | 13.7 | 6.2 | 15.1 | 18.0 | 7.3 |
| mount offset size, median / p90 | 22.7 / 36.0 | 22.2 / 36.9 | 16.8 / 39.9 | 20.6 / 42.2 | 24.3 / 47.1 | 15.4 / 30.1 |

Per participant the mean offset is consistent (e.g. P3 lw 39°, P6 rw 48°, P7 lw 6°) with a 10–15° spread between recordings; at the wrists it is mostly about the forearm axis (watch rotated around the wrist). **Fit caveat (cost me an hour of wrong numbers):** alternating least squares for the two-sided fit started from the identity gets stuck in local minima on rich motion (it gave 24–28° "residuals" and a false "worse when the arms move" pattern). `mount_diag.py` starts from the closed-form world rotation given by RELATIVE rotations (`bone_t bone_sᵀ = R_w raw_t raw_sᵀ R_wᵀ`) plus the identity and the three 180° flips, and keeps the best.

**Headroom (uses ground truth: a ceiling, not a result).** `*_mountfix.pt` = `raw_c · R_m,c` (M2 constants), `*_oracleori.pt` = ground-truth bone orientation in the stored world frame; acceleration untouched.

| orientation input | H5 sel | H5 test8 | L60 sel | L60 test8 |
|---|---|---|---|---|
| as recorded | 12.29 | 13.83 | 13.04 | 14.40 |
| mount offsets removed (GT-fitted constants) | 11.29 | **11.99** | 11.43 | 12.40 |
| GT bone orientation | 10.57 | 10.84 | 10.72 | 11.24 |

**Reproduced on clean synthetic data** (L60, PRISM virtual, 47 takes, clean 12.20; `mount_side.py`): measured-distribution offsets injected on the mount side 15.56, the same rotations on the world side 15.41; isotropic 20° mount side 14.56, world side 14.49. The damage depends on the size, not the side. → a test bed with known offsets.

**Why the recipe misses it.** `AUG_CALIB_RAD=0.12217` rotates each sensor on the LEFT (world side) by σ = 7°/axis (median |offset| ≈ 11°); §16 only compared 7° with 10° of that form. The real error is ≈ twice that size and is better explained as a RIGHT-side sensor-to-bone rotation (M2 vs M3 above, clearest at the wrists).

**Without ground truth, first attempt** (`scripts/3. Evaluation/selfcal_eval.py`: fit the constant that maps each raw sensor onto the bone orientation the model itself predicts, re-run, repeat). L60 on sel: 13.04 → 12.58 → **12.52** → 12.58 → 12.67 over four rounds; the estimate stays ≈20° from the GT-fitted offset (it follows the mis-mounted input and drifts). Not enough; needs a model that does not follow the offset.

**Also measured** (`sync_diag.py`): the IMU streams lead the ground-truth pose by 1 frame at the median (p10–p90: −4 to +1 frames; angular-speed correlation 0.78 → 0.92 at the best lag). Correcting it changes the orientation gap by < 1°; not pursued.

**Now running / queued (fig3).** New augmentation `AUG_MOUNT_RAD` (per-axis σ of a right-side rotation, constant per window; `AUG_MOUNT_RAD_SLOTS` per-slot override; sized from sel only: 0.25 rad wrists ≈ median 22°, 0.19 rad pocket ≈ 17°). `mount_s20` (S20, control, mount aug on top of the default recipe; GPU 2 since 04:04 ET, taken out of the PHC pool at a shard boundary), then after PHC `mountonly_s20` (same, `AUG_CALIB_RAD=0.03`) and `ctrl_s20_rep` (exact repeat of the 17.42 S20 control, for noise). Two uses: a better pose model directly, and a calibrator for H5 through `selfcal_eval.py --cal_members`. The PRISM training screens (control + PRISM real / all-virtual) are deferred: with calibrated watches real ≈ virtual to 0.4°, so little is expected from them.

**Addendum (2026-11-27, 05:40 ET) — GT-free self-calibration with the H5 ensemble: 12.29 / 13.83 / 13.50 → 11.87 / 12.67 / 12.50.** `selfcal_eval.py` with H5 both scoring and calibrating; per round `D_s = proj(Σ_t raw_s(t)ᵀ · predicted bone_s(t))` pooled over all recordings of a participant, then `ori_s ← raw_s · D_s`. No ground truth enters the method (the GT-fitted offsets are only printed next to the estimate). Settings chosen on sel: pool per participant, full step, 2 rounds — sel by round 12.29, 11.95, **11.87**, 11.88, 11.92, 11.95, 11.97, 11.98, 11.99; per-recording pooling 12.29, 11.86, 11.89, 12.03 (less stable); double step diverges (15.5 by round 3). Run once with those settings: **test8 13.83 → 13.03 → 12.67**, **all 13.50 → 12.80 → 12.50**. The estimate is still 15–19° from the GT-fitted offset, so ≈60 % of the GT-ceiling gain (11.99 on test8) is captured. It pools a participant's recordings (a session-level calibration), so it is an offline / per-wearer method, like the rest of the H evaluation.

`mount_s20` (S20 control + `AUG_MOUNT_RAD=0.25`, pocket 0.19), best checkpoint at the H eval config, against `ctrl_s20_fig3` scored the same way: sel 14.79 vs 14.78, test8 **17.43 vs 18.18**, all 16.87 vs 17.45 (the run's own default-eval whole-set number: 16.89 vs 17.42); dip_train val loss 0.0330 vs 0.0355. Clean synthetic (PRISM virtual, both-watch takes) 14.62 vs 14.41; with measured-size offsets injected 19.10 vs 19.88 — barely more robust. As a calibrator it is useless (L60 scored, mount_s20 calibrating: sel 13.04 → 12.75, estimates move 2–4° per round): under a zero-mean offset that cannot be resolved inside a window, the best prediction for the bone is the raw reading, so a mount-augmented pose model follows its input even more closely. Hence `scripts/2. Train/mountnet.py`: a direct offset regressor with a confidence output (features include acceleration and angular velocity in the sensor frame; Gaussian NLL; inverse-variance rotation averaging over a session), training as `mountnet_v1` (at step 2,000 on held-out PRISM virtual with ≈27° offsets: per-recording error lw 21.4°, rw 16.1°, rp 9.0°).

**Addendum (2026-11-27, 06:40 ET) — new headline with full metrics; PHC over RoMo complete.** H5 + self-calibration (pool per participant, 2 rounds; rerun saving the corrected files `imuposer_{sel,test8,all}_selfcal.pt`), sel / test8 / all: SIP **11.87 / 12.67 / 12.50**, mesh 7.08 / **7.40** / 7.33 cm, MPJRE 13.83 / 14.78 / 14.57, MPJPE 5.92 / 6.26 / 6.19 cm, MPJVE 17.87 / 22.05 / 21.15 cm/s, jitter 155 / 164 / 162 (before: SIP 12.29 / 13.83 / 13.50, report mesh 8.11). Sel variants not adopted: per-recording refinement after the two rounds (`--schedule part,part,rec@1` or `rec@3`) 11.84; wrists only 11.93; pocket only 12.18. Results row `ens_h5_selfcal_part2` (kind `zs_split`) now drives the page headline.

PHC: all 339 training + 20 test shards done at 06:35 ET, no failed shards; 391,507 of 657,266 clips kept (tracker did not lose the reference and mean tracking error ≤ 100 mm) = 556.6 h of `ROMOPHYS_*`; `build_physmatch_keep.py` wrote the clip-matched keep list for the kinematic twin (558.4 h). Started 06:35 ET on fig3: `physmix_romo_s20` (control+ROMOPHYS_, GPU 1), `kinmatch_romo_s20` (control+ROMO_ with `DATASET_KEEP`, GPU 5), `mountonly_s20` (GPU 3), `ctrl_s20_rep` (GPU 4).

**Addendum (2026-11-27, 07:40 ET) — half-data control, S20 screens, MountNet v1, per-participant ceiling.**
- `ctrl_l60_half_s1` (control L60 on a fixed half of every dataset, 133.9 h, same steps), standing rule sel / test8 / all: **13.16 / 15.35 / 14.88**; best single 14.55 / 16.77 / 16.29; on H5-self-calibrated inputs 12.36 / 13.75 / 13.45. Full-data control band on test8: 14.40–17.12 (mean 15.47). **Halving the data costs nothing measurable: the L model is not limited by the amount of control-type motion.**
- S20 screens (whole set, default eval): `mount_s20_hi` (0.40 / 0.30 rad) **18.88**, worse than control 17.42 and `mount_s20` 16.89; `ctrl_s20_rep` (exact repeat of the control) **17.13**, so one S20 run varies by ≈0.3. On H5-self-calibrated inputs (H eval config): `mount_s20` 13.14 / 15.37 / 14.89 vs `ctrl_s20_fig3` 12.87 / 15.34 / 14.81 — mount augmentation adds nothing once inputs are calibrated (no L60 retrain with it). The control S20 itself: 14.78 / 18.18 / 17.45 → 12.87 / 15.34 / 14.81 with calibration.
- `mountnet_v1` (3.3M params, 24k steps): synthetic val per-recording error 11.9° / 10.4° / 5.1° (lw / rw / rp, from 27–29°). Real sel, against GT-fitted per-recording offsets: per participant ×1 round 16.2 / 14.8 / 15.5, ×3 14.7 / 13.8 / 14.9; per recording 17.2 / 16.3 / 12.9. H5 on the corrected sel files: part×1 **11.81**, part×3 11.92, rec×3 12.24 (L60 12.30 / 12.43 / 12.55); H5 self-calibration on top of part×3: 12.03. Its participant-level estimate is within 4.3° of the H5 self-calibration estimate; averaging the two gives 11.84. Level with the headline method (11.87), not adopted.
- Diagnostic ceiling with ONE GT-fitted constant per participant (`mountfix_part.py`): H5 sel **11.74**, test8 **12.22**; per-recording offsets left after it average 11.2° (sel) / 12.0° (test8). So the GT-free method captures most of the participant-level part (sel 11.87 vs 11.74, test8 12.67 vs 12.22); the rest of the way to the per-recording ceiling (11.29 / 11.99) is recording-to-recording variation, which no current estimator resolves on real signals.
- Training: `mountnet_v2` (d 384, 6 layers, 60k steps; fig3 GPU 2) and `mountnet_v3` (v1 + slow orientation wobble 0.07 rad, accelerometer bias 0.3 m/s² and 3 % gain error; local GPU).

**Addendum (2026-11-27, 08:50 ET) — calibration follow-ups, all negative.** `mountnet_v3` (v1 + slow orientation wobble, accelerometer bias and gain error): no change (H5 on its corrected sel: 11.80 / 11.90 / 11.84 for part×1 / rec×1 / part×2; real-data estimate errors as v1). Writing the calibrated sensor orientations into the pose (`offline_fit.py --inject`) still hurts on self-calibrated sel: right thigh 11.87 → 12.54 (right-hip error 7.82° → 10.48°), all sensors 12.54, elbows only MPJRE +0.62. Per-recording GT-fitted offsets of P1–P2 show no drift through the session (adjacent recordings differ as much as any pair; leave-one-out from all others is as good as from neighbours), so neighbour pooling is not pursued. `mountonly_s20` (mount aug with world-side noise 0.03): 17.33 on the whole set at default eval, same as control (17.42 / 17.13). Local evaluation is set up (`/home/vimal/imuposer_data/tools_local/`, reproduces 11.87 on `imuposer_sel_selfcal.pt`), so fig3 GPU0 is no longer used for evals. Running: PRISM screens (`prism_real_s20`, `prism_virt_s20`, ×5 sampling weight) on fig3 GPUs 3 / 4; physics screens until ≈12:30 ET; `mountnet_v2`.

**Addendum (2026-11-27, 10:05 ET) — PRISM screens, calibration-noise screens, per-participant breakdown, extra member.**
- PRISM as training data, no measurable effect: whole set at default eval `prism_real_s20` 17.16, `prism_virt_s20` 17.45, control 17.42 / 17.13. H eval config sel / test8 / all, raw: 13.66 / 18.07 / 17.13 (real), 14.11 / 18.32 / 17.42 (virtual), 14.78 / 18.18 / 17.45 (control); self-calibrated: 12.14 / 15.57 / 14.84, 12.40 / 15.47 / 14.82, 12.87 / 15.34 / 14.81.
- Training calibration noise on self-calibrated inputs (S20): 0.06 → 13.20 / 15.30 / 14.85, 0.09 → 12.87 / 15.81 / 15.18, 0.122 (control) → 12.87 / 15.34 / 14.81. No reason to change it (0.17 still running).
- Self-calibration by participant (H5, raw → calibrated): P1 14.20 → 13.58, P2 9.89 → 9.73, P3 14.32 → 12.89, P4 13.50 → 12.73, P5 11.31 → 9.85, P6 17.75 → 15.28, P7 13.10 → 12.06, P8 13.01 → 12.66, P9 14.42 → 13.66, P10 12.89 → 12.01. All ten improve (−0.16 to −2.47, median −0.83).
- Sixth member on self-calibrated inputs: sel prefers H5 + `ctrl_l60_half_s1` (11.78 vs 11.87); run once: test8 12.67, all 12.48 — a tie, headline unchanged.

**Addendum (2026-11-27, 10:50 ET) — calibrate once, then use.** `selfcal_eval.py --calib_first K` (offsets from each participant's first K recordings in session order, applied to all; H5, whole set): K = 3 → 13.50 → 12.82 overall and **13.75 → 13.08 on the recordings not used for calibration**; K = 6 → 12.59 overall and **14.23 → 13.18 held-out**. (All recordings: 12.50.) The gain is a property of the wearing session and carries over to unseen recordings.

**Addendum (2026-11-27, 12:55 ET) — physics-tracked RoMo is worse training data; calibration-noise sweep closed; what the remaining orientation gap is made of.**
- **Physics RoMo A/B (the PHC request), S20, whole set at default eval:** `physmix_romo_s20` (control + 556.6 h `ROMOPHYS_*`) **18.49**; `kinmatch_romo_s20` (control + the same 391,507 clips of kinematic RoMo, 558.4 h) **17.20**; control 17.42 / 17.13; control + all RoMo 18.13. H eval config, sel / test8 / all:

| run | as recorded | self-calibrated inputs |
|---|---|---|
| control (`ctrl_s20_fig3`) | 14.78 / 18.18 / 17.45 | 12.87 / 15.34 / 14.81 |
| control + physics RoMo | 14.99 / 19.21 / 18.30 | 12.40 / 15.91 / 15.16 |
| control + the same clips, kinematic | 14.82 / 17.69 / 17.07 | 12.72 / 14.93 / 14.46 |

  Re-performing RoMo in the simulator costs ≈1.3° against the same clips left alone and ≈1° against no RoMo at all → `ROMOPHYS_*` is not used for training. Side result: the 60 % of RoMo that PHC+ can track is level with control (17.20) where all of RoMo cost +0.7 (18.13), so "the tracker can follow it" works as a quality filter; a second run of each arm is on fig3 (`kinmatch_romo_s20_s2`, `ctrl_s20_s2`) to see whether the −0.4 on test8 is more than run-to-run variation.
- `calib017_s20` (training calibration noise 0.17 rad/axis): default eval 17.97; H config raw 14.44 / 19.01 / 18.03, self-calibrated 12.53 / 16.09 / 15.32 — worse than 0.122 (12.87 / 15.34 / 14.81). Sweep closed: 0.06, 0.09, 0.17 are none better.
- **What the time-varying residual is** (`scripts/3. Evaluation/mount_twist.py`, sel, ground truth, after the M2 constants). RMS about the bone-frame x / y / z axes: lw 7.0 / 5.7 / 4.7°, rw 7.2 / 5.7 / 4.3°, rp 3.9 / 5.4 / 3.0°. It is FAST: total RMS angle 10.2° at the wrists, 8.9° left after removing a 5 s moving average and 6.9° after a 1 s one (pocket 7.3 / 5.6 / 4.2), so a constant-per-window training offset already covers the slow part and a slow-wobble augmentation has nothing to model. Twist: the wrist residual twist correlates with the ground-truth WRIST-joint twist (+0.40 left, +0.60 right; elbow twist −0.14 / +0.03), fit +0.25 / +0.39 × wrist twist (R² 0.21 / 0.38). M2 residual against "elbow + 0.5 × wrist twist" 7.40 → 7.05 (lw), 7.49 → 6.53 (rw); against the hand 11.7 / 10.6. So a watch follows about a third of the twist SMPL puts in the wrist joint — 5–13 % of the residual. New training option `AUG_WRIST_TWIST="lo,hi"` (per window and wrist, `ori ← ori · Rx(f · twist_x(wrist))`, f ~ U(lo, hi)); screens `wtwist_s20`, `wtwist_s20_s2` (0.1–0.6) running on fig3.
- **Label timing** (`sync_fix.py`, `post_shift.py`; diagnostic, uses the labels). The IMU streams lead the labels by a per-recording offset (sel: mean |offset| 1.5 frames; whole set: median −1, tails to −10 frames). H5 on sel with every sensor shifted by the recording's offset: self-calibrated **11.87 → 11.58**, as recorded 12.29 → 11.99; shifting each sensor by its own offset adds nothing (11.56 / 11.96), so the sensors are in sync with each other. On saved H5 predictions (no re-run): one global shift does not help (k = −1: 12.05, −0.5: 11.91, 0: 11.87, +0.5: 11.89); per-recording measured offset 11.57; best shift per recording by SIP itself 11.53 (correlation with the measured offset 0.95). Temporal smoothing of the predictions: nothing (σ = 1 frame 11.86, σ = 2 11.90). → ≈0.3° of the selection score is timing error between the labels and the sensors, which no model can remove; it is not applied to the headline.

**Addendum (2026-11-27, 13:12 ET) — NEW HEADLINE: H5 + MountNet v2 offset estimator = 11.79 / 12.38 / 12.25 (sel / test8 / all).** `mountnet_v2` (d 384, 6 layers, 10.9M params, 60k steps, synthetic data only; fig3 GPU 2) finished: synthetic val per-recording error 10.5 / 8.8 / 4.3° (lw / rw / rp; v1 11.9 / 10.4 / 5.1). Real sel, estimate vs GT-fitted per-recording offsets: per participant ×1 14.7 / 13.3 / 14.3 (v1 16.2 / 14.8 / 15.5), per recording ×1 16.8 / 14.6 / 12.0.

H5 on the corrected selection files (SIP / MPJRE / mesh cm): **part ×1 11.79 / 12.91 / 6.83**, part ×2 11.84 / 12.87 / 6.79, part ×3 11.86 / 12.88 / 6.79, rec ×1 11.84 / 13.05 / 6.88, rec ×2 11.90 / 13.08 / 6.83; self-calibration on top of part ×1: 11.88 → 11.96; self-calibration alone 11.87 / 13.83 / 7.08. So on sel the estimator has the lowest SIP by a small margin and clearly lower all-joint and mesh error (the same pattern was already in the v3 logs: 11.80 / 13.11 / 6.84, overlooked because only SIP was compared). Setting chosen on sel: per participant, one round. Run once on the report participants and the whole set (`scripts/2. Train/fig3/mn_report.sh`):

| H5 inputs | sel | test8 | all |
|---|---|---|---|
| as recorded | 12.29 | 13.83 | 13.50 |
| self-calibration (per participant, 2 rounds) | 11.87 | 12.67 | 12.50 |
| **MountNet v2 (per participant, 1 round)** | **11.79** | **12.38** | **12.25** |
| ceiling: GT constant per participant | 11.74 | 12.22 | – |
| ceiling: GT constant per recording | 11.29 | 11.99 | – |

Full metrics, MountNet v2 inputs: test8 SIP 12.38, MPJRE 14.08, MPJPE 6.12 cm, mesh 7.16 cm, MPJVE 21.84 cm/s, jitter 163; all 12.25 / 13.83 / 6.06 / 7.09 / 20.93 / 161; sel 11.79 / 12.91 / 5.85 / 6.83 / 17.62 / 154. L60 alone on the same inputs: 12.19 / 12.80 / 12.67 (self-calibrated: 12.45 / 13.09 / 12.95). Offset estimate vs GT fit on test8: 15.8 / 14.5 / 13.1 mean (from 23.7 / 28.2 / 18.4). Results row `ens_h5_mountnet_v2_part1` (kind `zs_split`) now drives the page headline. It is still a per-wearer offline calibration (three rotations per participant from all of their recordings, no labels).

Not adopted (sel only, never run on test8): hierarchical pooling (`mountnet.py apply --kappa`: recording's own weighted sum + κ × the participant's mean) — offset error 14.5 / 12.8 / 11.1 at κ = 3,3,0.3 and 14.7 / 12.9 / 11.4 at κ = 1 (pocket much better than per participant, 14.2), H5 11.76 and 11.71: under test, see next addendum; pooling the window estimates of v1 + v2 + v3 (offset error 15.3 / 13.8 / 14.8 per participant, no better than v2 alone).

Also: label timing on the report participants, from saved H5 predictions on self-calibrated inputs (`post_shift.py`): 12.67 → **12.22** with each recording's measured lag removed (oracle shift per recording 12.15; global shift −0.5: 12.61; smoothing −0.03). The lag is one constant per recording (first/second half correlate 0.78, no drift, no session pattern; sd ≈ 2 frames). Diagnostic, not applied. Second control at the H config (`ctrl_s20_rep`): raw 14.64 / 17.81 / 17.13, self-calibrated 12.94 / 14.98 / 14.55 — so the control band on self-calibrated test8 is 14.98–15.34 and `kinmatch_romo_s20` (14.93) is level with it, `physmix_romo_s20` (15.91) clearly worse.

Running: `mountnet_v4` (v2 + wrist sensors following U(0.1, 0.6) of the wrist joint's twist; fig3 GPU 2, ≈6 h), `wtwist_s20`, `wtwist_s20_s2`, `ctrl_s20_s2`, `kinmatch_romo_s20_s2` (fig3 GPUs 4, 5, 3, 1).

**Addendum (2026-11-27, 13:25 ET) — paired checks of the new headline; hierarchical pooling not adopted.** Per-recording SIP from saved H5 predictions (`save_h5_pred_local.sh`, `post_shift.py --by_participant`), paired bootstrap over recordings.
- Report participants (134 recordings): MountNet v2 vs self-calibration **−0.29** (85 / 49 recordings better / worse, 95 % interval −0.42 to −0.16); vs as recorded −1.45 (111 / 23; −1.78 to −1.14); self-calibration vs as recorded −1.16 (120 / 14).
- By participant, as recorded → self-calibrated → MountNet v2: P1 14.20 / 13.58 / 13.43, P2 9.89 / 9.73 / 9.73, P3 14.32 / 12.89 / 12.57, P4 13.50 / 12.73 / 12.27, P5 11.31 / 9.85 / 9.17, P6 17.75 / 15.28 / 14.56, P7 13.10 / 12.06 / 11.80, P8 13.01 / 12.66 / 12.90, P9 14.41 / 13.66 / 13.83, P10 12.89 / 12.01 / 11.69. All ten improve on the raw inputs; MountNet is ahead of self-calibration for 6 of the 8 report participants.
- Sel (33 recordings): hierarchical pooling κ = 1 vs per participant −0.08 (18 / 15; −0.26 to +0.09), κ = 0.3 −0.04, κ = 3,3,0.3 −0.03 → not distinguishable from chance, not adopted, never run on test8. For the record, self-calibration vs MountNet on sel is +0.09 (−0.13 to +0.32): the SIP difference on sel alone was not significant either; the choice of MountNet rested on its all-joint (12.91 vs 13.83) and mesh (6.83 vs 7.08 cm) advantage there, and the report split then confirmed it on every metric.
- Label-timing diagnostic with the headline inputs: report 12.38 → 11.92, whole set 12.25 → 11.82 (not applied). Locally re-applying MountNet v2 reproduces the fig3 whole-set score (12.25).
- Started: `mountnet_v5` (v2 with 10 s windows, `--window 250`; local GPU, fills its 12 GB, so evaluations run on fig3 meanwhile); queued on fig3 GPU 4: calibrate-once test with MountNet v2 (`fig3/mn_first.sh`, first 3 / 6 recordings per participant).

**Addendum (2026-11-27, 14:40 ET) — wrist-twist training not adopted; calibrate-once works better with MountNet; heading is the next test.**
- **Wrist-twist training** (`AUG_WRIST_TWIST=0.1,0.6`, S20, two seeds) against three controls (`ctrl_s20_fig3`, `ctrl_s20_rep`, new `ctrl_s20_s2`), H config, sel / test8 / all:

| run | raw | self-calibrated | default eval, all |
|---|---|---|---|
| `ctrl_s20_fig3` | 14.78 / 18.18 / 17.45 | 12.87 / 15.34 / 14.81 | 17.42 |
| `ctrl_s20_rep` | 14.64 / 17.81 / 17.13 | 12.94 / 14.98 / 14.55 | 17.13 |
| `ctrl_s20_s2` | 14.95 / 18.28 / 17.57 | 12.83 / 15.40 / 14.85 | 17.53 |
| `wtwist_s20` | 14.53 / 18.71 / 17.81 | 12.62 / 16.33 / 15.54 | 17.79 |
| `wtwist_s20_s2` | 14.55 / 18.11 / 17.35 | 12.56 / 15.35 / 14.75 | 17.32 |

  Both wrist-twist runs are below all three controls on sel (−0.29 calibrated, −0.25 raw) but not on test8 (+0.60 calibrated on average: one run 1° worse, one level). The effect was measured on the two selection participants and the gain stays with them → not adopted, no full-size run.
- **Calibrate once with MountNet v2** (`fig3/mn_first.sh`, `mountnet.py apply --calib_first K`; whole set, per participant, one round). Offsets from each participant's first 3 recordings, H5 on the other 137: 13.75 → **12.86** (self-calibration 13.08; MPJRE 16.29 → 14.85, mesh 7.92 → 7.34 cm). First 6, other 107: 14.23 → **12.81** (self-calibration 13.18). Whole set with those offsets: 12.61 (K = 3), 12.35 (K = 6), 12.25 (all recordings).
- **World frame of the sensors** (scratch check on sel, M2 fits with lw / rw / rp): the labels are z-up and the sensors y-up (the fitted world rotation is the 180° turn that swaps y and z; irrelevant to the root-relative metrics). On motion-rich recordings the sensors' vertical is within 1–3° of the labels' (walking 1.1 / 2.8, jogging 0.8 / 2.5; larger values on static recordings are fit ambiguity) → no tilt problem. Heading: in the sensor world the wearer faces +z in nearly every recording (first-frame facing yaw −31 … +14°), as in most training hours (BONES, BMLmovi face yaw ≈ 0; ACCAD ≈ ±180, BioMotionLab ≈ ±90), which is why the random-yaw augmentation hurt. No root translation is released with the recordings, so synthetic accelerations for them cannot be built.
- **Started:** heading sweep of H5 on the MountNet-corrected sel file (`scripts/3. Evaluation/yaw_tta.py`, `fig3/yaw_sweep.sh`; every sensor turned about the vertical by 0, ±10, ±20, ±30, ±45, 90, 180°, and the mean of the predictions over headings as test-time augmentation). First values: 0° 11.79, −10° 11.85, +10° 11.75.
- Still running: `mountnet_v4` (GPU 2), `mountnet_v6` (GPU 3, d 512 × 8, 25.6M params, 100k steps), `mountnet_v2_s2` (GPU 5, seed repeat), `kinmatch_romo_s20_s2` (GPU 1), `mountnet_v5` (local, 10 s windows). All estimators are scored on sel only.

**Addendum (2026-11-27, 14:45 ET) — where the remaining 12.38° is; per-wearer constant offsets (diagnostic, uses labels).** `scripts/3. Evaluation/pred_breakdown.py` on the saved H5 predictions for the headline inputs.
- **By joint (report):** L hip 9.4, R hip 10.0, L shoulder 15.6, R shoulder 14.5. Split into direction of the bone / twist about it: hips 8.5–8.8 / 3.1–3.8, shoulders 11.0–12.4 / 7.5–7.8 → mostly the direction of the upper arm, not twist.
- **By activity (report; share of frames, SIP):** walking 23.7 % 11.68; lower body 9.9 % 14.04; head movements 8.7 % 9.13; arm raises 6.9 % 11.53; jogging 5.8 % 12.93; arm swings 4.7 % 11.14; sitting 4.5 % 17.02; waving 4.2 % 11.92; arms crossing 4.0 % 11.09; basketball 3.6 % 15.00; jumping jacks 3.6 % 12.68; tennis 3.6 % 10.70; hopping 2.8 % 11.85; boxing 2.5 % 12.82; clapping 2.3 % 12.34; kicking 2.0 % 11.07; push-ups 1.8 % 20.43. In the standing arm activities the hips are at 6–8° and the shoulders at 14–19°.
- **Per-wearer constant offsets.** For each participant the predicted SIP orientations differ from the labelled ones by a constant bone-side rotation (P ≈ G·B) of 2–14° per joint; at the hips mostly a pelvis pitch common to both sides (about x: P1 +7 / +4, P2 +6 / +3, P3 −7 / −7, P9 −4 / −10, P10 +5 / +3), at the shoulders mostly about y (6–13°).

| SIP | sel | report | all |
|---|---|---|---|
| headline | 11.79 | 12.38 | 12.25 |
| each participant's own constants removed | 9.04 | 9.85 | 9.67 |
| … twist part of the constants only | 11.58 | 11.55 | – |
| label lag removed (per recording) | 11.48 | 11.92 | 11.82 |
| lag and own constants removed | 8.66 | 9.31 | 9.17 |
| later recordings: as is → constants from the participant's first 3 recordings | 12.02 → 10.67 | 12.52 → 11.07 | – |
| one constant for all report participants | 11.66 | 11.88 | – |
| constants fitted on the selection participants | 9.42 | 13.32 | – |

  So ≈ 2.5° of the 12.4° is a fixed offset between each wearer's labels and the model's output (it carries over between a wearer's recordings, not between wearers), plus ≈ 0.45° of label timing. None of it is visible without labels; the zero-shot headline stays 12.38. With GT mounting constants per participant the score is 12.22, so these offsets are not sensor mounting.
- Other scratch checks: no root translation in the release (synthetic accelerations cannot be built for these recordings); the sensors' vertical agrees with the labels' to 1–3° on motion-rich recordings.

**Addendum (2026-11-27, 15:05 ET) — heading: a real effect on sel, but only a constant shift that suits P1 / P2; not adopted.** `yaw_tta.py`, `fig3/yaw_sweep.sh`, `shift_kind.py`; H5 on the MountNet v2-corrected sel file, every sensor orientation and acceleration turned about the vertical.
- SIP by heading (°): −150 11.99, −120 12.06, −90 12.22, −60 12.03, −45 11.95, −30 11.92, −20 11.90, −10 11.85, **0 11.79**, +10 11.75, +20 11.76, +30 11.78, +45 11.76, +60 11.65, +75 11.51, **+90 11.48**, +105 11.57, +120 11.70, +135 11.81, +150 11.95, 180 12.24. A smooth curve, best near +90, worst near −90 and 180. +90 against 0, paired over recordings: −0.31, 16 / 17 better / worse, 95 % interval −0.74 to +0.11 (P1 −0.20, P2 −0.44; MPJRE 12.80 vs 12.91, mesh 6.71 vs 6.83 cm).
- Averaging the predictions over headings (test-time augmentation): {−10, 0, 10} 11.78, {0, 90, 180, −90} 11.77, six headings 60° apart 11.72 → nothing beyond what the single headings give.
- **What the +90 gain is** (`shift_kind.py`, sel only): the +90 predictions differ from the 0 ones by a constant ≈ 1° rotation at the hips (about x) and shoulders; applying ONLY that constant to the heading-0 predictions gives −0.45, i.e. more than the whole gain, and with each participant's own label offsets removed +90 is worse (9.04 → 9.19; −90: 9.33). P1 and P2 share the sign of their hip offsets (+7 / +6 about x) and the shift moves towards them; the report participants' offsets have mixed signs. So this is not better motion estimation → not adopted, never run on test8.
- Where the heading dependence comes from: the control data's facing direction is uniform overall (Nymeria, 225 h) but the AMASS sets have conventions — CMU and BioMotionLab face +90, KIT −90, BMLmovi and the small sets 0 — and the IMUPoser recordings face 0 (first-frame facing −31 … +14°).
- Averaging H5 predictions over the two calibrations (MountNet v2 and self-calibration): 11.77 vs 11.79 → nothing.
- **Acceleration scale.** Test-time sweep on the same file: accelerations × 0 17.89, × 0.5 14.08, × 0.75 12.54, × 1 11.79, × 1.25 **11.57**, × 1.5 11.58 (MPJRE 12.91 → 12.94 → 13.05, mesh 6.83 → 6.83 → 6.89); Gaussian low-pass σ 0.5 / 1 / 2 frames 11.77 / 11.78 / 12.02. Direct measurement (`acc_scale_diag.py`, validated on training files): on clean standing recordings the real wrist accelerations are 1.01–1.12 × the training-style synthetic ones (slope 0.98–1.09), so there is no scale deficit to correct. A finer sweep with saved predictions is running to see whether the × 1.25 gain is also a constant shift.
- Started: `mountnet_v7` (v2 configuration on control + RoMo, RoMo at 4× coarser window stride; fig3 GPU 4), sel-only evaluation armed.

**Addendum (2026-11-27, 15:25 ET) — acceleration scale: also a constant shift, not adopted.** Finer sweep with saved predictions (`fig3/save_h5_pred.sh`), H5 on the MountNet v2-corrected sel file: × 1.1 11.66, × 1.2 11.59, × 1.25 11.57, × 1.3 11.56, × 1.4 11.56, × 1.5 11.58, × 1.75 11.69, × 2 11.82 (MPJRE rises throughout: 12.91 → 12.94 at 1.25 → 13.29 at 2).
- × 1.25 against × 1, paired over recordings: −0.22, 20 / 13, 95 % interval −0.37 to −0.06 — but P1 −0.42 and P2 +0.03, left hip −0.46 and left shoulder −0.39 with the right side unchanged.
- `shift_kind.py`: the constant part alone is −0.49; with each participant's own label offsets removed the unscaled accelerations are best (× 0.75 9.14, **× 1 9.04**, × 1.1 9.13, × 1.25 9.32, × 1.5 9.71). That agrees with the direct measurement (real = 1.0–1.1 × synthetic). Not adopted, never run on test8.
- Rule from now on: a test-time setting chosen on sel has to survive `shift_kind.py` (own-constants-removed comparison) before it gets a test8 run.

**Addendum (2026-11-27, 15:50 ET) — hierarchical pooling re-opened with the offset-removed comparison; κ = 3 chosen on sel, one test8 run queued.** `shift_kind.py` now prints paired tests over recordings for raw SIP and for SIP with each participant's own constant label offsets removed. Against the headline (MountNet v2, per participant, sel):

| setting | raw SIP (paired) | own constants removed (paired) |
|---|---|---|
| self-calibration | 11.87 (+0.09, 13 / 20, −0.13 … +0.32) | 9.18 (+0.14, 11 / 22, +0.01 … +0.27) |
| heading +90° | 11.48 (−0.31, 16 / 17, −0.74 … +0.11) | 9.19 (+0.15, 12 / 21, −0.10 … +0.45) |
| accelerations × 1.25 | 11.57 (−0.22, 20 / 13, −0.37 … −0.06) | 9.32 (+0.28, 9 / 24, +0.16 … +0.41) |
| pooling κ = 0 (per recording) | 11.84 (+0.05) | 8.94 (−0.10, 17 / 16, n.s.) |
| κ = 0.3 | 11.74 (−0.04) | 8.82 (−0.22, 18 / 15, −0.54 … +0.07) |
| κ = 1 | 11.71 (−0.08, 18 / 15, −0.26 … +0.09) | 8.77 (−0.27, 23 / 10, −0.55 … −0.03) |
| **κ = 3** | **11.70** (−0.08, 20 / 13, −0.22 … +0.04) | 8.81 (−0.23, 24 / 9, −0.44 … −0.05) |
| κ = 10 | 11.73 (−0.05, 22 / 11, −0.13 … +0.02) | 8.91 (−0.13, 25 / 8, −0.24 … −0.03) |

- The offset-removed comparison would have made this morning's call (MountNet over self-calibration) correctly, and on the report participants the same comparison gives −0.13 (86 / 48, −0.21 … −0.05) next to the raw −0.29.
- Pooling strength has an interior optimum at κ = 1–3 on every measure (MPJRE 12.85–12.86 vs 12.91, mesh 6.81 vs 6.83 cm). Per-sensor settings add nothing (8.78–8.81). κ = 3 chosen (lowest raw SIP and MPJRE of the scalar sweep; offset-removed gain excludes zero). Running once on test8 / all (`fig3/kappa_sweep.sh mountnet_v2 4 imuposer_test8 "3"`).

**Addendum (2026-11-27, 16:12 ET) — hierarchical pooling κ = 3 on the report participants: a tie, headline unchanged.** `fig3/k3_report.sh` (one run): test8 SIP **12.36** / MPJRE 14.04 / MPJPE 6.12 cm / mesh 7.18 cm / MPJVE 21.82 / jitter 162, against the headline's 12.38 / 14.08 / 6.12 / 7.16 / 21.84 / 163; whole set 12.22 / 13.79 / 6.06 / 7.10 against 12.25 / 13.83 / 6.06 / 7.09.
- Paired on the report participants (`shift_kind.py --parts 3-10`): raw −0.020, 78 / 56 recordings, 95 % interval −0.111 to +0.061; own constants removed −0.057, 85 / 49, −0.131 to +0.014. By participant: P3 −0.10, P4 +0.03, P5 −0.24, P6 −0.05, P7 +0.04, P8 +0.03, P9 +0.09, P10 +0.03.
- So the sel gain (−0.08 raw, −0.23 offset-removed) was mostly P1's (−0.37; P2 −0.05) and did not carry over. The headline keeps per-participant pooling (12.38 / 12.25). The offset-removed comparison is a useful filter against constant-shift artefacts (heading, acceleration scale) but with two selection wearers it still over-reads a gain that sits in one of them.
- Sel ceilings in the offset-removed measure: as recorded 9.29, headline 9.04, GT constant per participant 9.20, GT constant per recording 8.58, GT bone orientation 7.53. The estimator's per-participant offsets are already better than the GT-fitted per-participant constants on that measure; only per-recording accuracy (8.58) and the time-varying part (7.53) are left.

**Addendum (2026-11-27, 20:18 ET) — Embody 3D arrives; BONES-SEED descriptions audited (it was never a fair test).**
- **Embody 3D** (Meta, github.com/facebookresearch/embody-3d; SMPL-X, 30 fps, multi-camera tracking, 439 participants). Downloaded on fig3 (7 motion archives, 199 GB, + 2 text archives; links in a private file, not in the repo), converted with `scripts/1. Preprocessing/embody_convert.py` → 170 shards, **497.5 h**, 98.6–99.7 % of frames kept (DYADIC 50.8, LOCOMOTION 20.8, SCENARIOS 49.1, CHARADES 87.8, HANDS 110.9, MULTIPERSON 132.2, DAYLIFE 45.9 h). Released frame is already y-up, metres; frames flagged `missing` are dropped; unflagged glitches are cut ±1 s around any synthesized sensor acceleration above 120 m/s² (dropping whole sequences, as for RoMo's 4 s clips, lost 10–25 % here).
- **Probe** (`embody_probe.py`, 10 s windows, wrist sensor unless noted):

| source | median acc (m/s²) | still frames | high-freq share of acc | median thigh acc | frames > 30 m/s² | wrist-joint articulation |
|---|---|---|---|---|---|---|
| AMASS sample | 2.02 | 19 % | 0.05 | 0.78 | 0.76 % | 7.7° |
| Nymeria | 1.34 | 19 % | 0.14 | 0.68 | 0.56 % | 6.2° |
| RoMo (video) | 0.79 | 39 % | 0.14 | 0.33 | 0.00 % | 6.1° |
| Embody 3D, all | 0.62 | 45 % | 0.11 | 0.20 | 0.02 % | 8.8° |
| Embody locomotion | 3.06 | 2 % | 0.06 | 1.76 | 0.01 % | 7.6° |
| real IMUPoser recordings | 2.36 | 20 % | 0.20 | 0.71 | 2.01 % | 6.5° (labels) |
| real DIP-IMU | 2.05 | 21 % | 0.02 | 0.34 | 0.48 % | 4.0° (labels) |

  Tracking is as clean as optical mocap when people move and the wrists articulate; the content is mostly standing / sitting conversation (multi-person 60 % still, hand interactions with almost no leg motion). Screens: `embody_s20`, `embody_s20_s2` (`control+EMBODY_`, fig3 GPUs 4 / 5), queued `embody_active_s20` (`control+EMBODY_LOCOMOTION_,EMBODY_CHARADES_`, GPU 1).
- **BONES-SEED descriptions** (`seed_metadata_v004.parquet`; the converter never used them and the converted files keep no clip names). 144.2 h of originals: Locomotion package 75.3 h (start / stop / turn sets in eight directions, with injured and crutch variants), Communication 16.6, Interactions 15.5, Dances 10.9, Gaming 10.8, Everyday 8.7, Sport 3.9. By description keywords: plain walk / jog / run 30.4 h (21 %), carrying crates and boxes 20.5, dancing 19.6, injured / limping / drunk 14.1, jump / climb 13.6, crouch / crawl / lying 8.4. "Baseline" is 20.2 h of 13 routines repeated across actors. Median clip 5.7 s; 43 % of converted sequences (21 % of frames) are shorter than the 125-frame window. → game-animation capture. The earlier "BONES-SEED does not help" screens tested the whole unfiltered set and say little about natural clean mocap. **Owed:** re-convert with clip names kept and screen a description-picked subset.
- Rule adopted: read a dataset's descriptions and content mix, and keep clip names in the converted files, before judging it by a training A/B.

**Addendum (2026-11-27, 21:00 ET) — wrist-twist estimator no better; second filtered-RoMo screen level with control; three estimator runs stopped.**
- `mountnet_v4` (v2 + watches following U(0.1, 0.6) of the wrist joint's twist): synthetic val per-recording error 11.1 / 9.0 / 4.1 (v2 10.5 / 8.8 / 4.3); real sel, estimate vs GT fit, part ×1 14.6 / 13.3 / 14.5 (v2 14.7 / 13.3 / 14.3); H5 on corrected sel 11.82 / 12.98 / 6.82 (v2 11.79 / 12.91 / 6.83), rec ×1 11.97; self-calibration on top 11.98. Not adopted, never run on test8.
- `kinmatch_romo_s20_s2` (control + the 391,507 PHC-trackable RoMo clips, kinematic, seed 2): default eval 17.31; H config raw 14.65 / 17.94 / 17.23, self-calibrated 12.61 / 15.19 / 14.63. With the first run (17.20; 12.72 / 14.93 / 14.46) against three controls (17.42 / 17.13 / 17.53; 12.87 / 15.34, 12.94 / 14.98, 12.83 / 15.40): ≈ 0.2 better on average, inside the spread on test8 → level with control, not a gain.
- Stopped to free GPUs for the reward-tuning study and the Embody screens: `mountnet_v6` (step 6,500 of 100,000), `mountnet_v2_s2` (28,000 of 60,000), `mountnet_v7` (34,500 of 60,000). `mountnet_v5` (10 s windows) continues locally.

**Addendum (2026-11-28, 00:30 ET) — 10-second-window estimator no better.**
- `mountnet_v5` (v2 with 10 s windows, 60,000 steps, local GPU): synthetic val per-recording error 12.1 / 9.9 / 4.4 (v2 10.5 / 8.8 / 4.3); real sel, estimate vs GT fit, part ×1 15.0 / 13.4 / 14.8 (v2 14.7 / 13.3 / 14.3), rec ×1 18.4 / 15.4 / 13.0; H5 on corrected sel 11.89 / 13.11 / 6.81 (v2 11.79 / 12.91 / 6.83), rec ×1 11.89; self-calibration on top 12.00. Not adopted, never run on test8. Three estimator variants (v4 wrist twist, v5 longer windows, v2 itself) all land at 11.8–11.9 on sel: the estimator's input or window length is not what limits it.

**Addendum (2026-11-28, 11:00 ET) — label conventions of the added datasets; Embody 3D screens; BONES-SEED subset; a resampling bug.**
- **Why Embody hurt.** `control + Embody` lost about 1 SIP (self-calibrated test8 16.22 / 16.13 against 14.98–15.40), all of it a constant shoulder offset. A rigid segment labelled by two pipelines differs by a constant rotation in its own frame; Embody (SMPL-X fits copied to SMPL joints), Nymeria, RoMo and BONES-SEED all carry such constants relative to AMASS (collars and upper arms 10–30°). Loader option `LABEL_FIX=<json>` applies them to labels and virtual sensors.
- **Two estimators** (`convention_probe.py fit`): version 1 = most common orientation of each segment; version 2 = limb twist from the knee / elbow flexion axis. A third check, `model_probe.py`, runs a single-convention reference model (`nymfix2_s20`) on the dataset's own virtual-sensor inputs and measures the constant between its prediction and the dataset's label. It ranks the corrections the way the screens do; the flexion-axis check does not (the principal axis of elbow motion mixes flexion with forearm twist).

| control + … (S20, seed 1) | raw sel / test8 | self-calibrated sel / test8 | mount-corrected sel / test8 | ideal sensors sel / test8 | shoulder constant seen by the probe, L / R |
|---|---|---|---|---|---|
| nothing (two controls) | 14.64–14.95 / 17.81–18.28 | 12.83–12.94 / 14.98–15.40 | 11.72–11.95 / 14.18–14.19 | 10.98–11.04 / 12.71–12.92 | 2.3 / 2.3 (AMASS) |
| Embody as stored | 16.15 / 18.75 | 14.02 / 16.22 | 13.34 / 15.29 | 12.41 / 14.03 | 21.5 / 18.5 |
| Embody, version 1 | 14.96 / 17.82 | 12.89 / 15.09 | 12.00 / 14.25 | 11.04 / 12.93 | 3.5 / 6.4 |
| Embody, version 2 | 15.13 / 17.74 | 13.01 / 15.29 | 12.83 / 14.42 | 11.90 / 13.07 | 13.4 / 13.4 |
| Nymeria corrected, version 1 (no Embody) | 15.79 / 16.89 | 14.13 / 14.56 | 12.59 / 13.86 | 11.69 / 12.49 | — |
| Nymeria corrected, version 2 (no Embody) | 15.20 / 17.96 | 13.35 / 15.22 | 11.66 / 14.20 | 10.78 / 12.91 | 1.8 / 2.1 (as stored 27.8 / 24.7) |

- **Verdicts.** Corrected properly (version 1), Embody is level with the control on every copy: the correction removes the loss and gives no SIP gain at S20. It does improve whole-body error on the raw report split (mesh 9.27–9.71 cm against 9.86 / 9.96; knees, ankles, spine, neck). Nymeria version 2 is neutral; version 1's better test8 and worse sel came from a shifted shoulder constant that suits P3 / P4 / P6 / P9 and hurts P1. Not adopted.
- **BONES-SEED subset.** Clip names recovered for the packed shards (`bones_index.py`), description-picked subset built (`bones_subset.py`, 59.2 h of 144.2 h: neutral style, locomotion / communication / everyday / sport, no props, crawling, dance, injuries or the 20 h of repeated baseline routines). On the user's pointer to github.com/DollhouseRobotics/super-gpc: its list of 173 convulsing / shaking clips covers 33 motion names; 97 listed clips were inside the subset; every take of those motions is now dropped (`--no_shaking`, 235 clips, 0.36 h → `BONESCLN`, 58.8 h). T-pose starts: 0.1 % of clips in the `soma_uniform` files we converted, nothing to trim. Two further defects of the BONES-SEED labels: all forearm twist sits in the wrist joint (loader moves half into the elbow) and the probe sees 27° / 12° of upper-arm twist against AMASS (version-2 constants leave 21° / 13°; probe-refined version 3 leaves 2°). Screens: `bonessel_s20`, `bonesselfix_s20` (version 2) running; `bonescln3_s20` (cleaned, version 3) and `allfix3_s20` (control + Embody + cleaned BONES-SEED, one convention) queued.
- **Resampling bug** (`pose_spike_audit.py`). The 60 → 25 fps step interpolated axis-angle vectors; where a joint's axis-angle wraps, the label of that joint is off by exactly 72° or 144° for one frame. 0.04–0.26 % of AMASS frames (pelvis; 5–17 % of training windows hold one), Nymeria 0.09–0.17 % (its virtual sensors flip too: this is where its acceleration outliers come from), BONES-SEED subset 0.44 %, DIP 0.05 %; Embody and RoMo none. Fixed at the source for future conversions; for the existing shards the loader option `LABEL_SPIKE_FIX=1` (off by default) repairs 85–95 % (half for Nymeria). **Screens `ctrl_spikefix_s20` (seed 1) and `ctrl_spikefix_s20_s2` (seed 2), sel / test8:** raw 14.47 / 17.95 and 15.10 / 18.24, self-calibrated 12.64 / 15.13 and 13.10 / 15.42, mount-corrected 11.41 / 14.22 and 11.87 / 14.20, ideal sensors 10.69 / 12.92 and 11.09 / 12.76, MountNet v2 11.90 / 14.18 and 12.34 / 14.47. Seed 1 was better than both control seeds on the selection split on all five copies (by 0.2–0.5); seed 2 is worse than both on four of the five and inside their band on the fifth. The gain does not repeat: the repair stays off by default, and the two repaired seeds differ by more (0.4–0.6) than the two control seeds do (0.02–0.31), so single-seed differences of this size on the selection split should not be read as effects.
- **Everything corrected, together** (`allfix3_s20`, 28 Nov: control + Embody + cleaned BONES-SEED, each with its probe-refined constants, wrist-twist split, spike repair on). Raw 15.54 / 17.42, self-calibrated 13.51 / 14.87, mount-corrected 12.13 / 14.11, ideal sensors 11.37 / 12.87, MountNet v2 12.62 / 14.10 (sel / test8). Worse than both control seeds on the selection split on every copy (+0.2 to +0.9); on the report split better raw (17.42 against 17.81–18.28) and inside the control range once the mount is corrected. Whole-body mesh error on the raw report split 9.15 cm (controls 9.86 / 9.96). Decided on sel: no gain, not adopted. Same pattern as each set alone — the label corrections remove the harm, the extra hours do not lower SIP on the three-device target.

**Addendum (2026-11-29, 04:40 ET) — IMU-consistency fine-tune of the ensemble's regressors: better on sel, worse on the report participants; not adopted. Three estimator runs restarted.**
- From the reward-tuning study (`autoresearch/REWARD_TUNING.md`, section "IMU consistency on the campaign's own models"): fine-tune a trained model with the label-free loss "the predicted global orientation of each sensed bone equals the measured sensor orientation" (`reward_tune.py --reward imu --mode loss`, Adam, lr 1e-6, batch 64, the model's dropout on). It needs no real data: on the 17 original AMASS sets (`fig3/ci_syn.sh`) it gives the same result as on unlabelled real recordings (`fig3/ci_run.sh`).
- **Sel (MountNet v2-corrected inputs):** L60 12.19 → 11.32 at 1,600 steps (11.28 when tuned on the two selection participants' own unlabelled recordings, 11.33 per participant, 11.22 when each is scored with the model tuned on the other; a second tuning seed is identical to the second decimal), L120 12.20 → 11.86, XL 12.59 → 12.20; H5 with the three tuned regressors and the flow members untouched 11.79 → 11.31 / 11.15 / 11.08 at 1,600 / 2,400 / 3,200 steps. On inputs as recorded the tuned L60 is worse (13.04 → 13.95). Controls on sel: an ordinary supervised fine-tune on the same data 11.99; consistency plus the supervised term 12.06; SGD, dropout off, an anchor to the pretrained output, input-projection-only or output-head-only tuning: no gain.
- **Report participants, one run with the protocol committed beforehand (b20b7fd; primary = regressors tuned 2,400 steps on synthetic data): H5 12.38 → 13.09.** Also 12.93 / 13.25 at 1,600 / 3,200 steps and 12.94 with regressors tuned on the selection participants' recordings; L60 12.80 → 13.99; the three regressors 12.70 → 14.57. The untuned ensemble reproduced 12.38 in the same run. **Headline unchanged: 11.79 / 12.38 / 12.25.**
- **Per participant (L60, diagnostic):** P1 −1.32, P2 −0.31, P3 +2.25, P4 +1.76, P5 +1.55, P6 +1.15, P7 +0.63, P8 +1.12, P9 +2.12, P10 −0.76. Three of ten people gain and the selection split holds two of them, like the heading and acceleration-scale shifts of 27 November.
- **Not a calibration effect:** the tuned L60 is also worse on the report participants with ground-truth mount offsets (per participant 12.65 → 13.60, per recording 12.40 → 13.20) and with ideal sensor orientations (11.24 → 11.74), where sel gains (10.72 → 9.25). The loss ties the limbs to the sensors in the world frame; the metric is relative to the pelvis, which no sensor observes. With ideal sensors the tuned model's error on the sensed bones is mostly its pelvis error: 6.4–6.9° on sel, 9.2–9.8° on the report participants. Same limit as the earlier test-time fitting.
- Reference numbers from these diagnostics (L60 alone, sel / test8): as recorded 13.04 / 14.40; MountNet v2 12.19 / 12.80; ground-truth mount per participant 12.02 / 12.65, per recording 11.43 / 12.40; ideal sensors 10.72 / 11.24. A perfect per-participant constant offset would add only about 0.15° to what MountNet v2 gives; the larger steps are per-recording offsets and time-varying sensor motion.
- Restarted from the beginning on fig3 (they were stopped on 27 November to free GPUs): `mountnet_v6` (d 512 × 8, 100,000 steps; GPU 2), `mountnet_v7` (v2 configuration + RoMo; GPU 4), `mountnet_v2_s2` (seed repeat of v2; GPU 5). All will be scored on sel only.
- Also started (fig3 GPUs 1 and 3, 05:05 ET): `mountnet_v8` (the v2 configuration for 120,000 steps, to separate longer from larger in v6) and `mountnet_v2_s3` (third seed of v2, for the run-to-run spread and for pooling same-quality estimators per recording). Launch: `fig3/mn_train.sh <gpu> <name> <mountnet.py train args>`.
- Scoring is queued and needs no hand-start (`fig3/mn_queue.sh`, sel only, part ×1 and rec ×1 with the H5 ensemble, one estimator at a time): `logs/mnteval_<name>_imuposer_sel.log` per estimator, `logs/mnteval_mountnet_v2x3_imuposer_sel.log` for the pooled window estimates of the three v2 seeds, progress in `logs/mn_queue.log`. Expected ends of training from 05:00 ET: v7 about 5 h, the two v2 seeds about 8.5 h, v8 about 17 h, v6 about 20 h.

**Addendum (2026-11-29, 15:32 ET) — four estimator runs scored on sel: all level with MountNet v2; the estimator is not what limits the headline.**

| estimator | synthetic val, per-recording error (lw / rw / rp, °) | real sel, estimate vs GT fit, part ×1 | H5 on corrected sel, part ×1 (SIP / MPJRE / mesh cm) | rec ×1 SIP | L60 alone, part ×1 / rec ×1 |
|---|---|---|---|---|---|
| `mountnet_v2` (headline) | 10.5 / 8.8 / 4.3 | 14.7 / 13.3 / 14.3 | **11.79** / 12.91 / 6.83 | 11.84 | 12.19 / — |
| `mountnet_v2_s2` (seed 2) | 10.4 / 8.8 / 4.1 | 15.0 / 13.5 / 14.7 | 11.83 / 13.05 / 6.84 | 11.92 | 12.29 / 12.33 |
| `mountnet_v2_s3` (seed 3) | 10.0 / 8.6 / 4.3 | 15.1 / 13.3 / 14.6 | 11.78 / 12.98 / 6.81 | 11.78 | 12.22 / 12.09 |
| three seeds, window estimates pooled (`mountnet_v2x3`) | — | 14.9 / 13.3 / 14.5 | 11.80 / 12.98 / 6.83 | 11.84 | 12.23 / 12.16 |
| `mountnet_v7` (v2 + RoMo, half and half) | 9.6 / 8.5 / 4.4 | 15.2 / 13.5 / 14.5 | 11.76 / 12.89 / 6.84 | 11.72 | 12.15 / 11.99 |
| `mountnet_v5` (10 s windows; 28 Nov) | 12.1 / 9.9 / 4.4 | 15.0 / 13.4 / 14.8 | 11.89 / 13.11 / 6.81 | 11.89 | 12.44 / 12.43 |

- Run-to-run spread of the v2 recipe (three seeds): H5 11.78–11.83 pooled per participant, 11.78–11.92 pooled per recording; L60 alone 12.19–12.29. `mountnet_v7` (11.76 / 11.72; L60 alone 12.15 / 11.99) is 0.02–0.06 below the best of the three seeds, less than the spread between them (0.05 / 0.14), and 0.02 from the per-participant ceiling: not a clear gain, so it is not adopted and no report run is spent. Pooling three same-quality estimators changes nothing (11.80 / 11.84): the window estimates of different seeds share their errors.
- Self-calibration on top of each (two rounds) again moves SIP the wrong way (11.93–11.98).
- With the ground-truth per-participant ceiling at 11.74 on sel (12.22 on the report participants against the headline's 12.38), every estimator variant so far — larger input window, wrist-twist model, sensor-noise model, more varied training motion, more seeds — lands within 0.1° of the ceiling for a per-participant constant. What is left on the sensor side is per-recording accuracy (ceiling 11.29 / 11.99) and the time-varying part.
- Still training: `mountnet_v8` (v2 for 120,000 steps; step 75,500, synthetic val 9.7 / 7.8 / 4.2) and `mountnet_v6` (d 512 × 8; step 54,500 of 100,000, synthetic val 9.5 / 7.9 / 4.1). Both will be scored on sel by the queue (`logs/mn_queue.log`).

**Addendum (2026-11-29, 16:10 ET) — per-wearer constant offsets on PRISM, and a protocol fixed BEFORE one report-split test.**
- New tool `scripts/3. Evaluation/subject_bias.py` (saved predictions, any labelled set; uses the labels): each wearer's constant rotation between predicted and labelled SIP orientations, SIP with it removed, with one constant for all wearers, and with the constant fitted on the OTHER wearers (leave-one-wearer-out). It reproduces the 27 November numbers (report 12.38 → 9.85 own, 11.88 one constant).
- **IMUPoser, H5 on MountNet v2 inputs.** Leave-one-wearer-out among the eight report participants: 12.38 → 12.41 (the "one constant for everyone 11.88" was an in-sample fit; nothing carries over). Among the two selection participants: 11.79 → 10.47 — P1 and P2 share an offset (left hip +7° / +6° about the flexion axis, left shoulder [0, +11, −6] / [0, +7, −4]). Report-fitted constant on sel: 11.66.
- **PRISM (6 wearers, 150 takes, another lab; H5).** Real watches: 10.89 → 9.65 with own constants removed, 10.40 leave-one-wearer-out. All-synthetic sensors: 10.63 → 9.44, 10.11 leave-one-wearer-out, and the same shared constant (left shoulder [+1.0, +5.4, −3.6], right shoulder [+2.2, −4.2, +3.3], mirror images of each other; hips under 2°). So PRISM's wearers share a shoulder offset of about 6.5° against the ensemble that does not come from the sensors.
- **PRISM's constant on the IMUPoser selection participants: 11.79 → 10.49** (fitted on PRISM real; 10.45 fitted on PRISM synthetic; P1 13.43 → 11.57, P2 9.73 → 9.13). It uses no label of the IMUPoser recordings.
- **Protocol for the report participants (fixed now, one run):** H5 on `imuposer_test8_mountnet_v2_part1` (the headline predictions, saved in `pred_h5_imuposer_all_mnv2_part1.pkl`), predicted SIP orientations corrected with the single constant fitted on PRISM's real-watch takes (`subject_bias.py --save` on `prism_real`, all six wearers), applied to every participant alike. Primary number: report SIP against 12.38. Adopt only if it is at least 0.1° lower. **My expectation is no gain:** the report participants' own constants, tabulated on 27 November, share only the left-shoulder component with PRISM's. The test is run because the selection evidence (two wearers plus six independent ones) is the strongest any change has had, and because a failure would show that even that is not enough.

**Addendum (2026-11-29, 16:11 ET) — PRISM-fitted output constant on the report participants: 12.44 against 12.38, not adopted.** One run, protocol committed beforehand (324345e): H5 headline predictions, SIP orientations corrected with the constant fitted on PRISM's six real-watch wearers.
- Report SIP **12.38 → 12.44**. By participant: P3 12.57 → 14.74, P4 12.27 → 11.97, P5 9.17 → 9.99, P6 14.56 → 12.92, P7 11.80 → 10.90, P8 12.90 → 12.87, P9 13.83 → 15.13, P10 11.69 → 11.16. Four gain (0.3–1.6°), three lose (0.8–2.2°), one is flat. The same constant gave 11.79 → 10.49 on the two selection participants and 10.89 → 10.40 leave-one-wearer-out on PRISM. **Headline unchanged: 11.79 / 12.38 / 12.25.**
- So 12 of 16 wearers across two datasets share roughly the same shoulder offset against the ensemble (left [+1, +5, −4]°, right its mirror image) and three of the report participants (P3, P5, P9) have a different one. A constant correction cannot be chosen without the wearer's labels; selection evidence from eight wearers (two of ours, six of PRISM's) was still not enough to predict the eight report participants.
- Consequence for selection: raw SIP on P1 / P2 rewards any change that turns the predicted hips or shoulders toward the offset those two share (the IMU-consistency fine-tune of this morning: selection gain −0.88 raw, of which the constant turn alone is −1.11; +0.30 with own constants removed — see `REWARD_TUNING.md`). **Rule from now on: no report run unless the selection-split gain holds with each participant's own constant removed** (`shift_kind.py`, `subject_bias.py`; `fig3/pred_pair.sh` saves the predictions).
- Running: a back-test of that rule on 47 stored single models (`fig3/backtest_sel.sh`, `backtest_own.sh`; raw and offset-removed selection scores and PRISM scores against the report split).

**Addendum (2026-11-29, 16:24 ET) — back-test of selection measures (interim, 24 small models), and four large runs started on what it shows.**
- `fig3/backtest_sel.sh` / `backtest_own.sh` + `scripts/3. Evaluation/backtest_report.py`: every stored single model (31 S20 screens, 8 L60 runs, the H5 regressors, 5 consistency-tuned checkpoints) scored at the H eval settings on MountNet-corrected sel (as scored, and with each participant's own constant removed), PRISM real / synthetic, and the report split's headline copy. All of these models had been scored on the report split before; nothing is chosen with it here.
- **Interim, 24 S20 models: rank correlation with the report-split SIP** — sel as scored +0.35 (62 % of model pairs ordered the same way); **sel with own constants removed +0.61 (74 %)**; sel leave-one-out constant +0.58; PRISM real +0.42, PRISM synthetic +0.43; own-removed sel plus PRISM +0.56. So the offset-removed selection score is the better selector and PRISM adds nothing to it.
- **It changes the reading of the data screens.** Own-removed sel, three S20 controls 10.89 / 10.95 / 11.06 (spike-fix variants 10.95 / 11.17): Nymeria label fix alone (`nymfix2_s20`, same data and steps) 10.55; control + corrected Embody + cleaned BONES-SEED (`allfix3_s20`) **10.09**; control + PHC-trackable RoMo 10.35 / 10.20 (two seeds); control + DIP-like RoMo 10.38. As scored these were level or worse than the controls on sel (12.9–13.4 against 12.5) because the added data moves the predicted shoulder constant away from the offset P1 / P2 share. On the report split's headline copy they sit at or below the best control (14.13–14.45 against 14.33 / 14.65 / 14.67). Caveat: the added-data screens also ran about three times as many optimizer steps as the S20 controls (an epoch is one pass over the data); uncorrected and v1-corrected Embody had the same extra steps and stay at control level (10.83–10.96).
- **Started (L size, the fig3 control recipe `TF_DMODEL=512 TF_LAYERS=8 TF_FF=2048 BATCH_SIZE=128 ACCUM=2`, no gradient clipping, as `ctrl_l60_fig3_s1`):**
  - `allfix3_l19_s1` (fig3 GPU 4) and `allfix3_l19_s2` (GPU 5, after the back-test): `control+EMBODY_,BONESCLN_`, `LABEL_FIX=label_fix_v3_all.json LABEL_SPIKE_FIX=1`, **19 epochs = the same number of optimizer steps as a 60-epoch control** (4,868 against 1,550 iterations per epoch), snapshots at epochs 3 / 6 / 10 for the early-SWA average. About 10 h each.
  - `nymfix2_l60_s1` (fig3 GPU 3, after the back-test) and `nymfix2_l60_s2` (local GPU): control data, 60 epochs, `LABEL_FIX=label_fix_v2_nymeria.json` — the label fix alone with data and steps identical to the control. About 9–16 h.
  - Scored on sel only (`fig3/score_sel.sh`: early-SWA average and best checkpoint, as scored and offset-removed). Reference, own-removed sel of the stored L60 control runs: H5's L60 member 9.73, `ctrl_l60t_fig3_s1` 9.95, `ctrl_l60_fig3_s1` 10.02, `ctrl_l60t_local_s1` 10.17 (half-data control 10.37; RoMo-start runs 9.80–10.34). A run has to be clearly below that band, and then improve the ensemble's offset-removed sel score, before a report run is spent.

**Addendum (2026-11-29, 17:02 ET) — back-test of selection measures, complete.** `backtest_report.py` on the finished logs; target = SIP on the report split's headline copy (`imuposer_test8_mountnet_v2_part1`), every model scored there before.

| selection measure | 29 S20 screens: rank corr. / pairs ordered like the report split | 9–11 L60-size runs: rank corr. / pairs / regret of picking its best |
|---|---|---|
| sel, MountNet v2 inputs, as scored | +0.17 / 55 % | +0.14 / 55 % / +1.19 |
| **sel, each participant's own constant removed** | **+0.59 / 72 %** | **+0.63 / 75 % / 0.00** |
| sel, constant taken from the other participant | +0.60 / 73 % | +0.33 / 61 % / 0.00 |
| sel, ground-truth mount per recording, as scored | +0.24 / 57 % | +0.20 / 58 % / +0.40 |
| PRISM real watches (6 wearers) | +0.30 / 60 % | −0.10 / 44 % / +0.72 |
| PRISM synthetic sensors | +0.31 / 61 % | −0.10 / 44 % / +0.72 |
| own-removed sel + PRISM real (z-scores added) | +0.52 / 69 % | +0.47 / 67 % / +0.40 |
| (reference: report split, ground-truth mount per recording) | +0.82 / 82 % | +0.92 / 89 % / 0.00 |

- As scored, the two selection participants order models barely better than chance (55 % of pairs). With each participant's own constant removed they order three pairs in four, in both model classes, and among the L60-size runs the best by that score is H5's L60 member, which is also the best on the report split.
- PRISM does not help select for our recordings (RoMo-started models score 1.5–2° better on PRISM and no better on the report split).
- The five consistency-tuned checkpoints, own-removed sel against their untuned parents: L60 9.73 → 9.93 / 10.03 / 10.26 at 800 / 1,600 / 2,400 steps (report 12.80 → 13.48 / 13.99 / 14.59), L120 9.86 → 10.15, XL 10.17 → 10.36 — every one flagged as worse, in the right order.
- Own-removed sel, L60-size runs (report in brackets): H5's L60 9.73 (12.80), `romo_ctrl_l60_p2` 9.80 (13.20), `ctrl_l60t_fig3_s1` 9.95 (13.15), `ctrl_l60_fig3_s1` 10.02 (13.67), `romo_ctrl_l60_s2` 10.08 (13.21), `ctrl_l60t_local_s1` 10.17 (13.51), `romo_ctrl_l60_s3` 10.20 (13.52), `romo_ctrl_l60` 10.34 (13.54), half-data control 10.37 (13.34); L120 9.86 (13.18), XL 10.17 (13.26).
- S20 screens not in the interim list: `nymfix2_s20` 10.55 (report 14.60), `wtwist_s20` / `_s2` 11.33 / 11.30 (15.46 / 14.61), `physmix_romo_s20` 10.53 (14.95), `mountonly_s20` 11.24 (15.10).
- The two queued large runs started when the back-test lanes ended: `allfix3_l19_s2` (fig3 GPU 5) and `nymfix2_l60_s1` (GPU 3), both at 1.6 it/s (about 16 h); `allfix3_l19_s1` (GPU 4) and `nymfix2_l60_s2` (local) run at 2.6 it/s (about 10 h).

**Addendum (2026-11-29, 22:13 ET) — `mountnet_v8` (v2 for 120,000 steps): level on SIP; all estimators identical once participants' constants are removed. A longer corrected-data run started.**
- `mountnet_v8`: synthetic val per-recording error 9.3 / 7.7 / 3.9 (v2 10.5 / 8.8 / 4.3); real sel, estimate vs GT fit, part ×1 13.5 / 12.7 / 14.4 (v2 14.7 / 13.3 / 14.3); H5 on corrected sel part ×1 **11.76** / MPJRE 12.74 / mesh 6.70 cm (v2 11.79 / 12.91 / 6.83; seeds 11.78–11.83 / 12.98–13.05 / 6.81–6.84), rec ×1 11.81; L60 alone 12.22 / 12.20; self-calibration on top 11.95. Longer training lowers the synthetic error and the rotation / mesh error a little and leaves SIP where it was.
- Offset-removed comparison (`fig3/mn_own.sh`: each estimator applied per participant, H5, `subject_bias.py`), sel SIP as scored → own constants removed: v2 11.79 → **9.04**; v8 11.76 → 9.05; v2 seed 2 11.83 → 9.06; v2 seed 3 11.78 → 9.04; v7 11.76 → 9.02. The five estimators are the same to 0.04° on the selection measure. The estimator line is closed apart from `mountnet_v6` (step 87,500 of 100,000), which will be scored the same way.
- `mix_romo_l20` (control + all RoMo, L size, twice the control's steps; stored run), own-removed sel of its best checkpoint 10.08 — inside the L60 control band (9.73–10.17 for the averaged runs), so RoMo is not pursued at L size. RoMo-only pretraining checkpoints: 10.81 / 10.85.
- Loss spike in `allfix3_l19_s1`: epoch 8 mean training loss 0.0281 after 0.0146 (validation 0.0346 after 0.0320), back to 0.0157 / 0.0323 the next epoch without intervention (the fig3 control recipe has no gradient clipping). Its best checkpoints were unaffected.
- Started on the freed GPU 1: `allfix3_l38_s1` — the corrected-data recipe for 38 epochs (twice the control's optimizer steps; snapshots at 6 / 13 / 19), to see whether three times the data pays for longer training where the control's L120 did not improve on L60. About 31 h at 1.64 it/s.

**Addendum (2026-11-30, 01:05 ET) — `mountnet_v6` (d 512 × 8, 100,000 steps): level; the estimator line is closed.**
- Synthetic val per-recording error 9.7 / 7.8 / 3.9 (v2 10.5 / 8.8 / 4.3, v8 9.3 / 7.7 / 3.9); real sel, estimate vs GT fit, part ×1 14.1 / 13.0 / 14.4; H5 on corrected sel part ×1 **11.82** / MPJRE 12.86 / mesh 6.76 cm (v2 11.79 / 12.91 / 6.83), rec ×1 11.80; L60 alone 12.29 / 12.28; self-calibration on top 11.98. Own constants removed (`mn_own.sh`): **9.06** (v2 9.04, v8 9.05, v7 9.02, seeds 9.04 / 9.06).
- Every variant of the estimator — larger (v6), trained twice as long (v8), three seeds and their pool, more varied training motion (v7), 10 s windows (v5), wrist-twist and sensor-noise models (v4, v3) — lands at 11.76–11.89 on sel as scored and, where measured, 9.02–9.06 with participants' constants removed. Better synthetic accuracy (v6, v8) does not carry to the real recordings. No estimator run is planned beyond this; MountNet v2 stays in the headline.
- Second loss spike: `allfix3_l19_s2` had the same one-epoch jump in the same epoch as seed 1 (epoch 8: training loss 0.0146 → 0.021) and also recovered by the next epoch. Same epoch in both seeds → something in that stretch of data rather than a random instability.
- Started on the freed GPU 2: `allfix3_l19c_s1` — the corrected-data recipe with H5's stabilisation (`GRAD_CLIP=1.0 ACC_CLAMP=160`, as the ensemble's own L60 member was trained), otherwise identical to `allfix3_l19_s1`. About 11 h at 2.4 it/s.

**Addendum (2026-11-30, 02:15 ET) — `nymfix2_l60_s2` (Nymeria label fix alone, L60, seed 2, local): inside the control band.**
- Sel, MountNet v2 inputs (`score_sel.sh`; early-SWA average of snapshots 10 / 20 / 30 + top-3): as scored 12.09, **own constants removed 9.98** (best single checkpoint 12.78 / 10.08). L60 controls, own-removed: 9.73 (H5's member), 9.95, 10.02, 10.17. In-run default eval on the whole set 16.08 (controls 15.5–16.5).
- So the 0.4° the fix gave at S20 (10.55 against 10.89–11.06) does not show at L size with this seed; `nymfix2_l60_s1` (fig3 GPU 3, epoch 36 of 60) is the second sample.
- The Embody shards (35 GB) are being copied to the local machine so the corrected-data recipe can also run there.

**Addendum (2026-11-30, 02:30 ET) — `allfix3_l19_s1` (control + corrected Embody + cleaned BONES-SEED, L size, step-matched): no gain; the S20 lead does not carry.**
- Sel, MountNet v2 inputs (`score_sel.sh`, early-SWA average of snapshots 3 / 6 / 10 + top-3 at epochs 10 / 12 / 17): as scored 14.10, **own constants removed 10.30**; best single checkpoint (epoch 17, val 0.03065) 13.47 / 10.20. L60 controls, own-removed: 9.73, 9.95, 10.02, 10.17 (as scored 11.89–12.84). In-run default eval on the whole set 17.37 (controls 15.5–16.5).
- With `nymfix2_l60_s2` (9.98) this is the second L-size sample that does not reproduce an S20 own-removed gain (allfix3 10.09 against 10.89–11.06; Nymeria fix 10.55). The S20 added-data screens had about three times the optimizer steps of the S20 controls, the L runs are step-matched: the most likely reading is that the offset-removed S20 gains came from the extra steps on an under-trained small model, not from the data. Still training, to be read the same way: `allfix3_l19_s2`, `allfix3_l19c_s1` (clipped), `allfix3_l38_s1` (twice the steps), `nymfix2_l60_s1`.
- Here the early-SWA average is worse than the best single checkpoint as scored (14.10 against 13.47); for the controls it is better. Not chased.
- The two idle GPUs are re-checking earlier test-time decisions under the offset-removed measure: evaluation window (local, `tools_local/win_own.sh`: H5 at windows 125 / 109 / 93 / 78 / 62 / 47) and ensemble membership (fig3 GPU 4, `fig3/ens_own.sh`: H5, H5 plus each stored L-size run, H5 without each member).

**Addendum (2026-11-30, 03:04 ET) — evaluation window and ensemble membership re-read with participants' constants removed (sel only).**
- **Evaluation window** (H5, MountNet v2 sel; `tools_local/win_own.sh`, stride = window / 4), as scored → own constants removed: 125 **11.79 → 9.04**; 109 12.00 → 8.97; 93 12.16 → 8.99; 78 12.09 → 9.02; 62 12.29 → 9.06; 47 12.65 → 9.13. Paired against 125 (`shift_kind.py`): 109 as scored +0.22 (interval +0.09 … +0.34), the constant shift alone +0.28, own-removed −0.07 (17 / 16 recordings, −0.20 … +0.04); 93 +0.38 / +0.41 / −0.05 (−0.23 … +0.10); 78 +0.30 / +0.28 / −0.02. The selection split's preference for the longest window (§7c: "the eval-window gain does not survive model selection") is a constant-shift artifact; without it the window is level from 78 to 125 frames.
- **Ensemble membership** (`fig3/ens_own.sh`, round 1), as scored / own-removed / MPJRE: H5 11.79 / **9.04** / 12.91. Plus one stored control L60 run: 11.67–11.84 / 9.08–9.11. Plus one RoMo-started run: 11.61–11.68 / 9.03–9.09 (their 0.1–0.2 as-scored gain is a constant shift). **Plus the corrected-data model (`allfix3_l19_s1`, best checkpoint): 11.69 / 8.90 / 12.82.** Without L60 11.83 / 9.01; without L120 11.91 / 9.04; without XL 11.82 / 8.98; without the L flow 11.86 / 9.24; without the XL flow 11.75 / 9.16; the three regressors alone 11.96 / 9.56; the two flows alone 12.48 / 9.16.
- Read with constants removed, the two flow models carry the ensemble (9.16 by themselves, 9.56 for the three regressors, 9.04 together), and no single regressor matters (9.01–9.04 without one, 8.98 without XL).
- **H5 + `allfix3_l19_s1`, paired against H5:** own-removed **−0.14** (25 / 8 recordings, interval −0.24 … −0.04; P1 −0.09, P2 −0.21); as scored −0.10 (−0.19 … −0.01); its constant shift alone +0.03. The first change of the campaign whose selection gain holds with the constants removed. The model is no better alone (10.20 against 9.73 for H5's L60) — it helps as a member trained on different data.
- Running: round 2 on fig3 GPU 4 (the averaged checkpoint, replacing XL, flows + fewer regressors, small models from other data mixes) and, locally, extra flow members from the October family (`l60c_tm1`, `m60c_tlow`, `m120_tm1`, `l60_tlow`, `s60c_tlow`). The configuration for one report run (members and window) will be fixed on own-removed sel once these and the other corrected-data runs are in.

**Addendum (2026-11-30, 03:30 ET) — ensemble membership, rounds 2 and 3 (sel only), and a protocol fixed BEFORE one report-split run.**
- Single additions to H5, paired against H5 with participants' constants removed (`shift_kind.py`; own-removed score, change, recordings better / worse, 95 % interval):

| added member | as scored | own-removed | paired change | interval |
|---|---|---|---|---|
| — (H5) | 11.79 | 9.04 | | |
| `allfix3_l19_s1` best checkpoint (L, corrected Embody + BONES-SEED) | 11.69 | 8.90 | −0.140 (25 / 8) | −0.242 … −0.036 |
| same run, early-SWA average | 11.77 | 8.90 | −0.137 (23 / 10) | −0.238 … −0.056 |
| `allfix3_s20` (S, same data, 28 Nov) | 11.60 | 8.90 | −0.142 (24 / 9) | −0.231 … −0.049 |
| `embfix_s20` (S, control + Embody corrected v1) | 11.45 | 8.94 | −0.098 (24 / 9) | −0.211 … −0.007 |
| flow `gen_flow_l60c_tm1` (L, 120 epochs, `GEN_T_M=-1`; October) | 11.62 | 8.91 | −0.133 (25 / 8) | −0.200 … −0.060 |
| `mix_romo_l20` | 11.65 | 8.96 | −0.083 (16 / 17) | −0.195 … +0.026 |
| `kinmatch_romo_s20_s2` | 11.58 | 8.97 | −0.069 (20 / 13) | −0.163 … +0.028 |
| RoMo-started L60 runs (4) | 11.61–11.68 | 9.03–9.09 | −0.01 … +0.05 | all include 0 |
| control L60 runs (3) | 11.67–11.84 | 9.08–9.11 | +0.04 … +0.07 | two exclude 0 (worse) |
| flows `m60c_tlow`, `m120_tm1`, `l60_tlow`, `s60c_tlow` | 11.64–11.96 | 9.02–9.08 | −0.02 … +0.04 | all include 0 |

- More copies of the control recipe add nothing (slightly worse); models trained with the corrected Embody data add 0.10–0.14 each, at L or S size, although none is better alone (10.09–10.30 against 9.73); one of five extra flow models adds 0.13.
- Combinations: H5 + `allfix3_l19_s1` + `l60c_tm1` 11.54 / **8.80** (paired −0.237, 25 / 8, −0.344 … −0.128); + `allfix3_s20` 11.49 / 8.77 (−0.273, −0.424 … −0.114); the two flows + `allfix3_l19_s1` 12.11 / 8.82; H5 without XL + `allfix3_l19_s1` 11.71 / 8.83.
- **Rule (stated before the union was scored): H5 plus every candidate whose single addition has a paired own-removed interval excluding zero, one checkpoint per run** → **H9 = H5 + `allfix3_l19_s1` (best checkpoint, epoch 17) + `gen_flow_l60c_tm1` (epoch 24) + `allfix3_s20` (epoch 17) + `embfix_s20` (epoch 18)**. Sel: as scored **11.34** (H5 11.79), own-removed **8.76** (9.04); paired own-removed −0.275 (24 / 9 recordings, −0.464 … −0.077; P1 −0.23, P2 −0.33); MPJRE 12.67 (12.91), mesh 6.64 cm (6.83). Of the −0.44 as scored, −0.20 is a constant shift and should not be expected to carry over.
- **Protocol for the report participants (fixed now, one run):** H9, equal votes, the H evaluation settings unchanged (125-frame window, stride 31, 8 flow steps), on `imuposer_test8_mountnet_v2_part1` (the headline inputs) and on the whole set (`imuposer_all_mnv2_part1`) for the third headline number. Primary number: report SIP against 12.38. Adopt as the new headline if it is at least 0.1° lower. Expectation: a gain of 0.1–0.3° if the offset-removed selection gain carries over. No member has seen any IMUPoser recording; the added members were trained on control data plus Embody 3D and the cleaned BONES-SEED subset with the label corrections of 28 November.

**Addendum (2026-11-30, 03:42 ET) — H9 on the report participants: 12.38 against 12.38, a tie; not adopted.** One run, protocol committed beforehand (0540481).

| | sel | report | all | report MPJRE | report MPJPE cm | report mesh cm | report jitter |
|---|---|---|---|---|---|---|---|
| H5 (headline) | 11.79 | **12.38** | 12.25 | 14.08 | 6.12 | 7.16 | 163 |
| H9 (H5 + two corrected-data models at L and S size, one Embody-corrected S model, one extra flow) | 11.34 | **12.38** | 12.15 | 14.03 | 6.03 | 7.03 | 144 |

- Paired on the report participants (`shift_kind.py --parts 3-10`): as scored −0.004 (57 / 77 recordings, interval −0.150 … +0.129); **with each participant's own constant removed 9.85 → 9.74, −0.109 (72 / 62, −0.214 … +0.003)**; the constant shift of H9 against H5 applied alone +0.096. By participant, as scored: P3 +0.44, P4 −0.32, P5 +0.24, P6 −0.02, P7 −0.56, P8 −0.20, P9 +0.37, P10 +0.09; own-removed: P3 +0.20, P4 0.00, P5 +0.10, P6 +0.03, P7 −0.29, P8 −0.39, P9 −0.18, P10 −0.28.
- **Reading.** The offset-removed selection gain (−0.27) carries to the report participants at about 40 % (−0.11, borderline), so the added members do improve the motion estimate a little, and whole-body error and jitter with it. In SIP as scored it is cancelled by where the new ensemble's constant offsets happen to fall for these eight people (+0.10). The four added members turn the predicted hips and shoulders by 1–2° against H5; whether that suits a wearer cannot be known without labels.
- **Consequence.** A motion-estimate gain of 0.1–0.3° is below what SIP as scored can show on this test set: every change of membership also moves the constants, and that term is ±0.1–0.4° per participant with no way to select its sign. H5 itself was picked as the best of the October sets on the report split, so part of its 12.38 is constants that happen to suit these participants; a new ensemble does not inherit that. **Headline unchanged: 11.79 / 12.38 / 12.25.**
- The runs still training (two more corrected-data L models, a corrected-data flow in two stages, the 38-epoch variant, the second Nymeria-fix seed) are read on own-removed sel as before; a further report run needs a clearly larger own-removed gain than H9's (at least twice).

**Addendum (2026-11-30, 03:48 ET) — two flow models on the corrected data started.** Flows carry the ensemble on the offset-removed measure and corrected-data models are the members that add to it, so the two are combined: `gen_flow_l19_tlow_allfix3` (fig3 GPU 4; `MODEL=FlowIMUPoser`, d 512 × 8, `GEN_T_M=-2`, clip 1.0, clamp 160, `control+EMBODY_,BONESCLN_` with `label_fix_v3_all.json` and the spike repair, 19 epochs; a 19-epoch continuation `gen_flow_l19c_tlow_allfix3` is queued behind it, as H5's flow members were trained in two stages) and `gen_flow_l19_tm1_allfix3` (local GPU, the same with `GEN_T_M=-1`, the time shift of the one extra flow that helped). About 10 h per stage at 2.5–2.6 it/s. The Embody shards (35 GB) are now also on the local machine (`/media/vimal/NVME990Pro/imuposer_data/shards_embody`, linked into the local shard folder). They will be read as ensemble members on own-removed sel; after the H9 tie a report run needs an own-removed gain of at least 0.5° against H5.

**Addendum (2026-11-30, 09:06 ET) — `allfix3_l19_s2` and `nymfix2_l60_s1` done: neither beats the control band alone.**

| L-size run, sel (MountNet v2 inputs) | early-SWA average: as scored / own-removed | best checkpoint: as scored / own-removed | in-run whole-set default eval |
|---|---|---|---|
| controls (H5's L60, `ctrl_l60t_fig3_s1`, `ctrl_l60_fig3_s1`, `ctrl_l60t_local_s1`) | 11.89–12.84 / **9.73–10.17** | — | 15.5–16.5 |
| `nymfix2_l60_s1` (Nymeria label fix) | 11.99 / 9.92 | 12.77 / 10.20 | 16.39 |
| `nymfix2_l60_s2` | 12.09 / 9.98 | 12.78 / 10.08 | 16.08 |
| `allfix3_l19_s1` (corrected Embody + BONES-SEED, step-matched) | 14.10 / 10.30 | 13.47 / 10.20 | 17.37 |
| `allfix3_l19_s2` | 12.91 / 10.01 | 12.90 / 10.24 | 16.76 |

- Both recipes, two seeds each, sit inside the control band on the offset-removed score. The S20 own-removed gains (Nymeria fix −0.4, corrected data −0.85) were the extra optimizer steps of those screens, as suspected. As single models, neither the Nymeria label fix nor the corrected added data improves an L model on the selection participants.
- As ensemble members the corrected-data models still add (previous addenda); `allfix3_l19_s2` and `nymfix2_l60_s1` are being scored as additions to H5 and H9 (fig3 GPU 5, `ens3.list`; the extra flow `l60c_tm1` was copied to fig3 `$OUT_DIR/h5x/` for this).
- Started on the two freed cards: `gen_flow_xl19_tlow_allfix3` (GPU 3; XL flow d 768 × 8, ff 3072, 88 M parameters, batch 64 × 4 accumulation, corrected data, 19 epochs, about 31 h) and, queued behind the ensemble check on GPU 5, `gen_flow_l60c_ft19_allfix3` (H5's L flow member warm-started and trained 19 epochs on the corrected data).

**Addendum (2026-11-30, 09:32 ET) — the new L models as ensemble members (sel, own-removed): corrected-data regressors are saturated.** `ens3.list` on fig3: H9 reproduced there 11.34 / **8.76**. H5 + `allfix3_l19_s2` (average) 11.59 / 8.91, best checkpoint 11.58 / 8.92 — the same −0.13 as seed 1. H5 + `nymfix2_l60_s1` 11.60 / 9.04 — the Nymeria-fix model adds nothing. H9 + `allfix3_l19_s2` 11.34 / 8.76; H9 + `allfix3_l19_s2` + `nymfix2_l60_s1` 11.29 / 8.77. A fifth corrected-data regressor no longer moves the ensemble: that family is worth about 0.28 in total. What is still open is the other model class, the flows on corrected data (`gen_flow_l19_tlow_allfix3` epoch 12 of 19, `gen_flow_l19_tm1_allfix3` epoch 11, `gen_flow_xl19_tlow_allfix3` and the warm-started `gen_flow_l60c_ft19_allfix3` in their first epoch).

**Addendum (2026-11-30, 10:09 ET) — early look at the corrected-data flow (epoch 11 of 19, first stage): the same 0.12 as the other corrected-data members, nothing on top of H9.** Best checkpoint so far of `gen_flow_l19_tlow_allfix3` (val 0.03465), sel as scored / own-removed: alone 13.74 / 10.42; H5 + it 11.73 / 8.92; H9 + it 11.43 / 8.77 (H9 8.76). An unfinished model (H5's flows had 120 epochs in two stages), so the solo number will improve; as a member it already behaves like the corrected-data regressors — it brings the same "other data" diversity, which H9 has used up. The ensemble is saturating near 8.76 whatever the class of the added member.
- Where that leaves the offset-removed budget on sel (H5 9.04): corrected-data members −0.28 (report: −0.11, tie as scored); hierarchical pooling of the mount estimate −0.23 (27 Nov; report −0.06, tie as scored). Ceilings with ground truth: mount offset per recording 8.58, ideal sensors 7.53. Gains carry to the report participants at 25–40 %, and SIP as scored then moves by ±0.1 from the constants; a visible headline step would need about −0.8 to −1.0 on own-removed sel, which none of the levers found so far approaches.
- The flow runs continue to their ends (first stages 13:30–14:30 ET, XL and continuation tomorrow) and will be scored as members and as replacements for H5's flow members.

**Addendum (2026-11-30, 12:47 ET) — `allfix3_l19c_s1` done; per-recording mount estimates re-read with constants removed; a protocol fixed BEFORE one report-split run.**
- `allfix3_l19c_s1` (corrected data, clipped as H5's L60 was): sel early-SWA average 12.56 / own-removed 9.98, best checkpoint 13.21 / 10.14; in-run whole-set eval 17.06. Inside the control band (9.73–10.17) like the two unclipped seeds (10.30, 10.01).
- **Pooling of the mount estimate, H5, sel as scored → own-removed** (`mn_own.sh … rec`; per participant in brackets): v2 per recording 11.84 → 8.94 (9.04); v2 seeds 2 / 3 11.92 → 9.01, 11.78 → 8.92; v8 11.81 → 9.01 (9.05); v6 11.80 → 9.08 (9.06); **v7 (v2 trained on control + RoMo) 11.72 → 8.77** (9.02). Per-recording estimates are level with per-participant ones for five estimators (8.92–9.08) and 0.15–0.3 better for v7. With the hierarchical pooling fixed on 27 November (κ = 3) v7 gives 11.66 → 8.78 and a lower rotation error than per recording (MPJRE 12.86 against 13.06).
- **Together with the nine-model ensemble:** H9 on v7 κ = 3 inputs — sel as scored **11.24**, own-removed **8.47**, MPJRE 12.62 (headline H5 on v2 per-participant inputs: 11.79 / 9.04 / 12.91). Paired against the headline: own-removed **−0.572** (29 / 4 recordings, interval −0.790 … −0.373; P1 −0.68, P2 −0.44); as scored −0.546 (−0.746 … −0.290), of which the constant shift alone is −0.145. H5 on the same inputs: 11.66 / 8.78 (paired −0.257, 24 / 9, −0.472 … −0.088). H9 on v7 per-recording inputs: 11.31 / 8.48 (18 / 15).
- This passes the bar set after this morning's tie (an own-removed selection gain of at least 0.5 against the headline). The two halves are the members (−0.28, which carried to the report participants at −0.11 own-removed and 0.00 as scored) and the input correction (−0.26; the v2 version of κ = 3 carried at −0.06 and −0.02 on 27 November).
- **Protocol for the report participants (fixed now, one run, `fig3/h9k3_report.sh`):** inputs = MountNet v7, one round, hierarchical pooling κ = 3 (each recording's estimate plus three times the participant's), applied to `imuposer_test8` and `imuposer_all`; model = H9 as defined this morning, equal votes, H evaluation settings unchanged. Primary number: report SIP against 12.38; adopt as the new headline if it is at least 0.1° lower. Choices made on sel: v7 among six estimators (lowest per-recording score, as scored and offset-removed), κ = 3 (fixed on 27 November), H9 (fixed this morning). Expectation: 0.15–0.25 better with constants removed; as scored anywhere between −0.3 and +0.05.

**Addendum (2026-11-30, 13:04 ET) — H9 on MountNet v7 κ = 3 inputs, report participants: 12.40 against 12.38, a tie; not adopted.** One run, protocol committed beforehand (5bbc1ee).

| | sel | report | all | report MPJRE | report MPJPE cm | report mesh cm | report jitter |
|---|---|---|---|---|---|---|---|
| H5 on v2 per-participant inputs (headline) | 11.79 | **12.38** | 12.25 | 14.08 | 6.12 | 7.16 | 163 |
| H9 on v2 per-participant inputs (this morning) | 11.34 | 12.38 | 12.15 | 14.03 | 6.03 | 7.03 | 144 |
| H9 on v7 κ = 3 inputs | 11.24 | **12.40** | 12.15 | 14.05 | 6.04 | 7.09 | 145 |

- Paired on the report participants against the headline (`shift_kind.py --parts 3-10`): as scored +0.016 (56 / 78 recordings, −0.150 … +0.169); **own constants removed 9.85 → 9.60, −0.249 (87 / 47 recordings, −0.375 … −0.124)**; the new configuration's constant shift applied alone to the headline predictions +0.224. By participant, own-removed: P3 +0.10, P4 +0.20, P5 −0.26, P6 −0.24, P7 −0.50, P8 −0.45, P9 −0.31, P10 −0.40; as scored P3 +0.55, P4 −0.23, P5 −0.02, P6 +0.04, P7 −0.62, P8 −0.05, P9 +0.39, P10 +0.14.
- **Reading.** The offset-removed selection gain (−0.57) carries to the report participants at 44 % (−0.25, interval clear of zero): the motion estimate is better for six of the eight. SIP as scored does not move because the nine models' constants differ from the five's by 1–2.5° at the shoulders and that costs these eight people 0.22 on average (it gained the two selection participants 0.14). Second pre-registered tie of the day with the same anatomy; **headline unchanged, 11.79 / 12.38 / 12.25**.
- **Not done, and why:** aligning the nine models' output constants to the five's (label-free; the shift between two models is the same on sel and on the report participants) would by this breakdown give about 12.15 on the report split. That step would be chosen from the report-split breakdown — on sel the shift helps — and it works only because the five's constants suit these eight participants (the five were the best October set on this split). It is a use of the report split for tuning, so it is not run and not claimed.
- With SIP as scored insensitive to motion-estimate gains of this size, no further report run is planned on the present levers. What the two tests establish: with participants' constants removed the report participants go 9.85 → 9.60, with MPJPE 6.12 → 6.04 cm, mesh 7.16 → 7.09 cm and jitter 163 → 145.
- Started on the freed GPU 2: `mountnet_v9` (the v7 recipe, control + RoMo, for 120,000 steps) — v7 is the only estimator whose per-recording estimates beat the per-participant ones, and it was trained half as long as v8.

**Addendum (2026-11-30, 14:09 ET) — first-stage corrected-data flows done; the local one as an ensemble member.**
- `gen_flow_l19_tm1_allfix3` (local, 19 epochs, `GEN_T_M=-1`; best checkpoint epoch 17, val 0.03434), sel as scored / own-removed: alone 14.06 / 10.24; **H5 + it 11.71 / 8.82** (−0.22, the largest single addition so far; regressors on the same data −0.13 to −0.14); H9 + it 11.42 / 8.71 (H9 8.76); H5 with its L flow replaced by it 11.75 / 8.94. A corrected-data flow is the best single member to add but mostly overlaps with what H9 already has; the ensemble is converging near 8.7.
- `gen_flow_l19_tlow_allfix3` (fig3 GPU 4) finished its first stage at 13:58 (best val 0.03403 at epoch 15) and its continuation `gen_flow_l19c_tlow_allfix3` started; the local continuation `gen_flow_l19c_tm1_allfix3` started at 14:05 (warm start from the first stage's last weights, 19 more epochs, about 10 h each). H5's own flow members gained 1° alone from their second stage.
- Running otherwise: `gen_flow_xl19_tlow_allfix3` (GPU 3, epoch 4 of 19), `gen_flow_l60c_ft19_allfix3` (GPU 5, epoch 6), `allfix3_l38_s1` (GPU 1, epoch 20 of 38), `mountnet_v9` (GPU 2, step 10,000 of 120,000).

**Addendum (2026-11-30, 15:03 ET) — both first-stage corrected-data flows as ensemble members (sel, as scored / own-removed).** `gen_flow_l19_tlow_allfix3` (fig3, best checkpoint epoch 15, val 0.03403): alone 13.29 / 10.39; H5 + it 11.60 / 8.86. With the local `gen_flow_l19_tm1_allfix3` (alone 14.06 / 10.24; H5 + it 11.71 / 8.82): **H5 + both 11.65 / 8.76** — two first-stage corrected-data flows give what the four extra members of H9 give (8.76). H9 + both 11.43 / 8.71 (H9 + the local one alone was also 8.71). The two time shifts are complementary on H5 (8.82 and 8.86 alone, 8.76 together), and the ensemble flattens near 8.7 however it is reached. Both continuations are training; the members will be rescored after the second stage, where H5's own flows gained about 1° alone.

**Addendum (2026-12-01, 00:52 ET) — second-stage corrected-data flows and `mountnet_v9` done: the ensemble plateaus near 8.7 on own-removed sel; v7's per-recording advantage does not repeat.**
- **Flows, sel as scored / own-removed.** `gen_flow_l19c_tlow_allfix3` (fig3, second stage, best val 0.03331): **alone 12.66 / 9.67** — the best single model on this measure (first stage 13.29 / 10.39; H5's L60 regressor 9.73); H5 + it 11.58 / 8.81; H9 + it 11.33 / 8.71. `gen_flow_l19c_tm1_allfix3` (local, second stage, best val 0.03322): alone 14.75 / 10.64 (first stage 14.06 / 10.24 — no gain from the continuation at this time shift); H5 + it 11.83 / 8.86; H9 + it 11.49 / 8.75.
- **Compact ensembles:** H5's two flows + the second-stage flow 11.97 / 8.75; + the first-stage `tm1` flow 12.14 / 8.72; with L60 as well 11.87 / 8.66; H5 + both corrected-data flows 11.63 / 8.71. Every route — four regressor-type additions (H9 8.76), two or three flows, or all of them — ends at 8.66–8.76. The ensemble lever is worth about 0.3–0.4 on own-removed sel and no more.
- **`mountnet_v9`** (the v7 recipe, control + RoMo, 120,000 steps): synthetic val per-recording error 8.7 / 7.7 / 4.0, the best of all estimators (v7 9.6 / 8.5 / 4.4). H5 on sel: per participant 11.75 / 9.03, **per recording 11.79 / 9.03** (v7: 9.02 and 8.77). The per-recording advantage of v7 does not repeat with the same recipe trained longer, so it was a property of that run, picked as the best of six on sel: the input half of yesterday's second report-split configuration rested on a lucky estimator. Estimators: closed again.
- Running: `gen_flow_xl19_tlow_allfix3` (GPU 3, epoch 10 of 19), `gen_flow_l60c_ft19_allfix3` (GPU 5, epoch 18), `allfix3_l38_s1` (GPU 1, epoch 32 of 38), local `mountnet_v10` (v2 recipe + Embody as extra data, 60,000 steps), and on GPU 4 a check of multi-sample averaging for the flow members (`GEN_SAMPLE_AVG` 4 / 8), which was only ever tried on an S20 model.

**Addendum (2026-12-01, 01:04 ET) — multi-sample averaging for the flow members (sel, as scored / own-removed): helps one flow, not the ensemble.** `GEN_SAMPLE_AVG` = K samples per flow, 8 Euler steps each: the second-stage corrected-data flow alone 12.66 / 9.67 (K = 1) → 12.25 / 9.46 (K = 4) → 11.97 / 9.39 (K = 8); H5 with K = 4 for its two flows 11.46 / 9.05 (K = 1: 11.79 / 9.04). Averaging samples does for one flow what the ensemble already does for five models; inside the ensemble the offset-removed score does not move, and the 0.33 it gains as scored is a constant shift (the averaged pose is pulled toward the mean pose), which the rule of 29 November excludes. Not adopted.
- Two confirmation runs started on the free cards: `mountnet_v7_s2` (GPU 2; a second seed of the RoMo-trained estimator, to settle whether its per-recording advantage was the run or the recipe) and `gen_flow_l19_tlow_allfix3_s2` with its continuation queued (GPU 4; a second seed of the best single model).

**Addendum (2026-12-01, 02:41 ET) — warm-started flow done (sel, as scored / own-removed).** `gen_flow_l60c_ft19_allfix3` (H5's L flow member trained 19 more epochs on the corrected data; best val 0.03264 at epoch 18): alone 13.54 / 9.83; **H5 + it 11.61 / 8.77** (−0.27, the largest single addition); H5 with its L flow replaced by it 11.62 / 8.86 (a five-model ensemble 0.18 better than H5); H9 + it 11.36 / 8.67. In line with every other route: 8.66–8.77 is where the ensemble stops. Started on the freed GPU 5: `gen_flow_xl60c_ft19_allfix3`, the same warm start for H5's XL flow member, so that a same-size ensemble with both flows adapted to the corrected data can be scored.

**Addendum (2026-12-01, 06:06 ET) — `allfix3_l38_s1` and `mountnet_v10` done; per-recording pooling tracks the estimator's confidence, not its training data.**
- `allfix3_l38_s1` (corrected data, 38 epochs = twice the control's steps): sel early-SWA average (snapshots 6 / 13 / 19 + top-3) 13.30 / own-removed **9.83**, best checkpoint 13.03 / 10.11. Better than the three 19-epoch runs (10.30, 10.01, 9.98) and still inside the control band (9.73–10.17): three times the data with twice the steps does not make a better single L regressor on the selection participants.
- `mountnet_v10` (local; the v2 recipe with Embody added at half weight, 60,000 steps): synthetic val per-recording error 9.8 / 8.6 / 4.4. H5 on sel, as scored / own-removed: per participant 11.87 / 9.09 (v2 11.79 / 9.04, reproduced locally), **per recording 11.70 / 8.73**.
- **Per-recording own-removed score against the estimator's median reported sigma (wrists):** v7 (control + RoMo, 60k) sigma 5.9–6.1 → 8.77; v10 (control + Embody, 60k) 6.1–6.2 → 8.73; v2 (60k, three seeds) about 5.5 → 8.92–9.01; v9 (v7 recipe, 120k) 4.6 → 9.03; v8 (120k) 4.2 → 9.01; v6 (larger, 100k) 4.2 → 9.08. Per participant all of them give 9.02–9.09. So v7's advantage was not luck and not RoMo as such: the estimators that are less sure of their window estimates pool better within a recording, and longer training (lower synthetic error, smaller sigma) loses it. Yesterday's reading of v9 ("a property of that run") is corrected accordingly.
- Follow-up running: `mountnet.py apply --w_pow p` (new) raises the inverse-variance window weights to the power p when pooling (1 = as trained, 0 = unweighted). Sweep p = 0.5 / 0 per recording for v8, v9, v2, v7 (fig3 GPU 1) and v10, v2 (local), scored with H5 and constants removed. If flatter weights give the confident estimators the same gain, the input correction can be improved without changing any ensemble member — the kind of change that moves the constants least (H5 on v7 κ = 3 inputs: constant shift alone +0.03 on sel).

**Addendum (2026-12-01, 06:21 ET) — the weight exponent does nothing; the per-recording advantage is in the window estimates.** H5 on sel, per-recording pooling, own-removed, for p = 1 / 0.5 / 0: v7 8.77 / 8.76 / 8.76; v10 8.73 / 8.76 / 8.78; v2 8.94 / 8.97 / 9.01; v8 9.01 / 9.03 / 9.06; v9 9.03 / 9.03 / 9.05. Flattening or removing the confidence weights changes nothing (±0.03), so the hypothesis of the previous addendum is wrong: sigma is a symptom. What v7 and v10 share is extra motion data (RoMo, Embody) with the shorter 60,000-step schedule; the same data trained twice as long (v9) loses the advantage. The two pooled (`apply --ckpt v7,v10`): per recording 11.68 / **8.72**, κ = 3 11.70 / 8.80 — no better than either alone.
- Input-only budget on sel, H5 unchanged: 9.04 → 8.72–8.78 (as scored 11.79 → 11.68–11.72). `mountnet_v7_s2` (second seed of the v7 recipe) finishes within the half hour and is scored the same way, alone and pooled with v7 and v10.

**Addendum (2026-12-01, 07:05 ET) — `mountnet_v7_s2` confirms the per-recording advantage; the 3-IMU campaign is parked on the user's direction.**
- `mountnet_v7_s2` (second seed of the v7 recipe, control + RoMo, 60,000 steps; synthetic val per-recording error 9.6 / 8.3 / 4.3): H5 on sel per participant 11.74 / own-removed 9.03, **per recording 11.60 / 8.73**. Three independent 60,000-step estimators trained with extra motion data (v7 8.77, v7 seed 2 8.73, v10 with Embody 8.73) all show it; the three pooled per recording 11.65 / 8.71. Input-only budget with H5 unchanged: 9.04 → about 8.72 with constants removed, 11.79 → 11.60–11.72 as scored. Not run on the report participants.
- **Direction change (user, 06:35 ET):** explore scaling laws for six IMUs in the TransPose / PIP / DIP setting instead, on fig3 only → `autoresearch/SIX_IMU_SCALING.md`. The 3-IMU headline stays **11.79 / 12.38 / 12.25** (H5 + MountNet v2, per-wearer offline calibration without labels).
- 3-IMU runs still on fig3 at this point, stopped when the 6-IMU runs need their cards (checkpoints kept; `run_newdata.sh` resumes from `last.ckpt`): `gen_flow_xl19_tlow_allfix3` (epoch 14 of 19), `gen_flow_l19_tlow_allfix3_s2` (epoch 12 of 19, continuation queued), `gen_flow_xl60c_ft19_allfix3` (epoch 4 of 19), `mountnet_v11` (control + RoMo + Embody). The local `mountnet_v10_s2` was stopped at 06:55 when the user asked for fig3 only.
- Open 3-IMU items if the campaign is resumed: the input-only change above (three estimators agree; it moves no ensemble constants) is the one candidate not yet tried on the report participants; the two user decisions of 30 November (reporting SIP with constants removed; the output-offset alignment) are unanswered.
