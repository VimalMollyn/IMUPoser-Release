# Scaling laws for six IMUs (TransPose / PIP / DIP setting)

Started 2026-12-01 on the user's direction ("maybe the thing we are realising is only valid for the 3 imu case … start
exploring the scaling laws for 6 imus instead? same setting as transpose, pip, dip etc."; "do this all only on fig3").
Everything here runs on fig3 (`/mnt/mx500-2/vimal_imuposer`): data, training, evaluation.

## Setting

- **Sensors:** left / right forearm, left / right lower leg, head, pelvis (TransPose's vertex mask
  [1961, 5424, 1176, 4662, 411, 3021] and joint mask [18, 19, 4, 5, 15, 0]), 60 fps.
- **Training data:** synthetic IMUs from AMASS, TransPose's 20 sets, generated as in its `preprocess.py` (frame aligned to
  DIP, SMPL male model, accelerations from the sensor vertices by a central difference over ±4 frames).
- **Test data, real sensors:** DIP-IMU test split (s_09, s_10; 18 sequences after the one TransPose also discards for NaN,
  0.24 h) and TotalCapture (the DIP authors' real-IMU files, 45 takes, 0.82 h; sensor order and acceleration-bias removal as
  TransPose). DIP-IMU train (s_01–s_08, 40 sequences, 1.10 h) is kept for the fine-tuning step of the protocol.
- **Input / output (TransPose):** leaf-sensor accelerations and orientations relative to the pelvis sensor in its frame,
  accelerations / 30 (72 numbers per frame); output = rotations of the 15 reduced joints relative to the root (6D); root
  from the pelvis sensor; feet and hands identity.
- **Metrics (TransPose's evaluator; root and ignored joints identity in prediction and label):** SIP error (°), angular
  error (°, all joints, global), positional error (cm, root-aligned), mesh error (cm), jitter (100 m/s³).
- **Model:** a bidirectional transformer over a 120-frame (2 s) window, predictions of overlapping windows averaged;
  width, depth and heads are the scaling variable. AdamW, cosine schedule, plain 6D regression loss.

## Deviations from the published setting (stated, not hidden)

- The models here are **offline** (they see 2 s of past and future); TransPose and PIP report online numbers with a few
  frames of look-ahead, and TransPose also an offline variant.
- **Zero-shot from synthetic data first**; the published protocol also fine-tunes on DIP-IMU train, which is run as a
  separate second number.
- The TotalCapture files carry no translation here, so the acceleration bias is removed against a root-fixed body
  (TransPose uses the official translation); pose metrics do not depend on translation.
- AMASS sets in SMPL-X format (not among the 20) get the mean body shape.

## Checks done before any run

- Evaluator with the ground-truth targets as predictions: SIP / angular / positional / mesh error exactly 0 on both test
  sets. A T-pose prediction: DIP SIP 50.2° / angular 44.6° / positional 22.0 cm; TotalCapture 47.1° / 43.3° / 22.8 cm.
- Pelvis sensor against the labelled root orientation: 1.6° (DIP), 6.2° (TotalCapture).
- Jitter of the labels themselves under this formula: 12.1 (DIP), 3.7 (TotalCapture).

## Files

- `scripts/1. Preprocessing/six_imu_preprocess.py` — `amass | dip | tc` → `imuposer_data/six60/`.
- `scripts/2. Train/six_imu.py` — `train` / `eval`; `--d --layers --heads --ff` (model), `--frac` (nested subsets of the
  training sequences; a fixed 2 % is the synthetic validation set at every fraction), `--steps`, `--init` (fine-tuning).
- `scripts/2. Train/fig3/six_run.sh` — chain of runs on one GPU; `scripts/3. Evaluation/six_table.py` — results table.

## Plan (user, 1 December: "start with amass as the base. then add nymeria. add the other bones seed, the new meta data I gave you and so on. I'm not convinced yet that more data doesn't help")

The data axis is the main question. Ladder, every step at 60 fps in the same sensor layout, labels brought to the AMASS
convention with the constants fitted on 28 November (`label_fix_v3_all.json`), each checked with the AMASS-only model as a
probe before it is trained on:

| step | training data | hours at 60 fps | source on fig3 | state (07:30 ET, 1 Dec) |
|---|---|---|---|---|
| 0 | AMASS, TransPose's 20 sets | 49.9 (TransPose's own filter keeps about 38: it drops the 100 fps sets KIT and EKUT) | `raw/amass` | converted, runs training |
| 1 | + Nymeria | about 225 | `raw/nymeria50` (50 fps copies; the 240 fps originals need fresh download links, the stored ones expired on 4 October) | copying, converter written |
| 2 | + BONES-SEED (all 144 h of originals, and the cleaned 59 h subset as a variant) | 144 | raw archive still on the local machine (45 GB) | to copy and convert |
| 3 | + Embody 3D (Meta) | about 500 | `raw/embody3d` | converter to adapt |
| 4 | + RoMo (video-estimated) and further sets | about 1,000 | `raw/romo_smpl` | converter to adapt |

At every step: the same model sizes, the same number of optimizer steps and windows per step, the same fixed synthetic
validation sequences (2 % of AMASS) and the two real test sets. Model-size scaling at step 0 and data-fraction scaling inside
AMASS (1/64, 1/16, 1/4, 1) give the base curves.

## Results

(first runs started 07:35 ET on 1 December; document written at 07:04 ET on 2026-12-01)
