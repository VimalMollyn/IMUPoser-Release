# Physics-tracked virtual IMU (PHC+ on Isaac Gym)

Idea (2026-11-26): re-perform video-estimated motion (RoMo) with a pretrained physics tracker, then run our unchanged
virtual-IMU pipeline on the simulated motion, so the training pairs are physically valid and self-consistent.
Results and numbers: `autoresearch/NEWDATA_RESULTS.md` section 22.

## Where it runs
fig3, everything under `/mnt/mx500-2/vimal_imuposer/physimu` (`$P`): `env_phys.sh` (source it), `venv38` (Python 3.8, torch
2.4.1+cu121, numpy 1.23.5), `isaacgym/` (Preview 4, public tarball), `PHC/` (github.com/ZhengyiLuo/PHC, master), `mamba/envs/tc`
(user-space g++ / libGL / libgomp / libxcrypt: the box has no compiler), `ProtoMotions/` + `venv38pm` (v3.1, comparison only).

Install gotchas, in order met: `chumpy` needs `pip install --no-build-isolation`; pin `numpy==1.23.5`; `opencv-python-headless`
instead of `opencv-python` (no libGL); Isaac Gym's `gymtorch` needs a C++ compiler and `crypt.h` (micromamba `gxx_linux-64`,
`libxcrypt`, `CPATH`); `LD_LIBRARY_PATH` must hold uv's `libpython3.8.so`; only the male SMPL model is on disk, copied as
`data/smpl/SMPL_{NEUTRAL,MALE,FEMALE}.pkl`; PHC and SMPLSim hard-code `/tmp/smpl` (sed to `$P/tmp/smpl`); ProtoMotions needs
`graphics_device_id = -1` when headless (segfault otherwise).

## Files
- `patch_phc_v2.py` — opt-in batch recorder for PHC (`PHC_DUMP_DIR`): body position + rotation after every physics step (60 Hz).
- `romo_to_phc.py` — one RoMo parquet shard -> PHC motion pickle (the clips our kinematic converter kept).
- `romophys_worker.sh` — per-GPU worker: shard -> PHC `phc_comp_3` (1,024 envs) -> `../romophys_convert.py` -> `ROMOPHYS_*` shard.
- `convert_clip.py`, `pick_clip.py`, `extract_clip.py` — single-clip tools (the first RoMo test motion).
- `sim_to_imu.py` — simulated bodies -> SMPL pose -> our virtual IMU; kinematic-vs-physics statistics for one clip.
- `tc_prepare.py`, `tc_degrade.py`, `tc_compare.py` — ground-truth check on TotalCapture (real Xsens IMU): clean mocap, a
  RoMo-like degradation (1 Hz low-pass + 0.1 deg / 0.5 mm jitter), and the comparison against the real sensors.
- `pm_prepare.py`, `patch_pm.py`, `pm_split.py` — the same clips through ProtoMotions' SMPL tracker.
- `shard_stats.py` — signal statistics of a kinematic and a physics shard on the same clips.

## One shard by hand
```bash
source /mnt/mx500-2/vimal_imuposer/physimu/env_phys.sh; cd $P/PHC
python $P/work/romo_to_phc.py <shard.parquet> <ROMO_x/romo_index.json> $P/work/x.pkl
CUDA_VISIBLE_DEVICES=<gpu> PHC_DUMP_DIR=$P/work/dump_x python phc/run_hydra.py learning=im_mcp_big exp_name=phc_comp_3 \
  env=env_im_getup_mcp robot=smpl_humanoid env.zero_out_far=False robot.real_weight_porpotion_boxes=False env.num_prim=3 \
  env.motion_file=$P/work/x.pkl "env.models=['output/HumanoidIm/phc_3/Humanoid.pth']" env.num_envs=1024 headless=True im_eval=True epoch=-1 test=True
# then, in the repo env:  uv run python "scripts/1. Preprocessing/romophys_convert.py" --dump_dir $P/work/dump_x --name ROMOPHYS_x --index <...>
```
