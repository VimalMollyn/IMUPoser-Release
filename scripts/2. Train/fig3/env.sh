# fig3 (paan@128.2.2.212) environment for the IMUPoser RoMo-pretraining runs. Source this in every remote script.
# Everything lives under ONE directory on the empty /mnt/mx500-2 SSD (uv, its cache, its Python, the venv, data,
# checkpoints) so nothing lands in the account's home or dotfiles and cleanup is a single directory.
export B=/mnt/mx500-2/vimal_imuposer
export PATH="$B/tools:$PATH"
export UV_CACHE_DIR="$B/tools/uv-cache" UV_PYTHON_INSTALL_DIR="$B/tools/uv-python"
export IMUPOSER_DATA_DIR="$B/imuposer_data"
export IMUPOSER_SHARD_DIR="$B/imuposer_data/shards_processed_imuposer_25fps"
export OUT_DIR="$B/imuposer_data/ckpt_newdata"
export ROMO_DIR="$B/imuposer_data/raw/romo_smpl/data" ROMO_SHARD_STORE="$IMUPOSER_SHARD_DIR"
export WANDB_MODE=offline          # no credentials on this machine: W&B logs stay local
export REPO="$B/IMUPoser-Release"
# index GPUs like nvidia-smi does (PCI order): 2,4 = RTX 2080 Ti | 1,3,5 = GTX 1080 Ti | 0 = GTX 1080
export CUDA_DEVICE_ORDER=PCI_BUS_ID
