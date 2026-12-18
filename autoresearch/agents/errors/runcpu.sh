#!/bin/bash
# Team "errors": run one CPU-only analysis job of ours on fig3 (at most 16 threads, niced).  Writes only under $B/agents/errors.
#   runcpu.sh <script.py> [args...]
source /mnt/mx500-2/vimal_imuposer/env.sh
A="$B/agents/errors"; cd "$REPO" || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 NUMEXPR_NUM_THREADS=16 ERR_DIR="$A"
exec 8> "$A/.lockcpu"; flock 8
CUDA_VISIBLE_DEVICES="" nice -n 10 uv run --no-sync python "$@"
