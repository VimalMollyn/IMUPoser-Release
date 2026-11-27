# fig3: environment for the physics-tracking (PHC / Isaac Gym) test. Everything stays under $B/physimu, including a
# private HOME so no tool writes caches or dotfiles into the shared account home.
source /mnt/mx500-2/vimal_imuposer/env.sh
export P=$B/physimu
export HOME=$P/home XDG_CACHE_HOME=$P/home/.cache XDG_CONFIG_HOME=$P/home/.config MPLCONFIGDIR=$P/home/.mpl
export VIRTUAL_ENV=$P/venv38
export PATH="$VIRTUAL_ENV/bin:$PATH"
export WANDB_MODE=disabled
# user-space C++ toolchain + GL/OpenMP runtime (the box has no compiler and no libGL/libgomp): micromamba env "tc"
export MAMBA_ROOT_PREFIX=$P/mamba TC=$P/mamba/envs/tc
export CC=$TC/bin/x86_64-conda-linux-gnu-gcc CXX=$TC/bin/x86_64-conda-linux-gnu-g++
export PATH="$P/bin:$PATH"
export PYLIB=$B/tools/uv-python/cpython-3.8.20-linux-x86_64-gnu/lib
export LD_LIBRARY_PATH="$PYLIB:$TC/lib:$P/isaacgym/python/isaacgym/_bindings/linux-x86_64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH=$TC/include${CPATH:+:$CPATH}
