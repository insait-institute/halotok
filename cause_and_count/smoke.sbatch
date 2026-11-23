#!/bin/bash
# CPU-only. Runs under Blender's bundled python (numpy + the pybullet wheel in pylib/),
# so no conda env and no ensure_env copy is needed.
#SBATCH --job-name=t2-smoke
#SBATCH --partition=batch,no-preempt,non-reserved
#SBATCH --constraint=region-eu
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
PY=$HOME/vidpairs/tools/blender/4.5/python/bin/python3.11
cd ~/Qwen3-VL/dataset_tasks2_code
echo "node=$(hostname)"
for args in "$@"; do
  $PY ${GEN:-gen_collide.py} $args --split smoke --threads 16 2>&1 | grep -v "^b3\|startThreads\|argv\|build time"
done
