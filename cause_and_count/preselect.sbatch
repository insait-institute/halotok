#!/bin/bash
# Physics-only seed selection (CPU). FAMILY, SPLIT, PER_LEVEL from --export.
#SBATCH --job-name=t2-presel
#SBATCH --partition=batch,no-preempt,non-reserved
#SBATCH --constraint=region-eu
#SBATCH --cpus-per-task=48
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
PY=$HOME/vidpairs/tools/blender/4.5/python/bin/python3.11
cd ~/Qwen3-VL/dataset_tasks2_code
$PY preselect.py --family $FAMILY --split $SPLIT --per-level $PER_LEVEL --procs $SLURM_CPUS_PER_TASK \
    --out seeds/${FAMILY}_${SPLIT}.txt 2>&1 | grep -v "^b3\|startThreads\|argv\|build time"
