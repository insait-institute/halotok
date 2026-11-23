#!/bin/bash
#SBATCH --job-name=t2-dbg
#SBATCH --partition=batch,no-preempt,non-reserved
#SBATCH --constraint=region-eu
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x_%j.out
PY=$HOME/vidpairs/tools/blender/4.5/python/bin/python3.11
cd ~/Qwen3-VL/dataset_tasks2_code
export KEEP_REJECTED=1
$PY gen_collide.py --seed 1000109 --level 2 --split dbg --threads 16 2>&1 | grep -E "^OK|^REJECT" | cut -c1-200
$PY gen_collide.py --seed 1000107 --level 4 --split dbg --threads 16 2>&1 | grep -E "^OK|^REJECT" | cut -c1-200
