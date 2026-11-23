#!/bin/bash
#SBATCH --job-name=t2-prev
#SBATCH --partition=batch,no-preempt,non-reserved
#SBATCH --constraint=region-eu
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
PY=$HOME/vidpairs/tools/blender/4.5/python/bin/python3.11
cd ~/Qwen3-VL/dataset_tasks2_code
$PY gen_collide.py --seed 4000 --level 4 --split prev --threads 16 --preview 0,20,60 2>&1 | grep -E "PREVIEW|REJECT|Error"
$PY gen_collide.py --seed 1002 --level 1 --split prev --threads 16 --preview 0,20,60 2>&1 | grep -E "PREVIEW|REJECT|Error"
$PY gen_count.py --seed 80000 --level 4 --split prev --threads 16 --preview 0,30,80 2>&1 | grep -E "PREVIEW|REJECT|Error"
$PY gen_count.py --seed 40001 --level 2 --split prev --threads 16 --preview 0,30,80 2>&1 | grep -E "PREVIEW|REJECT|Error"
