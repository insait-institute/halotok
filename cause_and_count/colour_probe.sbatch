#!/bin/bash
# Render frame 0 of a few scenes at several exposures and report the on-screen colour per name.
#SBATCH --job-name=t2-colour
#SBATCH --partition=batch,no-preempt,non-reserved
#SBATCH --constraint=region-eu
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
PY=$HOME/vidpairs/tools/blender/4.5/python/bin/python3.11
cd ~/Qwen3-VL/dataset_tasks2_code
for ev in -0.4 -0.8 -1.2; do
  for s in "10100001 1" "10200005 2" "40300029 3"; do
    set -- $s
    G=gen_collide.py; [ $1 -ge 40000000 ] && G="gen_count.py --hidden"
    RENDER_EXPOSURE=$ev $PY $G --seed $1 --level $2 --split cprobe_$ev --threads 16 --preview 0,40 2>&1 | grep -E "^PREVIEW|^REJECT" | cut -c1-120
  done
done
$PY colour_probe.py ~/Qwen3-VL/dataset_tasks2_work/*/cprobe_*
