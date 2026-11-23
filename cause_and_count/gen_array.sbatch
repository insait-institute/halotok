#!/bin/bash
# One scene per array task, CPU only (physics + Cycles CPU render), no conda env needed.
# With SEED_BASE the level cycles 1..4 with the task index; with SEED_LIST (preselect.py)
# each line gives the seed and its level.
#
#   sbatch --array=0-71%24 --export=ALL,FAMILY=collide,SPLIT=pilot,SEED_BASE=1000000 gen_array.sbatch
#   or SEED_LIST=seeds/collide_pilot.txt (from preselect.py) instead of SEED_BASE
#   FAMILY = collide | collide_predict | count
#
# Seed blocks (disjoint): see preselect.py. family base collide 10M / collide_predict 20M /
# count 30M, + split offset pilot 0 / train 1M / test 2M, + level * 100000. The small
# 1000000-3000xxx seeds were used only for the throwaway demo split.
#SBATCH --job-name=t2-gen
#SBATCH --partition=batch,no-preempt,non-reserved
#SBATCH --constraint=region-eu
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=logs/t2gen/%x_%A_%a.out
PY=$HOME/vidpairs/tools/blender/4.5/python/bin/python3.11
cd ~/Qwen3-VL/dataset_tasks2_code
if [ -n "${SEED_LIST:-}" ]; then        # "seed level" per line, from preselect.py
  read seed level < <(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$SEED_LIST")
else
  seed=$(( ${SEED_BASE:?} + SLURM_ARRAY_TASK_ID ))
  level=$(( 1 + SLURM_ARRAY_TASK_ID % 4 ))
fi
case "${FAMILY:?}" in
  collide)         GEN="gen_collide.py" ;;
  collide_predict) GEN="gen_collide.py --predict" ;;
  count)           GEN="gen_count.py" ;;
  count_hidden)    GEN="gen_count.py --hidden" ;;
esac
export COUNT_DESIGN=${COUNT_DESIGN:-v1}
echo "[$(date +%T)] $(hostname) $FAMILY seed=$seed level=$level design=$COUNT_DESIGN"
$PY $GEN --seed $seed --level $level --split ${SPLIT:?} --threads $SLURM_CPUS_PER_TASK \
    --samples ${SAMPLES:-32} 2>&1 | grep -v "^b3\|startThreads\|argv\|build time"
echo "[$(date +%T)] done"
