#!/bin/bash
# Cups production. 2-cup and 3-cup counts are assigned by array index, not sampled, so
# the split is exact rather than approximate:
#   tasks   0- 99  -> CUPS_N=2   (target 80 accepted)
#   tasks 100-299  -> CUPS_N=3   (target 160 accepted)
# 25% headroom over the targets absorbs the gate rejections; trim at assembly.
#
#   sbatch --array=0-299%14 --export=ALL,SPLIT=train,SEED_BASE=400000 src/gen_cups.sbatch
#
#SBATCH --job-name=gen-cups
#SBATCH --partition=batch,no-preempt
#SBATCH --constraint=region-eu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -uo pipefail
cd ~/vidpairs/src
BL=$HOME/vidpairs/tools/blender/blender
SPLIT=${SPLIT:?set SPLIT=train|test}
seed=$(( ${SEED_BASE:?set SEED_BASE} + SLURM_ARRAY_TASK_ID ))
# Every Nth task is 2-cup, the rest 3-cup -- exact quotas AND interleaved, so both
# counts appear in the first minutes. Blocked (0..99 then 100..299) would have run 100
# two-cup tasks before the first three-cup one, hiding any 3-cup problem for an hour.
if [ $(( SLURM_ARRAY_TASK_ID % ${N2_EVERY:-3} )) -eq 0 ]; then export CUPS_N=2; else export CUPS_N=3; fi
OUT=$HOME/vidpairs/out/cups_${SPLIT}
echo "[$(date)] node=$(hostname) seed=$seed cups=$CUPS_N split=$SPLIT"
# Both branches in one task: a half pair silently unbalances the split.
for mode in 0 1; do
  tag=$([ "$mode" = "1" ] && echo impl || echo plaus)
  env VIDPAIRS_ROOT=$HOME/vidpairs IMPL_MODE=$mode \
    "$BL" -b -noaudio --factory-startup -t $SLURM_CPUS_PER_TASK \
    --python cups_pairgen.py -- \
    --seed "$seed" --out "$OUT/$tag" --samples ${SAMPLES:-40} \
    > $HOME/vidpairs/logs/cupsgen_${SPLIT}_${seed}_${tag}.log 2>&1
  grep -aoE "\[cups\] (OK|REJECT|BUILD FAIL)[^\$]*" \
    $HOME/vidpairs/logs/cupsgen_${SPLIT}_${seed}_${tag}.log | tail -1 | sed 's/^/    /'
done
echo "[$(date)] done $seed"
