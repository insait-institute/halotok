#!/bin/bash
#SBATCH --job-name=shat2
#SBATCH --output=logs/sh_%A_%a.out
#SBATCH --partition=all
#SBATCH --reservation=meta-colab
#SBATCH --qos=background
#SBATCH --gres=gpu:l4-24g:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=24:00:00
ROOT=$HOME/vidpairs
SEED=$(( ${BASE:-12000000} + SLURM_ARRAY_TASK_ID ))
env VIDPAIRS_ROOT="$ROOT" "$ROOT/tools/blender/blender" -b -noaudio --factory-startup \
  --python "${GEN:-$ROOT/src/shatter_pairgen.py}" -- --seed "$SEED" \
  --out "${OUT:-$ROOT/out/prod_shatter2}" --samples "${SAMPLES:-64}" ${EXTRA:-} 2>&1 \
  | grep -oE "\[shatter\].*|OK seed.*|REJECT.*|Traceback|Error: [A-Z].*"
exit 0
