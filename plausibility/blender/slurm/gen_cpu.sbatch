#!/bin/bash
# Generation on CPU. No GPU requested at all.
#
# The cluster has 2 free GPUs of 160 and 1290 free CPUs, and my jobs sit at the bottom of
# the priority list -- so a GPU job waits days while a CPU job starts now. Cycles renders
# on CPU perfectly well; it is slower per frame, and vastly faster than not running.
#
# This is the same move that unstuck pour when the idle-GPU reaper was killing it, and it
# applies for the same underlying reason: nothing here needs a GPU except the render, and
# the render does not need one either.
#
# configure_render already falls back to CPU when no OPTIX device is present, and the
# OptiX denoiser is swapped for OpenImageDenoise on that path.
#SBATCH --job-name=gen-cpu
#SBATCH --partition=batch
#SBATCH --constraint=region-eu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%A_%a.out
set -uo pipefail
cd ~/vidpairs/src
BL=$HOME/vidpairs/tools/blender/blender
KIND=${KIND:?set KIND=turntable|cloth|ramp|mirror|box|slot|brick}
SPLIT=${SPLIT:-train}
SAMPLES=${SAMPLES:-32}
seed=$(( ${SEED_BASE:-70000} + SLURM_ARRAY_TASK_ID ))
case "$KIND" in
  turntable) S=turntable_pairgen.py ;;
  cloth)     S=cloth_pairgen.py ;;
  ramp)      S=ramp_pairgen.py ;;
  mirror)    S=mirror_reflect.py ;;
  box)       S=box_pairgen.py ;;
  slot)      S=slot_pairgen.py ;;
  brick)     S=brick_pairgen.py ;;
  *) echo "unknown KIND=$KIND"; exit 1 ;;
esac
if [ "$KIND" = "mirror" ]; then
  env VIDPAIRS_ROOT=$HOME/vidpairs IMPL_MODE=1 \
    "$BL" -b -noaudio --factory-startup --python "$S" -- \
    --seed "$seed" --out "$HOME/vidpairs/out/${KIND}_${SPLIT}" --samples "$SAMPLES" \
    > /tmp/cpu_${KIND}_${seed}.log 2>&1
  grep -aoE "(OK|REJECT|BUILD FAIL)[^$]*" /tmp/cpu_${KIND}_${seed}.log | tail -1 | sed "s/^/    /"
else
  for mode in 0 1; do
    tag=$([ "$mode" = "1" ] && echo impl || echo plaus)
    env VIDPAIRS_ROOT=$HOME/vidpairs IMPL_MODE=$mode \
      "$BL" -b -noaudio --factory-startup --python "$S" -- \
      --seed "$seed" --out "$HOME/vidpairs/out/${KIND}_${SPLIT}/$tag" --samples "$SAMPLES" \
      > /tmp/cpu_${KIND}_${seed}_${tag}.log 2>&1
    grep -aoE "\[(turntable|cloth|ramp|box|slot|brick)\] (OK|REJECT|BUILD FAIL)[^$]*" \
      /tmp/cpu_${KIND}_${seed}_${tag}.log | tail -1 | sed "s/^/    /"
  done
fi
echo "[$(date)] cpu $KIND $SPLIT seed $seed done"
