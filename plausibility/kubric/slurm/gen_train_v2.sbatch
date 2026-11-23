#!/bin/bash
# Regenerate the FULL training set (v2) with:
#   * exact per-object Kubric segmentation (SAVE_SEG=1) — replaces approximate
#     SAM2 masks, which only matched the expected object count 84% of the time
#   * teleport destinations forced ON SCREEN and clear of other objects, so a
#     teleport is no longer pixel-confusable with a disappear
#   * `resize` (was `grow`: it always did grow OR shrink) and two new identity
#     violations: `substitute` (object becomes a different object) and
#     `exchange` (two objects trade appearances in place)
#   * target-visibility metadata read back off the segmentation
#   * CAMERA FIXED (CAMERA_MOTION=static) for clean baselines: camera motion adds
#     global image motion that confounds the token-geometry probes, and it also
#     made the teleport in-frame guarantee only approximate (the geometry is
#     computed from the camera's initial pose). Static => the guarantee is exact.
# 11 types x 240 scenes = 2640 scene-pairs. PYTHONHASHSEED=0 => reproducible.
# PLACEMENT: constraint=region-eu covers sof1 AND gcp-eu1, which share the
# filesystem holding this repo. msp3 is region-us with SEPARATE storage, so an
# msp run needs the generator synced there first (see gen_train_v2_msp.sbatch).
# Kubric assets come from gs://kubric-public, so no asset syncing is needed.
# hala/a6000 is debug-only (short jobs) and must not be used for these renders.
# Shard with TYPE + START/NUM.
#SBATCH --job-name=gen-train-v2
#SBATCH --partition=batch
#SBATCH --constraint=region-eu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -uo pipefail
cd ~/Qwen3-VL
IMG=docker.io/kubricdockerhub/kubruntu
TYPE=${TYPE:?set TYPE}
NUM=${NUM:-240}
START=${START:-0}
OUT=${OUT:-plausibility_v2}

echo "[$(date)] node=$(hostname) type=$TYPE start=$START num=$NUM out=$OUT"
podman image exists "$IMG" || { echo "pulling $IMG ..."; podman pull "$IMG" || exit 1; }

podman run --rm --userns=keep-id \
  -e HOME=/work -e PYTHONUSERBASE=/tmp/pylocal \
  -e RENDER_THREADS="${SLURM_CPUS_PER_TASK:-16}" -e PYTHONHASHSEED=0 \
  -e SAVE_SEG=1 -e SAVE_SIGNALS=1 -e CAMERA_MOTION=${CAMERA_MOTION:-static} \
  -v "$PWD":/work -w /work "$IMG" bash -lc \
  "python3 -m pip install -q --user --no-cache-dir imageio-ffmpeg pillow && \
   /usr/bin/python3 generate_kubric_plausibility.py \
     --violation_type $TYPE --out_prefix $OUT \
     --num_scenes $NUM --start_index $START \
     --frame_end 60 --frame_rate 12 --resolution 256" \
  || echo "!!! $TYPE FAILED"

echo "[$(date)] $TYPE -> $(find output/$OUT/$TYPE -name metadata.json 2>/dev/null | wc -l) scenes, $(find output/$OUT/$TYPE -name 'segmentation_*.npz' 2>/dev/null | wc -l) masks"
