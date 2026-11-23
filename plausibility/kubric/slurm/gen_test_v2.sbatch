#!/bin/bash
# v2 TEST set: 25 scenes per violation type (11 types = 275 scene-pairs).
#
# Two deliberate differences from the training set:
#   1. HELD-OUT assets + backgrounds (--objects_split/--backgrounds_split test).
#      v1's test set reused the TRAIN pool (450/452 assets and 173/174 HDRIs
#      overlapped training), so it only varied the seed. This makes the test set
#      a genuine generalisation check on objects never seen in training.
#   2. START=1000, so scene seeds cannot collide with training's 0..239
#      (seed = f(index, violation_type)).
# Same as training otherwise: static camera, GT segmentation, GT depth/poses.
#SBATCH --job-name=gen-test-v2
#SBATCH --partition=batch
#SBATCH --constraint=region-eu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -uo pipefail
cd ~/Qwen3-VL
IMG=docker.io/kubricdockerhub/kubruntu
TYPE=${TYPE:?set TYPE}
NUM=${NUM:-25}
START=${START:-1000}
OUT=${OUT:-plausibility_v2_test}

echo "[$(date)] node=$(hostname) TEST type=$TYPE start=$START num=$NUM out=$OUT (held-out assets)"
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
     --objects_split test --backgrounds_split test \
     --frame_end 60 --frame_rate 12 --resolution 256" \
  || echo "!!! $TYPE FAILED"

echo "[$(date)] $TYPE -> $(find output/$OUT/$TYPE -name metadata.json 2>/dev/null | wc -l) scenes, $(find output/$OUT/$TYPE -name 'segmentation_*.npz' 2>/dev/null | wc -l) masks"
