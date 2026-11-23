#!/bin/bash
# Generate 100 scenes per violation type (700 total).
# Runs one container at a time (sequential — shared GPU).
# Output: output/plausibility_v1/<violation_type>/00000/ … /00099/
#
# Usage:
#   ./generate_kubric_all.sh           # auto-detects podman or docker
#   RUNTIME=podman ./generate_kubric_all.sh
#   RUNTIME=docker ./generate_kubric_all.sh

set -e

CONTAINER_CMD="podman"

# ── Config ───────────────────────────────────────────────────────────────────
VIOLATION_TYPES=(float grow color_change reverse multiply spawn phase_through)

NUM_SCENES=100
OUT_PREFIX=plausibility_v1
FRAME_END=60
FRAME_RATE=12
RESOLUTION=256

mkdir -p logs

# ── Generate ─────────────────────────────────────────────────────────────────
for VT in "${VIOLATION_TYPES[@]}"; do
    echo ""
    echo "============================================================"
    echo "Generating: $VT  ($NUM_SCENES scenes)"
    echo "============================================================"

    $CONTAINER_CMD run --rm \
        --gpus all \
        --user "$(id -u):$(id -g)" \
        -e HOME=/work \
        -v "$PWD":/work \
        -w /work \
        docker.io/kubricdockerhub/kubruntu bash -lc \
        "python3 -m pip install -q --user --no-cache-dir imageio-ffmpeg pillow && \
         /usr/bin/python3 generate_kubric_plausibility.py \
           --violation_type ${VT} \
           --out_prefix ${OUT_PREFIX} \
           --num_scenes ${NUM_SCENES} \
           --frame_end ${FRAME_END} \
           --frame_rate ${FRAME_RATE} \
           --resolution ${RESOLUTION}" \
        2>&1 | tee logs/gen_${VT}.log

    echo "Done: $VT"
done

echo ""
echo "============================================================"
echo "All done! 700 scenes in output/${OUT_PREFIX}/"
echo "============================================================"
