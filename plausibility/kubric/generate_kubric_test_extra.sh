#!/bin/bash
# Generate 50 extra test scenes per violation type (starting from index 25).
# Output: output/plausibility_test/<violation_type>/00025/ … /00074/
#
# Usage:
#   ./generate_kubric_test_extra.sh

set -e

CONTAINER_CMD="podman"

VIOLATION_TYPES=(float grow color_change wrong_direction multiply spawn disappear teleport jitter)

NUM_SCENES=50
START_IDX=25
OUT_PREFIX=plausibility_test
FRAME_END=60
FRAME_RATE=12
RESOLUTION=384

mkdir -p logs

for VT in "${VIOLATION_TYPES[@]}"; do
    echo ""
    echo "============================================================"
    echo "Generating: $VT  ($NUM_SCENES scenes, starting at $START_IDX)"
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
           --start_index ${START_IDX} \
           --frame_end ${FRAME_END} \
           --frame_rate ${FRAME_RATE} \
           --resolution ${RESOLUTION}" \
        2>&1 | tee logs/gen_test_extra_${VT}.log

    echo "Done: $VT"
done

echo ""
echo "============================================================"
echo "All done! 450 extra scenes in output/${OUT_PREFIX}/"
echo "============================================================"
