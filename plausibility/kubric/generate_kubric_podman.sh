#!/bin/bash
# Generate 100 scenes per violation type (700 total) using Podman (no sudo).
# Output: output/plausibility_v1/<violation_type>/00000/ … /00099/

set -e

VIOLATION_TYPES=(float grow color_change reverse multiply spawn phase_through)

NUM_SCENES=100
OUT_PREFIX=plausibility_v1
FRAME_END=60
FRAME_RATE=12
RESOLUTION=256

mkdir -p logs

for VT in "${VIOLATION_TYPES[@]}"; do
    echo ""
    echo "============================================================"
    echo "Generating: $VT  ($NUM_SCENES scenes)"
    echo "============================================================"

    podman run --rm \
        --device /dev/nvidia0 \
        --device /dev/nvidiactl \
        --device /dev/nvidia-uvm \
        --device /dev/nvidia-uvm-tools \
        --user "$(id -u):$(id -g)" \
        -e HOME=/work \
        -e PYTHONUSERBASE=/tmp/pylocal \
        -e KUBRIC_USE_GPU=1 \
        -v /opt/nvidia-driver/lib/libcuda.so.1:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
        -v /opt/nvidia-driver/lib/libcuda.so:/usr/lib/x86_64-linux-gnu/libcuda.so:ro \
        -v /opt/nvidia-driver/lib/libnvidia-ml.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:ro \
        -v "$PWD":/work \
        -w /work \
        docker.io/kubricdockerhub/kubruntu bash -lc \
        "python3 -m pip install -q --user --no-cache-dir imageio-ffmpeg pillow 'matplotlib<3.9' 'numpy<2' && \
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
