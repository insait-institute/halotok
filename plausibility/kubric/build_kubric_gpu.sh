#!/bin/bash
# Build GPU-enabled Kubric image using Podman.
# Uses Dockerfile.gpu — one-time build, takes ~30-60 min.
#
# Usage:
#   bash build_kubric_gpu.sh
#
# Then update generate_kubric_podman.sh to use: kubric-gpu:latest

set -e

IMAGE_NAME="kubric-gpu:latest"

echo "============================================================"
echo "Building GPU-enabled Kubric image: $IMAGE_NAME"
echo "============================================================"
echo ""


podman build \
    --layers \
    -t "$IMAGE_NAME" \
    -f Dockerfile.gpu \
    . \
    2>&1 | tee logs/build_kubric_gpu.log

echo ""
echo "============================================================"
echo "Done! Image: $IMAGE_NAME"
echo ""
echo "Now update generate_kubric_podman.sh:"
echo "  sed -i 's|docker.io/kubricdockerhub/kubruntu|$IMAGE_NAME|' generate_kubric_podman.sh"
echo "============================================================"
