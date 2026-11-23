# Plausibility, Kubric categories

The eleven object-level violations of the Plausibility benchmark (`color_change`, `resize`, `substitute`, `disappear`, `spawn`, `multiply`, `teleport`, `float`, `jitter`, `exchange`, `wrong_direction`) are rendered with [Kubric](https://github.com/google-research/kubric) from its scanned household objects (GSO) on HDRI backgrounds, at 256x256, 60 frames, 12 fps. Every scene is a matched pair: `rgb_real.mp4` is the PyBullet simulation as it happened, `rgb_implausible.mp4` is the same scene with one violation injected, and both come with per-frame segmentation masks and a `metadata.json` naming the violation, its time and the object involved.

## Running the generator

The generator runs inside the Kubric container. The released sets used the stock image `docker.io/kubricdockerhub/kubruntu` with Podman:

```
podman run --rm --userns=keep-id -e HOME=/work -e PYTHONUSERBASE=/tmp/pylocal \
  -e RENDER_THREADS=16 -e PYTHONHASHSEED=0 -e SAVE_SEG=1 -e CAMERA_MOTION=static \
  -v "$PWD":/work -w /work docker.io/kubricdockerhub/kubruntu bash -lc \
  "python3 -m pip install -q --user imageio-ffmpeg pillow && \
   python3 generate_kubric_plausibility.py --violation_type teleport --out_prefix plausibility_v2 \
     --num_scenes 25 --start_index 0 --frame_end 60 --frame_rate 12 --resolution 256"
```

`--violation_type` picks the category, `--num_scenes` and `--start_index` the scene indices (the seed is a function of index and category), `--objects_split test --backgrounds_split test` draws from held-out GSO objects and HDRI backgrounds (the test set never reuses a training asset). Output goes to `output/<out_prefix>/<category>/<index>/`.

- `slurm/gen_train_v2.sbatch`, `slurm/gen_train_v2_chunk.sbatch`, `slurm/gen_test_v2.sbatch` are the Slurm jobs that produced the training and test sets (one category per job).
- `generate_kubric_all.sh`, `generate_kubric_podman.sh`, `generate_kubric_test_extra.sh` are plain shell loops over categories for a single machine.
- `Dockerfile.gpu` and `build_kubric_gpu.sh` build a CUDA-enabled Kubric image. The released sets were rendered on CPUs with the stock image, so this is optional.

## Training questions

`generate_kubric_qa.py` writes four question-answer pairs per clip with Gemini, from four frames of the clip and the simulator's facts in `metadata.json`. It talks to an OpenAI-compatible gateway and reads the credentials from the environment (`OPENAI_API_KEY`, `MODEL_ID`, and the gateway's `CF_USER_ID`, `CF_PROJECT_ID`). `slurm/caption_v2.sbatch` runs it per category. The simulator's description, not the generated text, is the ground truth.
