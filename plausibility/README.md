# Plausibility generator

The Plausibility benchmark is 20 categories of physics violation, every scene a matched pair of clips (plausible and implausible) with per-frame object masks. The released dataset is at https://huggingface.co/datasets/INSAIT-Institute/halotok-plausibility. Two renderers produce it:

- `kubric/`: the eleven object-level violations (color change, resize, substitute, disappear, appear, multiply, teleport, float, jitter, appearance swap, wrong bounce), Kubric with scanned household objects, 256x256, 60 frames at 12 fps.
- `blender/`: the nine scenario-based violations (box, brick, cloth, shatter, ramp, slot, turntable, cups, mirror), Blender with simulated physics, 832x480, 81 frames at 16 fps.

## Pipeline

1. **Render pairs** with the generator of each category (see the two READMEs). Both write one directory per scene with `rgb_real.mp4`, `rgb_implausible.mp4`, `segmentation_real.npz`, `segmentation_implausible.npz` (key `seg`, one object id per pixel per frame) and `metadata.json` (`violation`, `violation_time_s`, `violation_description`, the object involved). The Blender pairs get this layout from `blender/vidpairs_to_kubric.py`.
2. **Write training questions** with `kubric/generate_kubric_qa.py` (`kubric/slurm/caption_v2.sbatch` runs it per category, for both renderers): four question-answer pairs per clip from four frames and the simulator's facts, one of them the test question with the answer in the test format. The simulator's description stays the ground truth.
3. **Assemble** the splits with `export_dataset.py`, which gathers videos, masks, metadata and captions into one self-contained directory with a per-split index.

## Test question

The same for every clip:

> Does this video look realistic and follow physics principles, or is it implausible? Start your answer with 'Real' or 'Implausible', then describe why in detail.

A clip is scored on the verdict and, for implausible clips, on whether the explanation names the violation that was introduced. `violation_description` in `metadata.json` is the reference.
