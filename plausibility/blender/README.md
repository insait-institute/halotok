# Plausibility, Blender categories

The nine scenario-based categories of the Plausibility benchmark are built in Blender with simulated physics, at 832x480, 81 frames, 16 fps. Each generator writes a matched pair, the plausible branch and the implausible one, from the same seed, scene, assets and camera, so that everything that differs between the two clips is the violation.

| category | script | the implausible clip |
|---|---|---|
| `box` | `box_pairgen.py` | when a lowered box lifts, the objects under it have swapped, grown or changed colour |
| `brick` | `brick_pairgen.py` | a block placed past the edge of a stack stays put, or a stable placement topples |
| `cloth` | `cloth_pairgen.py` | the sheet drapes into a shape that does not match the object it covered |
| `shatter` | `shatter_pairgen.py` | a mug, plate, bowl or vase breaks into far more pieces than it could |
| `ramp` | `ramp_pairgen.py` | a ball in a U-shaped ramp returns to the same height on every swing |
| `slot` | `slot_pairgen.py` | a shape passes sideways through a slot cut to its own outline |
| `turntable` | `turntable_pairgen.py` | after a full turn an object comes back with a changed face |
| `cups` | `cups_pairgen.py` | after the shuffle, two objects come out from under each other's cups |
| `mirror` | `mirror_reflect.py` | the mirror shows no reflection of the passing object |

`pairgen.py` is the shared scene builder (rooms, asset placement, camera, lighting, rendering, masks), `fracture.py` the cell fracture used by `shatter`, `objlabel.py` the canonical object names, and `balloon_pairgen.py` and `liquid_pairgen.py` hold helpers the category scripts import. Every script carries a docstring explaining the scenario and why it is posed the way it is.

## Requirements

- Blender 4.5, run headless. The scripts use Cycles, the rigid-body and cloth simulators and the cell-fracture add-on. Rendering falls back to CPU when no OptiX device is present.
- An asset library under `$VIDPAIRS_ROOT/assets/library/<class>/`: furniture and props (`dressing`, `interactable`, `inserter`), PBR materials (`mat_floor`, `mat_wall`, `mat_ground`), whole interiors (`interior`), outdoor sets (`outdoor`) and HDRIs (`hdri`). The library used for the released data is about 11 GB and is not in this repository. `bk_fetch.py` and `bk_fetch2.py` rebuild it from BlenderKit (needs a BlenderKit API key in the environment) and from Poly Haven (CC0 HDRIs), and `assets/index_*.json` list exactly which assets were vetted and used.
- Hands in some scenes come from MakeHuman (the `mpfb` add-on), placed under `assets/hands/`.

## Generating a pair

```
export VIDPAIRS_ROOT=/path/to/vidpairs          # holds assets/ and out/
IMPL_MODE=0 blender -b -noaudio --factory-startup --python ramp_pairgen.py -- --seed 70001 --out out/ramp_train/plaus --samples 32
IMPL_MODE=1 blender -b -noaudio --factory-startup --python ramp_pairgen.py -- --seed 70001 --out out/ramp_train/impl  --samples 32
```

`IMPL_MODE` selects the branch, the seed fixes everything else. `mirror_reflect.py` writes both branches in one run (`video_a.mp4` plausible, `video_b.mp4` implausible). `cups_pairgen.py` reads `CUPS_N` (2 or 3 cups). A run ends with an `OK`, `REJECT` or `BUILD FAIL` line: the generators check their own output (the violation is visible, the objects stay in frame, the masks agree with the render) and reject a seed rather than keep a doubtful pair.

`slurm/gen_cpu.sbatch` runs one seed per array task for seven of the categories, `slurm/gen_cups.sbatch` for cups (with exact 2-cup and 3-cup quotas) and `slurm/shatter2.sbatch` for shatter. They are the jobs that produced the released sets.

## From pairs to the dataset

`vidpairs_to_kubric.py` lays the accepted pairs out in the same per-scene format as the Kubric categories (`rgb_real.mp4`, `rgb_implausible.mp4`, `segmentation_*.npz`, `metadata.json` with the violation, its time and description), caps each category at its target count by sorted seed, and keeps symlinks rather than copies. From there the Blender and Kubric categories are captioned and assembled the same way (see `../README.md`).
