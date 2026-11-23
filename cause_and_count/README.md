# Cause and Count generator

Scenes are simulated in PyBullet and rendered in Blender (Cycles). Every scene comes out with `rgb_real.mp4` (832x480, 81 frames, 16 fps), `segmentation_real.npz` (key `seg`, one id per object per frame), `sim_traj.npz` and a `metadata.json` holding the objects, the collision events, the cause graph, the counterfactual re-runs, the motion states and the template questions. The released dataset is at https://huggingface.co/datasets/INSAIT-Institute/halotok-cause-and-count.

## Families

| family | what happens | what is asked |
|---|---|---|
| `collide` | a launcher starts a chain of collisions | what hit a given object, what started the chain, the chain in order, the hitter's colour, whether an object moved, how many moved, whether it would have moved without another object (a real counterfactual re-run) |
| `collide_predict` | the same scenes, cut before the chain ends | what will be hit next |
| `count` | balls pushed off a shelf into one or two buckets | how many were on the shelf, how many of a colour or shape ended in a bucket, which bucket holds more |
| `count_hidden` | objects dropped from a closed box | how many of each kind came out, how many ended in a bucket |

Four difficulty levels per family (`LEVELS` in `collide.py` and `count.py`): more objects, smaller and more alike, more distractors near the chain, nearer colours.

## Requirements

- Blender 4.5 (the renderer runs inside Blender's Python, `render.py` imports `bpy`)
- PyBullet 3.2.7 and NumPy, installed into Blender's own Python (`<blender>/4.5/python/bin/python3.11 -m pip install pybullet numpy`), so that the same interpreter runs the physics and the render
- `gen_collide.py` reads the Blender binary from the `BLENDER` constant at the top of the file. Point it at your install.

Everything else (`common.py`, `physics.py`, `collide.py`, `count.py`, `qa_*.py`, `validate.py`) is plain Python and NumPy. `common.py` holds the single definition of every predicate the generator, the questions and the validation share ("did X move", "is X in the bucket", "is X visible").

## Generating scenes

One scene per call. Seeds are deterministic, so a seed always gives the same scene.

```
python preselect.py --family collide --split train --per-level 94 --out seeds/collide_train.txt   # seeds that pass the physics gates
python gen_collide.py --seed 10100007 --level 1 --split train            # collide
python gen_collide.py --seed 20100011 --level 2 --split train --predict  # collide_predict
python gen_count.py   --seed 30100001 --level 1 --split train            # count (add --hidden for count_hidden, see the file)
```

A scene is built in a work directory, simulated, rendered, then checked by `validate.py` (frame counts, time axis of masks against the logged trajectory, contacts at every collision a question uses, visibility of every object a question depends on). Only an accepted scene is moved into the dataset tree. Rejected seeds leave a line in `rejects.jsonl` and nothing else.

Seed blocks are disjoint by family and split (see `preselect.py`): family base `collide` 10,000,000, `collide_predict` 20,000,000, `count` 30,000,000, `count_hidden` 40,000,000, plus the split offset (`train` 1,000,000, `test` 2,000,000) and `level * 100,000`.

`gen_array.sbatch` runs one scene per Slurm array task. `make_annotations.py` exports the template questions of every scene into one JSON per split, and `summarize.py` and `build_viewer.py` give counts and an HTML viewer of a generated set.

## Questions and scoring

Questions are templates filled from the simulator (`qa_collide.py`, `qa_count.py`), each with an answer format line. Numbers are scored by exact match. Object answers are correct when they name the right colour and shape (ball and sphere, block and cube are the same). A size word is required only when another object shares that colour and shape. Objects whose motion state is ambiguous are never asked about.

`gemini_caption_prompt.md` is the prompt that was used to paraphrase the template answers for training. The released training set keeps the simulator's facts as the ground truth.
