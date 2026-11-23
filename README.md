<p align="center">
  <img src="docs/halotok.png" width="120" alt="">
</p>

<h1 align="center">Not All Tokens Are Worth Seeing</h1>
<p align="center"><b>The Role of Background Tokens in Object-Centric Video Reasoning</b><br>
<a href="https://sam-motamed.github.io">Saman Motamed</a>, <a href="https://silent-chen.github.io">Minghao Chen</a>, <a href="https://insait.ai/prof-luc-van-gool/">Luc Van Gool</a>, <a href="https://eng.ox.ac.uk/people/iro-laina">Iro Laina</a><br>
INSAIT, Sofia University &middot; Visual Geometry Group, University of Oxford</p>

<p align="center">
  <a href="https://halotok.insait.ai"><img src="https://img.shields.io/badge/🌐_Project_page-halotok.insait.ai-1f6feb?style=for-the-badge" alt="Project page"></a>
  <a href="#"><img src="https://img.shields.io/badge/📄_Paper-arXiv_(soon)-b31b1b?style=for-the-badge" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/INSAIT-Institute/halotok-plausibility"><img src="https://img.shields.io/badge/🤗_Dataset-Plausibility-ffcc4d?style=for-the-badge" alt="Plausibility on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/INSAIT-Institute/halotok-cause-and-count"><img src="https://img.shields.io/badge/🤗_Dataset-Cause_and_Count-ffcc4d?style=for-the-badge" alt="Cause and Count on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/⚖️_License-Apache_2.0-6b7280?style=for-the-badge" alt="License"></a>
</p>

<p align="center"><img src="docs/teaser.gif" width="100%" alt="Teaser: a question a person can answer from the objects alone, the VLM trained on the objects alone falls short, the halo token that knows about the scene, HaloTok results and speed-up"></p>
<p align="center">▶️ <a href="docs/teaser.mp4">Watch the teaser as a video (53 s, MP4)</a></p>

<p align="center">This repository holds the <b>generators</b> of the two synthetic video benchmarks used in the paper. The generated data lives on Hugging Face, the interactive summary on the project page.</p>

## 🧭 The paper in three lines

- A VLM trained on the **object tokens alone**, and asked only about the objects, falls short of the same VLM trained on **every token**.
- The missing information sits in the background tokens **right next to the objects**, which the vision encoder fills with what it knows about them. We call this ring the **halo**.
- **HaloTok** keeps the objects with their halo and drops the rest before the encoder, at about 40% of the tokens and twice the training speed, with the accuracy of the full-token model.

Both benchmarks are synthetic so that every object has an exact per-frame mask and every answer is grounded in the simulator.

## 🎬 The benchmarks

<p align="center"><img src="docs/benchmarks.jpg" width="100%" alt="One clip per category: the 20 Plausibility categories on the left, the four Cause and Count families on the right"></p>

| | 🧪 Plausibility | 🎱 Cause and Count |
|---|---|---|
| **Question** | Is the clip physically plausible, and if not, what happened? | What hit what, what started the chain, what will be hit next, how many balls of a colour ended up in a bucket? |
| **Scenes** | Matched pairs: the same scene rendered as it should happen and with one violation | Collisions and counting in cluttered scenes, four difficulty levels |
| **Categories** | 20 (11 object-level in Kubric at 256×256, 9 scenario-based in Blender at 832×480) | 4 families (`collide`, `collide_predict`, `count`, `count_hidden`) at 832×480 |
| **Size** | 1,000 test pairs, 4,779 training pairs | 200 test scenes with 1,021 questions, 1,000 training scenes with 5,095 questions |
| **Ground truth** | Per-frame masks, the violation, its time and the object involved | Per-frame masks, every collision, the cause graph, counterfactual re-runs, template answers |
| **Download** | [🤗 halotok-plausibility](https://huggingface.co/datasets/INSAIT-Institute/halotok-plausibility) | [🤗 halotok-cause-and-count](https://huggingface.co/datasets/INSAIT-Institute/halotok-cause-and-count) |

## 🗂️ What is in this repository

```
cause_and_count/        🎱 PyBullet + Blender generator: scenes, masks, metadata, template questions, validation
plausibility/
  kubric/               🧪 Kubric generator for the 11 object-level violations, plus the Gemini question writer
  blender/              🧪 Blender generators for the 9 scenario-based violations, asset fetchers, pair-to-dataset converter
  export_dataset.py     📦 assembles the splits into one self-contained directory
```

Each folder has a README with the requirements and the commands. The `*.sbatch` files show how the released sets were produced on a Slurm cluster and are examples, not requirements.

## ▶️ Quick start

**Cause and Count** (Blender 4.5 with PyBullet in its Python, see [`cause_and_count/README.md`](cause_and_count/README.md))

```bash
cd cause_and_count
python gen_collide.py --seed 10100007 --level 1 --split train            # a collision scene
python gen_count.py   --seed 30100001 --level 1 --split train            # a counting scene
```

**Plausibility, Kubric categories** (runs in the Kubric container, see [`plausibility/kubric/README.md`](plausibility/kubric/README.md))

```bash
cd plausibility/kubric
python3 generate_kubric_plausibility.py --violation_type teleport --num_scenes 25 --frame_end 60 --frame_rate 12 --resolution 256
```

**Plausibility, Blender categories** (Blender 4.5 and the asset library, see [`plausibility/blender/README.md`](plausibility/blender/README.md))

```bash
cd plausibility/blender
IMPL_MODE=0 blender -b -noaudio --factory-startup --python ramp_pairgen.py -- --seed 70001 --out out/ramp/plaus
IMPL_MODE=1 blender -b -noaudio --factory-startup --python ramp_pairgen.py -- --seed 70001 --out out/ramp/impl
```

## 📚 Citation

```bibtex
@article{motamed2026halotok,
  title   = {Not All Tokens Are Worth Seeing: The Role of Background Tokens in Object-Centric Video Reasoning},
  author  = {Motamed, Saman and Chen, Minghao and Van Gool, Luc and Laina, Iro},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## ⚖️ License

The code is released under Apache 2.0 (see [`LICENSE`](LICENSE)). The datasets on Hugging Face are released under CC BY 4.0.
