# HaloTok: Not All Tokens Are Worth Seeing

Code for the two synthetic video benchmarks of **Not All Tokens Are Worth Seeing: The Role of Background Tokens in Object-Centric Video Reasoning** (Saman Motamed, Minghao Chen, Luc Van Gool, Iro Laina). This repository holds the dataset generators. The generated data is released on Hugging Face.

| | |
|---|---|
| Project page | https://halotok.insait.ai |
| Paper | arXiv (link to follow) |
| Plausibility dataset | https://huggingface.co/datasets/INSAIT-Institute/halotok-plausibility |
| Cause and Count dataset | https://huggingface.co/datasets/INSAIT-Institute/halotok-cause-and-count |

## What the paper does

A VLM trained on the object tokens alone, and asked only about the objects, falls short of the same VLM trained on every token. The paper traces the missing information to the background tokens right next to the objects, which the vision encoder fills with what it knows about them (the *halo*), and turns that into HaloTok, a pruning rule that keeps the objects with their halo and drops the rest before the encoder, at about 40% of the tokens and twice the training speed.

Both benchmarks are synthetic so that every object has an exact per-frame mask and every answer is grounded in the simulator.

## The benchmarks

**Plausibility.** Matched pairs of clips: the same scene rendered once as it should happen and once with a single physics violation. The model is asked whether the clip is physically plausible and, if not, what happened. 20 categories, 1,000 test pairs and 4,779 training pairs. Eleven object-level violations (color change, resize, substitute, disappear, appear, multiply, teleport, float, jitter, appearance swap, wrong bounce) are rendered with Kubric at 256x256. Nine scenario-based violations (swap under a box, cup shuffle, cloth, shards, ramp, slot, turntable, balance, mirror) are built in Blender at 832x480 with simulated physics.

**Cause and Count.** Collisions and counting in cluttered scenes, with questions about specific objects: what hit what, what started a chain, what will be hit next, how many balls of a colour ended up in a bucket. Four families, four difficulty levels, 200 test scenes with 1,021 questions and 1,000 training scenes with 5,095 questions. Physics is simulated in PyBullet and rendered in Blender at 832x480, with per-object masks and the full event log in every scene's metadata.

## Layout of this repository

```
cause_and_count/      PyBullet + Blender generator for Cause and Count (scenes, masks, metadata, template QA)
plausibility/kubric/  Kubric generator for the eleven object-level violation categories, plus the Gemini captioning script
plausibility/blender/ Blender generators for the nine scenario-based categories
```

Each folder has its own README with the steps to generate scenes. The cluster scripts (`*.sbatch`) show how the released sets were produced on a Slurm cluster and are examples, not requirements.

## Citation

```bibtex
@article{motamed2026halotok,
  title   = {Not All Tokens Are Worth Seeing: The Role of Background Tokens in Object-Centric Video Reasoning},
  author  = {Motamed, Saman and Chen, Minghao and Van Gool, Luc and Laina, Iro},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Apache 2.0, see `LICENSE`. The datasets are released under CC BY 4.0 on Hugging Face.
