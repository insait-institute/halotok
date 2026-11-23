"""Export the template QA in every scene's metadata.json to the training/eval annotation format
used by dataset_v3 (captions/train.json): one entry per question.

    python make_annotations.py            -> dataset_tasks2/captions/{train,test}.json
                                             and captions/by_family/<family>_<split>.json

Paths are relative to dataset_tasks2/ (like dataset_v3). video_id is the path from the
Qwen3-VL root with "/" -> "__", so the pooled-token code maps it to segmentation_real.npz.

The human turn is the question plus its answer-format line, exactly what eval_pilot.py asks;
the gpt turn is the simulator answer. These are template answers; Gemini paraphrases can
replace them later without changing the facts.
"""
import glob
import json
import os

ROOT = os.path.expanduser("~/Qwen3-VL/dataset_tasks2")
FAMILIES = ("collide", "collide_predict", "count", "count_hidden")


def entries(meta, rel_dir):
    out = []
    for k, q in enumerate(meta["qa"]):
        out.append({
            "id": f"tasks2_{meta['family']}_{meta['scene_id']}_{k:02d}",
            "video": f"{rel_dir}/rgb_real.mp4",
            "conversations": [
                {"from": "human", "value": "<video>\n" + q["question"] + " " + q["answer_format"]},
                {"from": "gpt", "value": q["answer"]},
            ],
            "scene_dir": rel_dir,
            "video_id": "dataset_tasks2__" + rel_dir.replace("/", "__") + "__rgb_real",
            "family": meta["family"],
            "level": meta["difficulty"]["level"],
            "kind": q["kind"],
            "qa_answer_type": q["qa_answer_type"],
        })
    return out


def main():
    os.makedirs(os.path.join(ROOT, "captions", "by_family"), exist_ok=True)
    for split in ("train", "test"):
        allq = []
        for fam in FAMILIES:
            fq = []
            for mp in sorted(glob.glob(os.path.join(ROOT, fam, split, "*", "metadata.json"))):
                meta = json.load(open(mp))
                fq += entries(meta, os.path.relpath(os.path.dirname(mp), ROOT))
            json.dump(fq, open(os.path.join(ROOT, "captions", "by_family", f"{fam}_{split}.json"), "w"), indent=1)
            allq += fq
            print(f"{split:5s} {fam:16s} {len({e['scene_dir'] for e in fq}):4d} videos {len(fq):5d} QA")
        json.dump(allq, open(os.path.join(ROOT, "captions", f"{split}.json"), "w"), indent=1)
        print(f"{split:5s} total {len(allq)} QA -> captions/{split}.json")


if __name__ == "__main__":
    main()
