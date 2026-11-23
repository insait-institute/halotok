"""Keep exactly N scenes per level (lowest seeds first); move the rest out of the dataset tree
to dataset_tasks2_work/<family>/<split>_spare/ so tools that count metadata.json never see them.

    python trim.py --family collide --split pilot --per-level 75
"""
import argparse
import glob
import json
import os
import shutil

ROOT = os.path.expanduser("~/Qwen3-VL")
ap = argparse.ArgumentParser()
ap.add_argument("--family", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--per-level", type=int, required=True)
a = ap.parse_args()
by = {}
for mp in sorted(glob.glob(f"{ROOT}/dataset_tasks2/{a.family}/{a.split}/*/metadata.json")):
    by.setdefault(json.load(open(mp))["difficulty"]["level"], []).append(os.path.dirname(mp))
spare = f"{ROOT}/dataset_tasks2_work/{a.family}/{a.split}_spare"
os.makedirs(spare, exist_ok=True)
for lv in sorted(by):
    dirs = sorted(by[lv])
    if len(dirs) < a.per_level:
        print(f"L{lv}: only {len(dirs)} < {a.per_level}, nothing moved")
        continue
    for d in dirs[a.per_level:]:
        shutil.move(d, os.path.join(spare, os.path.basename(d)))
    print(f"L{lv}: kept {a.per_level}, moved {len(dirs) - a.per_level} to {spare}")
