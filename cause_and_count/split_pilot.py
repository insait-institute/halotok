"""Split each family's pilot scenes into test (50, stratified by level and variant) and
train (the rest). Moves directories and rewrites metadata["split"].

    python split_pilot.py --n-test 50
"""
import argparse
import glob
import json
import os
import shutil

ROOT = os.path.expanduser("~/Qwen3-VL/dataset_tasks2")
ap = argparse.ArgumentParser()
ap.add_argument("--n-test", type=int, default=50)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
for fam in ("collide", "collide_predict", "count", "count_hidden"):
    metas = sorted(glob.glob(f"{ROOT}/{fam}/pilot/*/metadata.json"))
    strata = {}
    for mp in metas:
        m = json.load(open(mp))
        strata.setdefault((m["difficulty"]["level"], m.get("variant", "")), []).append(mp)
    # quota per stratum proportional to its size, largest remainders get the leftovers
    total = len(metas)
    raw = {k: a.n_test * len(v) / total for k, v in strata.items()}
    quota = {k: int(r) for k, r in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - quota[k], reverse=True)[:a.n_test - sum(quota.values())]:
        quota[k] += 1
    test = set()
    for k, v in strata.items():
        v = sorted(v)
        step = len(v) / quota[k] if quota[k] else 0
        test |= {v[int(i * step)] for i in range(quota[k])}      # evenly spaced over seeds
    by_level = {}
    for mp in metas:
        split = "test" if mp in test else "train"
        lv = json.load(open(mp))["difficulty"]["level"]
        by_level[(split, lv)] = by_level.get((split, lv), 0) + 1
        if a.dry_run:
            continue
        src = os.path.dirname(mp)
        dst = f"{ROOT}/{fam}/{split}/{os.path.basename(src)}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        m = json.load(open(mp))
        m["split"] = split
        m["split_note"] = "from the 300-scene pilot: 50 test (stratified by level and variant), 250 train"
        tmp = mp + ".tmp"
        json.dump(m, open(tmp, "w"), indent=1)
        os.replace(tmp, mp)
        shutil.move(src, dst)
    print(fam, dict(sorted(by_level.items())))
    if not a.dry_run and not os.listdir(f"{ROOT}/{fam}/pilot"):
        os.rmdir(f"{ROOT}/{fam}/pilot")
