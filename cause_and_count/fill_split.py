"""Fill a split back to its intended per-level counts from freshly rendered spares.

    python fill_split.py --family collide --split train --spares train_spare \
        --targets seeds/rerender_collide_train.txt

targets: the "seed level" list the split was meant to contain; its per-level counts are the
goal. Spares (<family>/<spares>/) are used lowest seed first; unused ones move out of the tree.
"""
import argparse
import collections
import glob
import json
import os
import shutil

ROOT = os.path.expanduser("~/Qwen3-VL/dataset_tasks2")
ap = argparse.ArgumentParser()
ap.add_argument("--family", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--spares", required=True)
ap.add_argument("--targets", required=True)
a = ap.parse_args()
want = collections.Counter(int(l.split()[1]) for l in open(a.targets) if l.strip())
have = collections.Counter(json.load(open(mp))["difficulty"]["level"]
                           for mp in glob.glob(f"{ROOT}/{a.family}/{a.split}/*/metadata.json"))
spares = collections.defaultdict(list)
for mp in sorted(glob.glob(f"{ROOT}/{a.family}/{a.spares}/*/metadata.json")):
    spares[json.load(open(mp))["difficulty"]["level"]].append(mp)
for lv in sorted(want):
    need = want[lv] - have[lv]
    use = spares[lv][:max(0, need)]
    for mp in use:
        m = json.load(open(mp))
        m["split"] = a.split
        m["split_note"] = "replacement for a scene rejected on re-render; same level"
        json.dump(m, open(mp + ".tmp", "w"), indent=1)
        os.replace(mp + ".tmp", mp)
        shutil.move(os.path.dirname(mp), f"{ROOT}/{a.family}/{a.split}/")
    print(f"L{lv}: wanted {want[lv]}, had {have[lv]}, added {len(use)}"
          + ("" if len(use) >= need else f"  STILL SHORT BY {need - len(use)}"))
left = f"{ROOT}/{a.family}/{a.spares}"
if os.path.isdir(left):
    dst = os.path.expanduser(f"~/Qwen3-VL/dataset_tasks2_work/{a.family}/{a.spares}_unused")
    os.makedirs(dst, exist_ok=True)
    for d in os.listdir(left):
        shutil.move(os.path.join(left, d), os.path.join(dst, d))
    os.rmdir(left)
