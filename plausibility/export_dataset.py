"""Assemble one self-contained dataset directory: videos, masks, metadata, captions.

Everything currently lives in three places -- output/plausibility_v2 for the original 11
categories, output/vidpairs_v1 for the 8 new ones (themselves symlinks into vidpairs/out),
and training_jsons for the captions. That is workable but not something you could hand to
anyone.

Layout produced:

    dataset_v3/
      README.md
      train/<category>/<scene>/   rgb_real.mp4 rgb_implausible.mp4
                                  segmentation_*.npz  metadata.json
      test/<category>/<scene>/    same
      captions/train.json         every QA, paths rewritten relative to this directory
      captions/by_category/*.json
      stats.json

Files are HARDLINKED, not copied. Same filesystem, so it is instant and costs no extra
space, and the result is real files rather than symlinks -- they survive the source being
moved or deleted. Falls back to copying if a hardlink is refused (different device).

The caption paths are rewritten to be relative to the dataset root. That is the part that
makes it portable: the merged JSON currently points at output/vidpairs_v1/..., which only
resolves from the repo root.
"""
import json
import os
import shutil
import sys
from collections import Counter, defaultdict

BASE = os.environ.get("HALOTOK_ROOT", os.path.expanduser("~/Qwen3-VL"))
os.chdir(BASE)
ROOT = os.path.join(BASE, "dataset_v3")
TRAIN_QA = "training_jsons/kubric_QA_train_v3.json"

# category -> where its test scenes live (train comes from the caption file itself)
TEST_DIRS = {
    "ramp": "output/vidpairs_v1/ramp_test",
    "mirror": "output/vidpairs_v1/mirror_test",
    "cloth": "output/vidpairs_v1/cloth_test",
    "slot": "output/vidpairs_v1/slot_test",
    "shatter": "output/vidpairs_v1/shatter_test",
    "box": "output/vidpairs_v1/box_test",
    "brick": "output/vidpairs_v1/brick_test",
    "turntable": "output/vidpairs_v1/turntable_test",
    "_turntable_stretch": "output/vidpairs_v1/ttstretch_test",  # folded into turntable
}
V2_TEST = "output/plausibility_v2_test"      # the original 11, one subdir per category

linked = [0]
copied = [0]


def place(src, dst):
    """Hardlink if possible, copy if not. Idempotent."""
    if os.path.exists(dst):
        return
    real = os.path.realpath(src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(real, dst)
        linked[0] += 1
    except OSError:
        shutil.copy2(real, dst)
        copied[0] += 1


def export_scene(src_dir, dst_dir):
    if not os.path.isdir(src_dir):
        return False
    for f in sorted(os.listdir(src_dir)):
        if f.startswith("_"):
            continue
        place(os.path.join(src_dir, f), os.path.join(dst_dir, f))
    return True


# ---- train, driven by the caption file so the two can never disagree -----------------
qa = json.load(open(TRAIN_QA))
scene_cat = {}
for e in qa:
    scene_cat[e["scene_dir"]] = e["violation_type"]

print("  exporting %d train scenes..." % len(scene_cat))
remap = {}
per_cat = Counter()
for sd, cat in sorted(scene_cat.items()):
    name = os.path.basename(sd.rstrip("/"))
    # scene ids repeat across source dirs (every category has a 00000), so qualify by
    # source to keep them unique inside a category
    if "vidpairs_v1" in sd:
        stem = sd.split("vidpairs_v1/")[1].split("/")[0]
        sid = "%s_%s" % (stem, name)
    else:
        sid = name
    dst = os.path.join(ROOT, "train", cat, sid)
    if export_scene(sd, dst):
        remap[sd] = os.path.join("train", cat, sid)
        per_cat[cat] += 1

# ---- test ---------------------------------------------------------------------------
print("  exporting test scenes...")
test_cat = Counter()
for cat, d in TEST_DIRS.items():
    real_cat = "turntable" if cat == "_turntable_stretch" else cat
    if not os.path.isdir(d):
        print("     missing %s" % d)
        continue
    stem = os.path.basename(d)
    for s in sorted(x for x in os.listdir(d) if x[0].isdigit()):
        dst = os.path.join(ROOT, "test", real_cat, "%s_%s" % (stem, s))
        if export_scene(os.path.join(d, s), dst):
            test_cat[real_cat] += 1
if os.path.isdir(V2_TEST):
    for cat in sorted(os.listdir(V2_TEST)):
        cd = os.path.join(V2_TEST, cat)
        if not os.path.isdir(cd):
            continue
        for s in sorted(x for x in os.listdir(cd) if x[0].isdigit()):
            dst = os.path.join(ROOT, "test", cat, s)
            if export_scene(os.path.join(cd, s), dst):
                test_cat[cat] += 1

# ---- captions, with paths rewritten relative to the dataset root ---------------------
print("  rewriting caption paths...")
out_qa = []
by_cat = defaultdict(list)
unresolved = 0
for e in qa:
    sd = e["scene_dir"]
    if sd not in remap:
        unresolved += 1
        continue
    r = dict(e)
    newdir = remap[sd]
    r["scene_dir"] = newdir
    r["video"] = os.path.join(newdir, os.path.basename(e["video"]))
    out_qa.append(r)
    by_cat[r["violation_type"]].append(r)

os.makedirs(os.path.join(ROOT, "captions", "by_category"), exist_ok=True)
json.dump(out_qa, open(os.path.join(ROOT, "captions", "train.json"), "w"))
for c, rows in by_cat.items():
    json.dump(rows, open(os.path.join(ROOT, "captions", "by_category", "%s.json" % c), "w"))

# ---- verify every rewritten path resolves from the dataset root ----------------------
bad = [r["video"] for r in out_qa if not os.path.exists(os.path.join(ROOT, r["video"]))]
stats = {
    "train_scenes": sum(per_cat.values()),
    "test_scenes": sum(test_cat.values()),
    "qa_entries": len(out_qa),
    "categories": sorted(per_cat),
    "train_per_category": dict(per_cat),
    "test_per_category": dict(test_cat),
    "files_hardlinked": linked[0],
    "files_copied": copied[0],
    "unresolved_caption_scenes": unresolved,
    "broken_video_paths": len(bad),
}
json.dump(stats, open(os.path.join(ROOT, "stats.json"), "w"), indent=2)

print()
print("  train scenes : %d across %d categories" % (stats["train_scenes"], len(per_cat)))
print("  test scenes  : %d" % stats["test_scenes"])
print("  qa entries   : %d" % stats["qa_entries"])
print("  hardlinked   : %d files   copied: %d" % (linked[0], copied[0]))
print("  broken paths : %d   unresolved caption scenes: %d" % (len(bad), unresolved))
if bad:
    for b in bad[:5]:
        print("     BROKEN %s" % b)
    sys.exit(1)
