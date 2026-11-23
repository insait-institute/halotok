"""Pilot summary: scene counts, rejection reasons, answer balance, and accuracy per
family x level x input condition.

    python summarize.py --split pilot [--results results.jsonl]

Scenes are counted by metadata.json, never by directory.
"""
import argparse
import collections
import glob
import json
import os

ROOT = os.path.expanduser("~/Qwen3-VL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--results")
    a = ap.parse_args()
    metas = [json.load(open(p)) for p in sorted(glob.glob(f"{ROOT}/dataset_tasks2/*/{a.split}/*/metadata.json"))]
    print("== scenes (by metadata.json)")
    c = collections.Counter((m["family"], m["difficulty"]["level"]) for m in metas)
    for k in sorted(c):
        print(f"  {k[0]:16s} level {k[1]}: {c[k]}")
    print("== rejections")
    for fam in ("collide", "collide_predict", "count"):
        p = f"{ROOT}/dataset_tasks2_work/{fam}/{a.split}/rejects.jsonl"
        if os.path.exists(p):
            rc = collections.Counter(json.loads(l)["reason"][:70] for l in open(p))
            for k, v in rc.most_common(8):
                print(f"  {fam:16s} {v:3d}  {k}")
    print("== answer balance (per family / kind / level)")
    bal = collections.defaultdict(list)
    for m in metas:
        for q in m["qa"]:
            bal[(m["family"], q["kind"], m["difficulty"]["level"])].append(q["answer"])
    for k in sorted(bal):
        v = bal[k]
        cc = collections.Counter(v)
        maj = cc.most_common(1)[0][1] / len(v)
        top = ", ".join(f"{x}:{n}" for x, n in cc.most_common(5))
        print(f"  {k[0]:16s} {k[1]:28s} L{k[2]}  n={len(v):3d}  majority={maj:.2f}  [{top}]")
    if not a.results:
        return
    rs = [json.loads(l) for l in open(a.results)]
    print("== accuracy (auto-scored types only), family x level x condition")
    acc = collections.defaultdict(list)
    for r in rs:
        if r.get("correct") is None:
            continue
        acc[(r["family"], r["level"], r["cond"])].append(bool(r["correct"]))
        acc[(r["family"], "all", r["cond"])].append(bool(r["correct"]))
    conds = ["full", "t6", "t4", "text"]
    for fam in ("collide", "collide_predict", "count"):
        print(f"  {fam}")
        for lv in (1, 2, 3, 4, "all"):
            row = []
            for cnd in conds:
                v = acc.get((fam, lv, cnd), [])
                row.append(f"{cnd} {100 * sum(v) / len(v):5.1f} (n={len(v):3d})" if v else f"{cnd}   -  ")
            print(f"    L{lv}: " + " | ".join(row))
    print("== accuracy by question kind (all levels)")
    kk = collections.defaultdict(list)
    for r in rs:
        if r.get("correct") is not None:
            kk[(r["family"], r["kind"], r["cond"])].append(bool(r["correct"]))
    for fam, kind in sorted({(f, k) for f, k, _ in kk}):
        row = []
        for cnd in conds:
            v = kk.get((fam, kind, cnd), [])
            row.append(f"{cnd} {100 * sum(v) / len(v):5.1f}" if v else f"{cnd}   -  ")
        print(f"  {fam:16s} {kind:28s} n={len(kk.get((fam, kind, 'full'), [])):3d} " + " | ".join(row))
    print("== count answers: mean absolute error by level (full vs t6)")
    for fam in ("count", "collide"):
        for lv in (1, 2, 3, 4):
            row = []
            for cnd in conds:
                v = [r["abs_err"] for r in rs if r["family"] == fam and r["level"] == lv and r["cond"] == cnd
                     and r["type"] == "count" and r.get("abs_err") is not None]
                row.append(f"{cnd} {sum(v) / len(v):5.2f}" if v else f"{cnd}   -  ")
            print(f"  {fam:8s} L{lv}: " + " | ".join(row))


if __name__ == "__main__":
    main()
