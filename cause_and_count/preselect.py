"""Pick seeds that pass the physics gates, before spending render time on them.

    python preselect.py --family collide --split pilot --per-level 94 --out seeds_collide_pilot.txt

Writes "seed level" lines, balanced per level. The physics gate is deterministic, so a
seed listed here passes it again inside gen_*.py; only render-stage checks can still
reject it, hence the headroom in --per-level.

Seed blocks (disjoint): family base + split offset + level * 100000 + k
    family  collide 10_000_000, collide_predict 20_000_000, count 30_000_000
    split   pilot 0, train 1_000_000, test 2_000_000
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FAMILY_BASE = {"collide": 10_000_000, "collide_predict": 20_000_000, "count": 30_000_000,
               "count_hidden": 40_000_000}
SPLIT_OFF = {"pilot": 0, "train": 1_000_000, "test": 2_000_000}


def check(args):
    family, seed, level = args
    try:
        if family in ("count", "count_hidden"):
            import count as B
            spec = B.sample_spec(seed, level, hidden=(family == "count_hidden"))
            run, ana = B.analyse(spec)
            return seed, level, B.sim_gate(spec, run, ana) is None
        import collide as A
        import qa_collide as Q
        spec = A.sample_spec(seed, level, predict=(family == "collide_predict"))
        run, ana = A.analyse(spec, np.random.default_rng([seed, 7]))
        if A.sim_gate(spec, run, ana):
            return seed, level, False
        return seed, level, len(Q.build(spec, ana, np.random.default_rng([seed, 11]))) >= 3
    except Exception:
        return seed, level, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--per-level", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    base = FAMILY_BASE[a.family] + SPLIT_OFF[a.split]
    keep = {lv: [] for lv in (1, 2, 3, 4)}
    tried = {lv: 0 for lv in (1, 2, 3, 4)}
    k0 = 0
    with Pool(a.procs) as pool:
        while any(len(keep[lv]) < a.per_level for lv in keep):
            batch = []
            for lv in keep:
                need = a.per_level - len(keep[lv])
                if need > 0:
                    batch += [(a.family, base + lv * 100000 + k, lv) for k in range(k0, k0 + max(a.procs, need * 2))]
            k0 += max(a.procs, max(a.per_level - len(v) for v in keep.values()) * 2)
            for seed, lv, ok in pool.imap(check, batch):
                tried[lv] += 1
                if ok and len(keep[lv]) < a.per_level:
                    keep[lv].append(seed)
            print({lv: f"{len(keep[lv])}/{tried[lv]}" for lv in keep}, flush=True)
    with open(a.out, "w") as fh:
        for lv in keep:
            for s in sorted(keep[lv]):
                fh.write(f"{s} {lv}\n")
    print(f"wrote {a.out}: acceptance " +
          ", ".join(f"L{lv} {len(keep[lv])}/{tried[lv]}" for lv in keep))


if __name__ == "__main__":
    main()
