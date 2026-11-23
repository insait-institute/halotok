#!/usr/bin/env python3
"""Second-stage asset fetch: real surfaces and real environments.

  mat_floor / mat_wall / mat_ground   BlenderKit PBR materials, so floors and walls
                                      stop being flat colour
  interior                            BlenderKit whole-room interior SCENES, used as
                                      actual rooms rather than a procedural box
  hdri                                Poly Haven 2k HDRIs (CC0). BlenderKit's own HDRIs
                                      are 240-480 MB each, which is not worth it.

Run: python3 bk_fetch2.py [--limit-per-query N]
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import bk_fetch as B          # reuse req(), slugify(), quality(), pick_blend()

API = "https://www.blenderkit.com/api/v1"
PH_API = "https://api.polyhaven.com"
ROOT = "/scratch/sam_motamed/vidpairs/assets"
LIB = os.path.join(ROOT, "library")

MAT_MAX = 90 * 1024 * 1024
SCENE_MAX = 165 * 1024 * 1024

MAT_QUERIES = {
    "mat_floor": ["wood floor planks", "oak floor", "concrete floor", "ceramic tile floor",
                  "parquet floor", "vinyl floor", "stone floor tiles", "carpet floor",
                  "laminate floor", "polished concrete"],
    "mat_wall": ["painted wall plaster", "brick wall", "concrete wall", "wallpaper",
                 "plaster wall white", "stucco wall", "wood panel wall", "tiled wall"],
    "mat_ground": ["grass ground", "dirt ground", "gravel ground", "asphalt road",
                   "sand ground", "forest floor", "dry earth", "paving stones"],
}
SCENE_QUERIES = ["interior room", "living room", "dining room interior",
                 "bedroom interior", "office interior", "kitchen interior",
                 "empty room interior", "warehouse interior"]
HDRI_TAGS = ["outdoor", "nature", "urban", "sky"]


def fetch_bk(cls, query, atype, limit, size_max, key, index):
    try:
        results = B.search(query, key, asset_type=atype, page_size=24)
    except Exception as e:
        print(f"[search-fail] {cls}/{query}: {e}", flush=True)
        return
    cands = []
    for r in results:
        bf = B.pick_blend(r)
        if not bf or not r.get("canDownload"):
            continue
        try:
            sz = int(bf.get("fileUploadSize") or 0)
        except (TypeError, ValueError):
            sz = 0
        if sz <= 0 or sz > size_max:
            continue
        cands.append((r, sz))
    # prefer good ratings, then smaller files (faster to load per sample)
    cands.sort(key=lambda t: (-B.quality(t[0]), t[1]))
    chosen = [r for r, _ in cands[:limit]]

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(B.download_asset, r, cls, key, False): r for r in chosen}
        for fut in as_completed(futs):
            rec = futs[fut]
            try:
                path, status = fut.result()
            except Exception as e:
                print(f"[skip] {cls}/{rec.get('name')}: {type(e).__name__} {e}", flush=True)
                continue
            if path and status in ("downloaded", "cached"):
                index.append({"cls": cls, "query": query, "name": rec.get("name"),
                              "asset_base_id": rec.get("assetBaseId"),
                              "asset_type": rec.get("assetType"),
                              "quality": B.quality(rec),
                              "bytes": int(B.pick_blend(rec).get("fileUploadSize") or 0),
                              "path": path})
            else:
                print(f"[skip] {cls}/{rec.get('name')}: {status}", flush=True)
    print(f"[done] {cls}/{query}: {len(chosen)} candidates", flush=True)


def fetch_polyhaven(limit, index):
    """2k HDRIs, CC0, a few MB each -- real skies and real outdoor backgrounds."""
    outdir = os.path.join(LIB, "hdri")
    os.makedirs(outdir, exist_ok=True)
    try:
        with urllib.request.urlopen(f"{PH_API}/assets?t=hdris", timeout=90) as r:
            assets = json.loads(r.read())
    except Exception as e:
        print(f"[polyhaven] listing failed: {type(e).__name__} {e}", flush=True)
        return
    picked = []
    for aid, meta in assets.items():
        tags = " ".join(meta.get("tags") or []).lower()
        cats = " ".join(meta.get("categories") or []).lower()
        if any(t in f"{tags} {cats}" for t in HDRI_TAGS):
            picked.append((aid, meta))
    picked.sort(key=lambda t: -(t[1].get("download_count") or 0))
    picked = picked[:limit]

    for aid, meta in picked:
        dest = os.path.join(outdir, f"{B.slugify(aid)}_2k.hdr")
        if os.path.exists(dest) and os.path.getsize(dest) > 10240:
            index.append({"cls": "hdri", "name": aid, "path": dest,
                          "source": "polyhaven", "license": "CC0"})
            continue
        try:
            with urllib.request.urlopen(f"{PH_API}/files/{aid}", timeout=90) as r:
                files = json.loads(r.read())
            url = files["hdri"]["2k"]["hdr"]["url"]
            with urllib.request.urlopen(url, timeout=300) as r:
                blob = r.read()
            if len(blob) < 10240:
                raise ValueError(f"tiny payload {len(blob)}")
            tmp = dest + ".part"
            with open(tmp, "wb") as f:
                f.write(blob)
            os.replace(tmp, dest)
            index.append({"cls": "hdri", "name": aid, "path": dest,
                          "source": "polyhaven", "license": "CC0"})
            print(f"[hdri] {aid} {len(blob)/1e6:.1f} MB", flush=True)
        except Exception as e:
            print(f"[hdri-skip] {aid}: {type(e).__name__} {e}", flush=True)
        time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-per-query", type=int, default=5)
    ap.add_argument("--hdri-limit", type=int, default=28)
    args = ap.parse_args()

    key = B.read_key()
    index = []

    for cls, queries in MAT_QUERIES.items():
        for q in queries:
            fetch_bk(cls, q, "material", args.limit_per_query, MAT_MAX, key, index)
            time.sleep(0.3)

    for q in SCENE_QUERIES:
        fetch_bk("interior", q, "scene", 4, SCENE_MAX, key, index)
        time.sleep(0.3)

    fetch_polyhaven(args.hdri_limit, index)

    out = os.path.join(ROOT, "index_stage2.json")
    with open(out, "w") as f:
        json.dump(index, f, indent=1)
    by = {}
    for e in index:
        by[e["cls"]] = by.get(e["cls"], 0) + 1
    print(f"\nSTAGE2 total={len(index)} by_class={by}")


if __name__ == "__main__":
    main()
