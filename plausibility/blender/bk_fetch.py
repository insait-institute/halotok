#!/usr/bin/env python3
"""Headless BlenderKit asset fetcher.

Builds a local asset library under assets/library/<class>/<slug>.blend plus a
raw index.json. Assets are grouped by the *functional* role they play in a
scene rather than by BlenderKit's own categories:

  dressing     heavy furniture / large props -> passive colliders, set the scene
  interactable small loose props            -> dynamic bodies that get knocked around
  inserter     balls, toy cars, barrels     -> the object we insert in video B
  hdri         environment lighting

Run:  python3 bk_fetch.py [--limit-per-query N] [--dry-run]
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://www.blenderkit.com/api/v1"
KEY_PATH = os.path.expanduser("~/.blenderkit_key")
ROOT = "/scratch/sam_motamed/vidpairs/assets"
LIB = os.path.join(ROOT, "library")
ZERO_UUID = "00000000-0000-0000-0000-000000000000"

# BlenderKit assets above this are usually film-res props: slow to render, huge on disk.
MAX_FILE_BYTES = 80 * 1024 * 1024

QUERIES = {
    "dressing": [
        "wooden chair", "office chair", "dining table", "coffee table", "sofa",
        "bookshelf", "cabinet", "wooden desk", "stool", "sideboard",
        "armchair", "tv stand", "shelf unit", "wardrobe", "bench seat",
        "kitchen counter", "nightstand", "dresser", "filing cabinet", "console table",
    ],
    "interactable": [
        "cardboard box", "tin can", "plastic bottle", "glass bottle", "book",
        "coffee mug", "vase", "wicker basket", "flower pot", "paint bucket",
        "wooden crate small", "soda can", "cereal box", "toy block", "picture frame",
        "food can", "plastic cup", "storage bin", "watering can", "thermos",
    ],
    "inserter": [
        "soccer ball", "basketball", "bowling ball", "tennis ball", "beach ball",
        "toy car", "rubber ball", "marble sphere", "wooden barrel", "metal barrel",
        "car wheel", "skateboard", "billiard ball", "baseball", "volleyball",
        "toy truck", "bouncy ball", "melon", "pumpkin", "cannonball",
    ],
    "outdoor": [
        "wooden crate", "traffic cone", "trash can", "park bench", "rock boulder",
        "tree stump", "tire", "pallet", "oil drum", "concrete block",
        "flower bed", "bicycle", "garden chair", "picnic table", "mailbox",
    ],
}

HDRI_QUERIES = [
    "outdoor sunny", "overcast sky", "indoor studio", "warm interior",
    "sunset field", "city street", "garage interior", "forest clearing",
]


def read_key():
    with open(KEY_PATH) as f:
        return f.read().strip()


def req(url, key, as_json=True, timeout=90, retries=4):
    """GET with bearer auth + exponential backoff."""
    for attempt in range(retries):
        try:
            r = urllib.request.Request(url, headers={
                "Authorization": f"Bearer {key}",
                "Accept": "application/json",
                "User-Agent": "vidpairs-fetch/1.0",
            })
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                data = resp.read()
            return json.loads(data) if as_json else data
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            code = getattr(e, "code", None)
            if code in (401, 403):                      # auth problem: never retryable
                raise RuntimeError(f"auth failed ({code}) on {url}") from e
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt + 0.5)
    raise RuntimeError("unreachable")


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]


def search(query, key, asset_type="model", page_size=24):
    q = urllib.parse.quote_plus(f"{query} asset_type:{asset_type}")
    url = f"{API}/search/?query={q}&page_size={page_size}"
    return (req(url, key).get("results") or [])


def quality(rec):
    """BlenderKit returns ratingsAverage as a dict of sub-scores; quality is 0-10."""
    ra = rec.get("ratingsAverage")
    if isinstance(ra, dict):
        q = ra.get("quality")
        if isinstance(q, (int, float)):
            return float(q)
    elif isinstance(ra, (int, float)):
        return float(ra)
    return 0.0


def pick_blend(rec):
    for f in (rec.get("files") or []):
        if f.get("fileType") == "blend":
            return f
    return None


def download_asset(rec, cls, key, dry_run=False):
    """Resolve the signed URL for an asset's .blend and stream it to the library."""
    bf = pick_blend(rec)
    if not bf:
        return None, "no blend file"
    if not rec.get("canDownload"):
        return None, f"not downloadable ({rec.get('canDownloadError')})"
    try:
        size = int(bf.get("fileUploadSize") or 0)
    except (TypeError, ValueError):
        size = 0
    if size > MAX_FILE_BYTES:
        return None, f"too large ({size/1e6:.0f} MB)"

    slug = f"{slugify(rec.get('name') or 'asset')}__{(rec.get('assetBaseId') or '')[:8]}"
    outdir = os.path.join(LIB, cls)
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, f"{slug}.blend")
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return dest, "cached"
    if dry_run:
        return dest, "dry-run"

    meta = req(f"{bf['downloadUrl']}?scene_uuid={ZERO_UUID}", key)
    signed = meta.get("filePath")
    if not signed:
        return None, "no filePath in download response"
    blob = req(signed, key, as_json=False, timeout=300)
    if len(blob) < 1024:
        return None, f"suspiciously small payload ({len(blob)} B)"
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, dest)
    return dest, "downloaded"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-per-query", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    key = read_key()
    os.makedirs(LIB, exist_ok=True)
    index, stats = [], {}

    plan = [(cls, q, "model") for cls, qs in QUERIES.items() for q in qs]
    plan += [("hdri", q, "hdr") for q in HDRI_QUERIES]

    for cls, query, atype in plan:
        try:
            results = search(query, key, asset_type=atype)
        except Exception as e:
            print(f"[search-fail] {cls}/{query}: {e}", flush=True)
            continue
        # prefer well-rated, reasonably sized assets
        results = [r for r in results if r.get("canDownload") and pick_blend(r)]
        results.sort(key=lambda r: (-quality(r), int(pick_blend(r).get("fileUploadSize") or 0)))
        chosen = results[: args.limit_per_query]

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(download_asset, r, cls, key, args.dry_run): r for r in chosen}
            for fut in as_completed(futs):
                rec = futs[fut]
                try:
                    path, status = fut.result()
                except Exception as e:
                    path, status = None, f"error {type(e).__name__}: {e}"
                stats[status.split(" ")[0]] = stats.get(status.split(" ")[0], 0) + 1
                if path and status in ("downloaded", "cached", "dry-run"):
                    index.append({
                        "cls": cls,
                        "query": query,
                        "name": rec.get("name"),
                        "asset_base_id": rec.get("assetBaseId"),
                        "asset_type": rec.get("assetType"),
                        "category": rec.get("category"),
                        "tags": rec.get("tags"),
                        "license": rec.get("license"),
                        "quality": quality(rec),
                        "bytes": int(pick_blend(rec).get("fileUploadSize") or 0),
                        "path": path,
                    })
                else:
                    print(f"[skip] {cls}/{query} '{rec.get('name')}': {status}", flush=True)
        print(f"[done] {cls}/{query}: kept {len(chosen)}", flush=True)
        time.sleep(0.4)   # be polite to the API

    with open(os.path.join(ROOT, "index_raw.json"), "w") as f:
        json.dump(index, f, indent=1)
    by_cls = {}
    for e in index:
        by_cls[e["cls"]] = by_cls.get(e["cls"], 0) + 1
    print(f"\nINDEX total={len(index)} by_class={by_cls}")
    print(f"STATUS {stats}")


if __name__ == "__main__":
    main()
