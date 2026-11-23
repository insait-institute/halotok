"""Generate one count scene end to end (same staging rules as gen_collide.py).

    python gen_count.py --seed 20001 --level 3 --split pilot
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C                      # noqa: E402
import count as B                       # noqa: E402
import qa_count as Q                    # noqa: E402
import validate as V                    # noqa: E402
from gen_collide import BLENDER, ROOT, reject   # noqa: E402



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--preview", default="", help="render only these frames to PNG in the work dir")
    ap.add_argument("--hidden", action="store_true", help="count_hidden: closed box, mixed shapes")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "dataset_tasks2"))
    a = ap.parse_args()
    family = "count_hidden" if a.hidden else "count"
    sid = f"{a.seed:07d}"
    work_root = os.path.join(ROOT, "dataset_tasks2_work", family, a.split)
    wd = os.path.join(work_root, sid)
    final = os.path.join(a.out_root, family, a.split, sid)
    os.makedirs(work_root, exist_ok=True)
    rec = {"family": family, "split": a.split, "seed": a.seed, "level": a.level}
    if os.path.exists(os.path.join(final, "metadata.json")):
        print(f"EXISTS {final}")
        return 0
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(wd)
    t0 = time.time()
    try:
        spec = B.sample_spec(a.seed, a.level, hidden=a.hidden)
    except RuntimeError as e:
        return reject(work_root, rec, f"placement: {e}", wd)
    run, ana = B.analyse(spec)
    why = B.sim_gate(spec, run, ana)
    if why:
        return reject(work_root, rec, f"sim: {why}", wd)
    qa = Q.build(spec, ana, np.random.default_rng([a.seed, 11]))
    t_sim = time.time() - t0

    names = [o["name"] for o in spec["objects"]]
    part_names = [p["name"] for p in spec["parts"] if not p.get("background")]
    ids = C.assign_mask_ids(names + part_names, np.random.default_rng([a.seed, 13]))
    F = C.NFRAMES
    ppos = np.zeros((F, len(spec["parts"]), 3), np.float32)
    pquat = np.zeros((F, len(spec["parts"]), 4), np.float32)
    for k, p in enumerate(spec["parts"]):        # every part, background ones included
        for f in range(F):
            if p.get("kinematic"):
                o, q = B.kinematic_pose(p, f / C.FPS)
            else:
                o, q = p["pos"], p.get("quat", [0, 0, 0, 1])
            ppos[f, k], pquat[f, k] = o, q
    json.dump(spec, open(os.path.join(wd, "spec.json"), "w"), indent=1)
    json.dump(ids, open(os.path.join(wd, "mask_ids.json"), "w"))
    np.savez_compressed(os.path.join(wd, "traj.npz"), pos=run["pos"].astype(np.float32),
                        quat=run["quat"].astype(np.float32), part_pos=ppos, part_quat=pquat)

    t1 = time.time()
    log = open(os.path.join(wd, "render.log"), "w")
    r = subprocess.run([BLENDER, "-b", "--factory-startup", "-noaudio", "-t", str(a.threads),
                        "--python", os.path.join(HERE, "render.py"), "--",
                        "--scene-dir", wd, "--samples", str(a.samples)]
                       + (["--preview", a.preview] if a.preview else []),
                       stdout=log, stderr=subprocess.STDOUT)
    log.close()
    if a.preview:
        print(f"PREVIEW {wd}", flush=True)
        return 0
    if r.returncode != 0 or not os.path.exists(os.path.join(wd, "rgb_real.mp4")):
        tail = open(os.path.join(wd, "render.log")).read()[-800:]
        return reject(work_root, rec, f"render failed rc={r.returncode}: {tail}", None)
    t_render = time.time() - t1

    seg = np.load(os.path.join(wd, "segmentation_real.npz"))["seg"]
    why = V.check_video_and_masks(os.path.join(wd, "rgb_real.mp4"), seg)
    if why:
        return reject(work_root, rec, f"format: {why}", wd)
    id_list = [ids[n] for n in names]
    cent, area = V.centroids(seg, id_list)
    stats = V.object_pixel_stats(area, id_list)
    vis = area >= C.MIN_VISIBLE_PX                         # [F, N]
    proj = np.load(os.path.join(wd, "proj.npz"))["proj"]
    why = V.check_time_axis(cent, area, proj, names)
    if why:
        return reject(work_root, rec, f"time axis: {why}", wd)
    # Every ball must be seen falling: visible on >= 2 frames between leaving the shelf and
    # its first landing (+1 frame). After landing it may be hidden, e.g. inside a bucket.
    for k, n in enumerate(names):
        h = ana["histories"][n]
        f0 = h["left_shelf_frame"]
        land = [t["frame"] for t in h["transitions"] if t["from"] == "shelf"]
        if f0 is None or not land:
            return reject(work_root, rec, f"visibility: cannot place the fall of {n}", wd)
        lo, hi = max(0, f0 - 1), min(F - 1, land[0] + 1)
        if vis[lo:hi + 1, k].sum() < 2:
            return reject(work_root, rec, f"visibility: {n} visible on {int(vis[lo:hi + 1, k].sum())} "
                                          f"frames of its fall (frames {lo}-{hi})", wd)
    # v2: every object that ends in a bucket is seen inside it within 6 frames of landing
    if spec.get("design") == "v2":
        for k, n in enumerate(names):
            h = ana["histories"][n]
            if not h["end"].startswith("bucket"):
                continue
            land = [t["frame"] for t in h["transitions"] if t["from"] == "shelf"][0]
            if not vis[land:land + 6, k].any():
                return reject(work_root, rec, f"inside-visibility: {n} not seen inside {h['end']} "
                                              f"within 6 frames of landing (frame {land})", wd)
    # hidden source: not one pixel of any object before it leaves the shelf
    if spec.get("hidden_source"):
        for k, n in enumerate(names):
            f0 = ana["histories"][n]["left_shelf_frame"]
            seen = int((area[:f0, k] > 0).sum())
            if seen:
                return reject(work_root, rec, f"hidden source: {n} shows pixels on {seen} frames "
                                              f"before it drops (frame {f0})", wd)
    # count_start needs every ball visible in one of the first frames
    early = vis[:6].any(0)
    dropped = []
    if not early.all():
        dropped = [q["kind"] for q in qa if q.get("needs_start_visibility")]
        qa = [q for q in qa if not q.get("needs_start_visibility")]

    rinfo = json.load(open(os.path.join(wd, "render.json")))
    objects = []
    for o in spec["objects"]:
        st = stats[ids[o["name"]]]
        objects.append({
            "name": o["name"], "mask_id": ids[o["name"]], "shape": o["shape"], "colour": o["colour"],
            "material": "plastic", "size_m": o["size_m"], "size_px": st["diam_px"],
            "frames_visible": st["frames_visible"],
            "start_position_m": [round(x, 4) for x in run["pos"][0, names.index(o["name"])].tolist()],
            "role": "counted", "is_distractor": False,
            "end_location": ana["labels_end"][o["name"]],
        })
    parts_meta = []
    for p in [p for p in spec["parts"] if not p.get("background")]:
        parts_meta.append({"name": p["name"], "mask_id": ids[p["name"]],
                           "kind": next((c["kind"] for c in spec["containers"] if c["name"] == p["name"]), p["name"]),
                           "position_m": [round(x, 4) for x in p["pos"]],
                           "moves": bool(p.get("kinematic"))})
    seg_id_roles = {
        "counted": sorted(ids[n] for n in names),
        "shelf": [ids["shelf"]], "paddle": [ids["paddle"]],
        "containers": {c["name"]: ids[c["name"]] for c in spec["containers"]},
        "counted_by_end_location": {},
    }
    for o in objects:
        seg_id_roles["counted_by_end_location"].setdefault(o["end_location"], []).append(o["mask_id"])
    pad = next(p for p in spec["parts"] if p["name"] == "paddle")
    meta = {
        "family": family, "scene_id": sid, "split": a.split, "seed": a.seed, "variant": spec["variant"],
        "source": "dataset_tasks2", "generator": "pybullet 3.2.7 physics + Blender Cycles render",
        "frames": C.NFRAMES, "fps": C.FPS, "video_resolution": [C.RES_X, C.RES_Y],
        "frame_index_base": 0, "time_of_frame_f_s": "f / fps",
        "sim_hz": spec["sim_hz"], "difficulty": spec["difficulty"],
        "camera": dict(spec["camera"], matrix_world=rinfo["camera_matrix_world"],
                       projection=rinfo["camera_projection"]),
        "objects": objects, "parts": parts_meta,
        "release": {"paddle_start_s": pad["push_start_s"], "paddle_duration_s": pad["push_duration_s"],
                    "left_shelf_frame": ana["left_shelf_frame"]},
        "mask_ids": {str(ids[n]): n for n in names + part_names}, "mask_dtype": "uint8",
        "seg_id_roles": seg_id_roles,
        "events": ana["events"], "counts": ana["counts"], "named_times": ana["named_times"],
        "histories": ana["histories"],
        "qa": qa, "qa_dropped_unverifiable": dropped,
        "facts": Q.facts(spec, ana),
        "hidden_source": bool(spec.get("hidden_source")), "design": spec.get("design", "v1"),
        "validation": {"time_axis": "ok", "every_fall_visible": "ok", "no_wall_crossing": "ok",
                       "invisible_before_drop": "ok" if spec.get("hidden_source") else "n/a",
                       "min_frames_visible": min(s["frames_visible"] for s in stats.values())},
        "timing_s": {"sim": round(t_sim, 1), "render": round(t_render, 1)},
        "definitions": {
            "in_container": "ball centre inside the bucket's interior volume (radius, floor to rim + 1 cm); "
                            "common.where()",
            "on_shelf": "count.on_shelf(): behind the shelf's front edge at shelf height",
            "on_table": "not in a container and centre within 1.6 radii of the table top",
            "visible": f">= {C.MIN_VISIBLE_PX} mask pixels",
            "end_counts": "where() at frame 80; the scene is rejected if any ball is still moving "
                          "or in the air there",
            "after_pour": f"{B.SETTLE_AFTER_POUR_S} s after the last ball leaves the shelf",
        },
    }
    os.makedirs(final, exist_ok=True)
    shutil.move(os.path.join(wd, "rgb_real.mp4"), os.path.join(final, "rgb_real.mp4"))
    shutil.move(os.path.join(wd, "segmentation_real.npz"), os.path.join(final, "segmentation_real.npz"))
    shutil.copy(os.path.join(wd, "traj.npz"), os.path.join(final, "sim_traj.npz"))
    tmp = os.path.join(final, "metadata.json.tmp")
    json.dump(meta, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(final, "metadata.json"))
    shutil.rmtree(wd, ignore_errors=True)
    end = ana["counts"]["end"]["where"]
    print(f"OK {family} {a.split} {sid} level={a.level} {spec['variant']} n={len(names)} "
          f"end={ {k: v['total'] for k, v in end.items() if v['total']} } qa={len(qa)} "
          f"sim={t_sim:.0f}s render={t_render:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
