"""Generate one collide / collide_predict scene end to end.

    python gen_collide.py --seed 1001 --level 2 --split pilot [--predict]

Work happens in ~/Qwen3-VL/dataset_tasks2_work/... (outside the dataset tree). Only an
accepted scene is moved into ~/Qwen3-VL/dataset_tasks2/<family>/<split>/<scene_id>/;
a rejected one leaves nothing in the dataset tree, just a line in the work dir's
rejects.jsonl.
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
import collide as A                     # noqa: E402
import qa_collide as Q                  # noqa: E402
import validate as V                    # noqa: E402

ROOT = os.path.expanduser("~/Qwen3-VL")
BLENDER = os.path.expanduser("~/vidpairs/tools/blender/blender")


def reject(work_root, rec, reason, wd=None):
    rec = dict(rec, reason=reason, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(os.path.join(work_root, "rejects.jsonl"), "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    if wd and not os.environ.get("KEEP_REJECTED"):      # KEEP_REJECTED=1 keeps files for debugging
        shutil.rmtree(wd, ignore_errors=True)
    print(f"REJECT {rec}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--level", type=int, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--preview", default="", help="render only these frames to PNG in the work dir")
    ap.add_argument("--out-root", default=os.path.join(ROOT, "dataset_tasks2"))
    a = ap.parse_args()
    family = "collide_predict" if a.predict else "collide"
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

    # ---- simulate --------------------------------------------------------------
    try:
        spec = A.sample_spec(a.seed, a.level, predict=a.predict)
    except RuntimeError as e:
        return reject(work_root, rec, f"placement: {e}", wd)
    rng = np.random.default_rng([a.seed, 7])
    run, ana = A.analyse(spec, rng)
    why = A.sim_gate(spec, run, ana)
    if why:
        return reject(work_root, rec, f"sim: {why}", wd)
    qa = Q.build(spec, ana, np.random.default_rng([a.seed, 11]))
    if len(qa) < 3:
        return reject(work_root, rec, f"only {len(qa)} questions", wd)
    t_sim = time.time() - t0

    names = [o["name"] for o in spec["objects"]]
    ids = C.assign_mask_ids(names, np.random.default_rng([a.seed, 13]))
    json.dump(spec, open(os.path.join(wd, "spec.json"), "w"), indent=1)
    json.dump(ids, open(os.path.join(wd, "mask_ids.json"), "w"))
    np.savez_compressed(os.path.join(wd, "traj.npz"), pos=run["pos"].astype(np.float32),
                        quat=run["quat"].astype(np.float32))

    # ---- render ----------------------------------------------------------------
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

    # ---- validate against the render ---------------------------------------------
    seg = np.load(os.path.join(wd, "segmentation_real.npz"))["seg"]
    why = V.check_video_and_masks(os.path.join(wd, "rgb_real.mp4"), seg)
    if why:
        return reject(work_root, rec, f"format: {why}", wd)
    id_list = [ids[n] for n in names]
    cent, area = V.centroids(seg, id_list)
    stats = V.object_pixel_stats(area, id_list)
    low = [n for n in names if stats[ids[n]]["frames_visible"] < 10]
    if low:
        return reject(work_root, rec, f"visibility: {len(low)} objects visible on <10 frames", wd)
    proj = np.load(os.path.join(wd, "proj.npz"))["proj"]
    why = V.check_time_axis(cent, area, proj, names)
    if why:
        return reject(work_root, rec, f"time axis: {why}", wd)
    tgt = next(o["name"] for o in spec["objects"] if o["role"] == "target")
    chain = ana["cause_graph"][tgt]["chain"]
    pairs = []
    for x, y in zip(chain[:-1], chain[1:]):
        ev = next((e for e in ana["events"] if e["type"] == "collision" and set(e["objects"]) == {x, y}), None)
        if ev is None:
            return reject(work_root, rec, f"no logged collision between chain links {x},{y}", wd)
        if ev["frame"] <= C.NFRAMES - 1:
            pairs.append((ev["frame"], ids[x], ids[y], f"{x}->{y}"))
    diam = {i: s["diam_px"] for i, s in stats.items()}
    why = V.check_contacts(seg, pairs, diam)
    if why:
        return reject(work_root, rec, f"contact: {why}", wd)
    # did_move answers measured on screen: moved objects shift, still ones do not
    for q in qa:
        if q["kind"] != "did_move":
            continue
        k = names.index(q["about"][0])
        p = proj[:, k]
        shift = float(np.nanmax(np.linalg.norm(p - p[0], axis=1)))
        if q["answer"] == "yes" and shift < 3.0:
            return reject(work_root, rec, f"did_move yes but {q['about'][0]} shifts {shift:.1f} px on screen", wd)
        if q["answer"] == "no" and shift > 1.0:
            return reject(work_root, rec, f"did_move no but {q['about'][0]} shifts {shift:.1f} px on screen", wd)

    # ---- metadata ----------------------------------------------------------------
    rinfo = json.load(open(os.path.join(wd, "render.json")))
    objects = []
    for o in spec["objects"]:
        st = stats[ids[o["name"]]]
        objects.append({
            "name": o["name"], "mask_id": ids[o["name"]], "shape": o["shape"],
            "colour": o["colour"], "size_word": o["size_word"], "material": "plastic",
            "size_m": o["size_m"], "size_px": st["diam_px"], "frames_visible": st["frames_visible"],
            "start_position_m": [round(x, 4) for x in o["start_pos"]],
            "initial_velocity_m_s": o.get("init_vel"), "role": o["role"],
            "is_distractor": o["is_distractor"], "description": C.describe(o, spec["objects"]),
        })
    roles = {}
    for o in objects:
        roles.setdefault(o["role"], []).append(o["mask_id"])
    seg_id_roles = {
        "target": roles.get("target", []), "launcher": roles.get("launcher", []),
        "mid": roles.get("mid", []), "chain_in_order": [ids[n] for n in chain],
        "distractors": sorted(roles.get("distractor", []) + roles.get("distractor_near", [])),
        "distractors_near_chain": roles.get("distractor_near", []),
        "moving_distractors": roles.get("moving_distractor", []),
    }
    for q in qa:
        q["about_mask_ids"] = [ids[n] for n in q["about"]]
    meta = {
        "family": family, "scene_id": sid, "split": a.split, "seed": a.seed,
        "source": "dataset_tasks2", "generator": "pybullet 3.2.7 physics + Blender Cycles render",
        "frames": C.NFRAMES, "fps": C.FPS, "video_resolution": [C.RES_X, C.RES_Y],
        "frame_index_base": 0, "time_of_frame_f_s": "f / fps",
        "sim_frames": spec["sim_frames"], "sim_hz": spec["sim_hz"],
        "difficulty": spec["difficulty"],
        "camera": dict(spec["camera"], matrix_world=rinfo["camera_matrix_world"],
                       projection=rinfo["camera_projection"]),
        "objects": objects,
        "mask_ids": {str(ids[n]): n for n in names}, "mask_dtype": "uint8",
        "seg_id_roles": seg_id_roles,
        "events": ana["events"],
        "cause_graph": ana["cause_graph"],
        "counterfactuals": ana["counterfactuals"],
        "motion_states": ana["motion_states"],
        "motion_states_after_clip": ana.get("motion_states_after_clip"),
        "determinism": ana["determinism"],
        "qa": qa,
        "facts": Q.facts(spec, ana),
        "validation": {"time_axis": "ok", "contacts_checked": len(pairs),
                       "min_frames_visible": min(s["frames_visible"] for s in stats.values())},
        "timing_s": {"sim": round(t_sim, 1), "render": round(t_render, 1)},
        "definitions": {
            "moved": f"max centre displacement >= max({C.MOVED_MIN_M} m, {C.MOVED_MIN_FRAC} x size); "
                     f"still <= {C.STILL_MAX_M} m; otherwise ambiguous and never asked about",
            "visible": f">= {C.MIN_VISIBLE_PX} mask pixels",
            "collision": "onset of physical contact between two objects (pybullet contact points), "
                         "after >= 0.06 s apart",
            "cause": "the moving object(s) in contact at the substep an object first exceeds "
                     f"{C.SPEED_EPS} m/s",
            "counterfactual": "full re-simulation with the object made static and non-colliding; "
                              "every other body keeps its index, so a re-run with nothing removed "
                              "is bit-identical",
        },
    }
    os.makedirs(final, exist_ok=True)
    shutil.move(os.path.join(wd, "rgb_real.mp4"), os.path.join(final, "rgb_real.mp4"))
    shutil.move(os.path.join(wd, "segmentation_real.npz"), os.path.join(final, "segmentation_real.npz"))
    shutil.copy(os.path.join(wd, "traj.npz"), os.path.join(final, "sim_traj.npz"))
    tmp = os.path.join(final, "metadata.json.tmp")
    json.dump(meta, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(final, "metadata.json"))       # metadata last: marks complete
    shutil.rmtree(wd, ignore_errors=True)
    print(f"OK {family} {a.split} {sid} level={a.level} n_obj={len(objects)} qa={len(qa)} "
          f"sim={t_sim:.0f}s render={t_render:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
