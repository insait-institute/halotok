"""Box reveal: what goes under the box is what comes back out.

A large opaque box is lowered over two to four objects, held there, then lifted. The
plausible clip reveals exactly what it covered. The implausible one reveals something
changed while it was hidden -- two objects swapped places, one grew, one changed colour.

WHY THIS CATEGORY IS BETTER POSED THAN THE TURNTABLE. On the turntable the front returns
only after a full rotation, so before/after frames differ by the object having moved
through space, and any measurement has to separate "the surface changed" from "the pose
changed". Here nothing moves: same camera, same lighting, same pose. The measurement is a
direct pixel comparison of identical geometry, before cover against after reveal.

AND THE CHANGE CANNOT LEAK. The box CONTAINS the objects -- its interior encloses their
bounding boxes and the camera sits outside it -- so occlusion is geometric certainty, not
something to measure and gate on. That also means the change may be as large as we like
without making the clip solvable early, which is the trap the turntable's height-stretch
fell into: a change visible mid-turn needs no memory of the opening.

ORDER SWAP IS A DIFFERENT ABILITY. Nothing else in this dataset tests which object was
where. It cannot be read off any single frame -- only from a before/after correspondence.

    plausible    the revealed objects match the covered ones
    implausible  they do not, and the change happened under the box

Two objects that look alike make a swap invisible, so the pair is checked for
distinguishability BEFORE rendering rather than filtered afterwards -- the same silent
no-op that cost four categories a lot of wasted renders.

    blender -b --python box_pairgen.py -- --seed 1 --out DIR [--samples 40]
"""
import argparse
import json
import math
import os
import shutil
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairgen as P  # noqa: E402

NFRAMES = P.NFRAMES
FPS = P.FPS
IMPL_MODE = os.environ.get("IMPL_MODE", "0") == "1"

N_OBJ_LO = int(os.environ.get("BOX_N_OBJ_LO", "2"))
N_OBJ_HI = int(os.environ.get("BOX_N_OBJ_HI", "4"))
OBJ_SIZE = float(os.environ.get("BOX_OBJ_SIZE", "0.26"))
OBJ_GAP = float(os.environ.get("BOX_OBJ_GAP", "0.34"))     # centre spacing, m
BOX_MARGIN = float(os.environ.get("BOX_MARGIN", "0.20"))   # clearance inside the box, m
# Walls sink slightly below the floor plane: starting them at exactly z=0 left a
# sliver when the floor was not exactly there, which is what the cover gate caught.
BOX_SINK = float(os.environ.get("BOX_SINK", "0.03"))
# A few anti-aliased pixels along the box edge is not a leak; a thousand is. Demanding
# exactly zero asks rendering for something it cannot give.
GATE_COVER_MAX_PX = int(os.environ.get("GATE_COVER_MAX_PX", "60"))
BOX_WALL = float(os.environ.get("BOX_WALL", "0.012"))

# Timeline. The box must be fully down for a decent stretch, and there must be clean
# visible frames on BOTH sides -- the comparison needs an uncovered before and after.
F_DOWN_A = int(os.environ.get("BOX_DOWN_A", "16"))   # starts descending
F_DOWN_B = int(os.environ.get("BOX_DOWN_B", "28"))   # fully covering
F_UP_A = int(os.environ.get("BOX_UP_A", "52"))       # starts lifting
F_UP_B = int(os.environ.get("BOX_UP_B", "64"))       # fully clear
# How much wider than the cover to frame. 1.0 fits it exactly edge to edge; a little over
# leaves the objects large without cropping the cover as it descends.
BOX_CAM_MARGIN = float(os.environ.get("BOX_CAM_MARGIN", "1.70"))
F_PRE = int(os.environ.get("BOX_F_PRE", "12"))       # measured: before cover
F_POST = int(os.environ.get("BOX_F_POST", "74"))     # measured: after reveal

TONES = [(0.78, 0.16, 0.14), (0.13, 0.34, 0.72), (0.93, 0.72, 0.12),
         (0.16, 0.55, 0.28), (0.55, 0.20, 0.62), (0.90, 0.45, 0.10)]

MODES = tuple(os.environ.get("BOX_MODES", "order,size,colour").split(","))

# Distinguishability floor for an order swap: two objects that project to similar areas
# AND similar colours swap invisibly. Checked before rendering.
SWAP_AREA_RATIO = float(os.environ.get("SWAP_AREA_RATIO", "1.25"))
SWAP_COL_DIST = float(os.environ.get("SWAP_COL_DIST", "0.35"))

SIZE_UP_LO = float(os.environ.get("SIZE_UP_LO", "1.35"))
SIZE_UP_HI = float(os.environ.get("SIZE_UP_HI", "1.60"))
SIZE_DN_LO = float(os.environ.get("SIZE_DN_LO", "0.58"))
SIZE_DN_HI = float(os.environ.get("SIZE_DN_HI", "0.74"))

# Measured over the union of the object masks. The plausible branch must come back
# essentially identical; the implausible branch must prove it deviated. That second gate
# is the one that has caught every silent no-op in this dataset.
GATE_PLAUS_CHANGED = float(os.environ.get("GATE_PLAUS_CHANGED", "0.012"))
GATE_IMPL_CHANGED = float(os.environ.get("GATE_IMPL_CHANGED", "0.16"))
# Objects must be clearly visible in the measured frames, or "unchanged" is vacuous.
# 1200 was a guess made before any measurement and rejected scenes at 899 px that are
# perfectly usable. The real failures measure 0 px, so the gap between "small" and
# "absent" is wide and the threshold sits comfortably at 450.
GATE_MIN_OBJ_PX = int(os.environ.get("GATE_MIN_OBJ_PX", "450"))
# Samples for the two preflight frames. They are only measured, never kept, so this
# only has to be high enough that the index pass and the pixel diff are stable.
PREFLIGHT_SAMPLES = int(os.environ.get("BOX_PREFLIGHT_SAMPLES", "8"))


def log(msg):
    print(f"[box] {msg}", flush=True)


def bbox_world(ob):
    """(min, max) corners in world space."""
    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def make_box(name, inner_lo, inner_hi, rng):
    """A five-sided open-bottom box that CONTAINS inner_lo..inner_hi with margin.

    Open bottom so it sits over the objects rather than intersecting the floor, and so
    the interior is genuinely empty -- a solid cube would clip whatever it came down on.
    """
    m = BOX_MARGIN
    lo = Vector((inner_lo.x - m, inner_lo.y - m, -BOX_SINK))
    # lid gets margin ABOVE the objects, and the whole shell starts below the floor
    hi = Vector((inner_hi.x + m, inner_hi.y + m, inner_hi.z + m * 1.5))
    sx, sy, sz = hi.x - lo.x, hi.y - lo.y, hi.z - lo.z
    cx, cy = (lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5

    parts = []
    t = BOX_WALL
    # four walls + a lid; no floor
    specs = [
        ("PX", (cx + sx * 0.5, cy, lo.z + sz * 0.5), (t, sy, sz)),
        ("NX", (cx - sx * 0.5, cy, lo.z + sz * 0.5), (t, sy, sz)),
        ("PY", (cx, cy + sy * 0.5, lo.z + sz * 0.5), (sx, t, sz)),
        ("NY", (cx, cy - sy * 0.5, lo.z + sz * 0.5), (sx, t, sz)),
        ("TOP", (cx, cy, lo.z + sz), (sx, sy, t)),
    ]
    for tag, loc, dim in specs:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        ob = bpy.context.object
        ob.name = f"{name}_{tag}"
        ob.scale = (dim[0], dim[1], dim[2])
        parts.append(ob)

    # join into one object so it animates and masks as a single thing
    bpy.ops.object.select_all(action="DESELECT")
    for ob in parts:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    box = bpy.context.object
    box.name = name
    tone = rng.choice([(0.42, 0.30, 0.22), (0.30, 0.32, 0.36), (0.52, 0.44, 0.30)])
    P.assign(box, P.simple_material(f"{name}Mat", tone, roughness=0.7))
    # join() keeps parts[0]'s origin, which is at MID-HEIGHT, not at the base. So the
    # resting pose is this location.z -- animating to 0 would bury the lower half.
    return box, sz, float(box.location.z)


def animate_box(box, lift_h, z_down):
    """Above -> down over the objects -> hold -> up again. Keyframed, no solver.

    z_down is the box's location.z AS BUILT, i.e. the pose whose geometry rests on the
    floor. It is NOT zero: join() left the origin at mid-height, and animating to zero is
    what buried half the shell (and lowered the lid enough for objects to show above it).

    Nothing here needs physics: the box is a moving occluder, and keyframing makes the
    covered window exact rather than approximate. Rigid bodies would also fight the
    keyframes, which is a trap this project has already hit.
    """
    # Well clear: a box parked just above the objects still occludes them from a low
    # camera, which is what rejected 43 of 50 scenes for '0 px at the measured frames'.
    z_up = z_down + lift_h + 0.75
    for f, z in ((1, z_up), (F_DOWN_A, z_up), (F_DOWN_B, z_down),
                 (F_UP_A, z_down), (F_UP_B, z_up), (NFRAMES, z_up)):
        box.location.z = z
        box.keyframe_insert("location", index=2, frame=f)
    ad = box.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
    return z_up


def col_dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def build(seed, impl):
    import random
    rng = random.Random(seed * 7919 + 13)
    P.deselect_all()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    scn = bpy.context.scene
    scn.frame_start, scn.frame_end = 1, NFRAMES
    scn.render.fps = FPS

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_indoor(rng, lib)
    cam, cam_info = P.build_camera(rng, scn, env)

    # ---- everything random is drawn BEFORE the branch, so both halves match ----
    n_obj = rng.randint(N_OBJ_LO, N_OBJ_HI)
    recs = rng.sample(lib.records, min(len(lib.records), n_obj * 8))

    objs, tones, sizes = [], [], []
    xs = [(i - (n_obj - 1) * 0.5) * OBJ_GAP for i in range(n_obj)]
    ri = 0
    for i in range(n_obj):
        ob = None
        while ob is None and ri < len(recs):
            sz = OBJ_SIZE * rng.uniform(0.82, 1.06)
            ob = P.instance_asset(recs[ri], sz, f"box_obj_{i}")
            ri += 1
        if ob is None:
            return None, f"could not instance object {i}"
        lo, hi = bbox_world(ob)
        ob.location = (xs[i], rng.uniform(-0.03, 0.03), -lo.z)
        bpy.context.view_layer.update()
        tone = TONES[i % len(TONES)] if i < len(TONES) else rng.choice(TONES)
        P.assign(ob, P.simple_material(f"BoxObjMat{i}", tone, roughness=0.5))
        objs.append(ob)
        tones.append(tone)
        sizes.append(max(bbox_world(ob)[1] - bbox_world(ob)[0]))

    bpy.context.view_layer.update()
    # box sized to CONTAIN every object -> occlusion is geometry, not a measurement
    lo = Vector((min(bbox_world(o)[0].x for o in objs),
                 min(bbox_world(o)[0].y for o in objs), 0.0))
    hi = Vector((max(bbox_world(o)[1].x for o in objs),
                 max(bbox_world(o)[1].y for o in objs),
                 max(bbox_world(o)[1].z for o in objs)))
    box, box_h, box_z_down = make_box("COVER", lo, hi, rng)
    lift = animate_box(box, box_h, box_z_down)

    # camera must see the objects AND sit outside the box
    aim = Vector(((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, hi.z * 0.55))

    info = {"scenario": "box_reveal", "seed": seed, "impl": impl,
            "n_objects": n_obj, "box_h": round(box_h, 4),
            "box_z_down": round(box_z_down, 4),
            "cover_frames": [F_DOWN_B, F_UP_A],
            "measured_frames": [F_PRE, F_POST],
            "camera": cam_info}
    return {"scn": scn, "cam": cam, "objs": objs, "box": box, "rng": rng,
            "tones": tones, "sizes": sizes, "aim": aim, "info": info,
            "env": env, "lift": lift}, None


def apply_violation(built, rng):
    """Change something while the box is down. Returns (mode, detail) or (None, reason)."""
    objs, tones, sizes = built["objs"], built["tones"], built["sizes"]
    swap_f = (F_DOWN_B + F_UP_A) // 2
    modes = [m for m in MODES if m != "order" or len(objs) >= 2]
    mode = os.environ.get("BOX_MODE") or rng.choice(modes)

    def key_loc(ob, before, after):
        for f, v in ((1, before), (swap_f - 1, before), (swap_f, after), (NFRAMES, after)):
            ob.location = v
            ob.keyframe_insert("location", frame=f)

    if mode == "order":
        # pick the most DISTINGUISHABLE pair, then require it clears the floor --
        # swapping two similar objects is invisible and would burn a render
        best, bi, bj = -1.0, 0, 1
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                ar = max(sizes[i], sizes[j]) / max(1e-6, min(sizes[i], sizes[j]))
                cd = col_dist(tones[i], tones[j])
                score = max(ar / SWAP_AREA_RATIO, cd / SWAP_COL_DIST)
                if score > best:
                    best, bi, bj = score, i, j
        ar = max(sizes[bi], sizes[bj]) / max(1e-6, min(sizes[bi], sizes[bj]))
        cd = col_dist(tones[bi], tones[bj])
        if ar < SWAP_AREA_RATIO and cd < SWAP_COL_DIST:
            return None, (f"no distinguishable pair to swap (best area ratio {ar:.2f} < "
                          f"{SWAP_AREA_RATIO}, colour dist {cd:.2f} < {SWAP_COL_DIST})")
        a, b = objs[bi], objs[bj]
        pa, pb = tuple(a.location), tuple(b.location)
        key_loc(a, pa, (pb[0], pa[1], pa[2]))
        key_loc(b, pb, (pa[0], pb[1], pb[2]))
        detail = {"swapped": [bi, bj], "area_ratio": round(ar, 3),
                  "colour_dist": round(cd, 3)}
        holder = a

    elif mode == "size":
        i = rng.randrange(len(objs))
        ob = objs[i]
        f = (rng.uniform(SIZE_UP_LO, SIZE_UP_HI) if rng.random() < 0.5
             else rng.uniform(SIZE_DN_LO, SIZE_DN_HI))
        s0 = tuple(ob.scale)
        s1 = tuple(v * f for v in s0)
        # keep it standing on the floor: the origin is not the base, so re-seat it
        lo0 = bbox_world(ob)[0].z
        z0 = float(ob.location.z)
        for fr, sv in ((1, s0), (swap_f - 1, s0), (swap_f, s1), (NFRAMES, s1)):
            ob.scale = sv
            ob.location.z = z0 if sv == s0 else z0 - (lo0 * (f - 1.0))
            ob.keyframe_insert("scale", frame=fr)
            ob.keyframe_insert("location", index=2, frame=fr)
        detail = {"object": i, "factor": round(f, 3)}
        holder = ob

    else:  # colour
        i = rng.randrange(len(objs))
        ob = objs[i]
        old = tones[i]
        new = max((t for t in TONES if t != old), key=lambda t: col_dist(t, old))
        mat = ob.active_material
        if mat is None or not mat.use_nodes:
            return None, "object has no node material to recolour"
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            return None, "no principled BSDF to key"
        sock = bsdf.inputs["Base Color"]
        for fr, v in ((1, old), (swap_f - 1, old), (swap_f, new), (NFRAMES, new)):
            sock.default_value = (*v, 1.0)
            sock.keyframe_insert("default_value", frame=fr)
        detail = {"object": i, "from": [round(x, 3) for x in old],
                  "to": [round(x, 3) for x in new],
                  "colour_dist": round(col_dist(old, new), 3)}
        holder = mat.node_tree

    # The keys must actually have attached. A missing action means the change silently
    # did not happen, which is how the turntable shipped identical twins twice.
    ad = getattr(holder, "animation_data", None)
    act = getattr(ad, "action", None) if ad else None
    if act is None:
        return None, f"keyframes did not attach for mode {mode}"
    for fc in act.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"
    detail["swap_frame"] = swap_f
    detail["mode"] = mode
    return mode, detail


def assign_ids(objs, box):
    """Box gets id 1, each object its own id. Ids track objects, not positions --
    after an order swap object 2's id appears where object 3's was, which is the
    correct reading of "which object is this"."""
    for ob in bpy.data.objects:
        ob.pass_index = 0
    ids = {}
    box.pass_index = 1
    ids["1"] = {"obj_name": box.name, "role": "box"}
    for i, ob in enumerate(objs):
        ob.pass_index = 2 + i
        ids[str(2 + i)] = {"obj_name": ob.name, "role": f"object_{i}"}
    return ids


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--no-preflight", action="store_true",
                    help="skip the cheap two-frame check and always render in full")
    ap.add_argument("--sim-only", action="store_true")
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"box_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)

    built, err = build(a.seed, IMPL_MODE)
    if built is None:
        log(f"BUILD FAIL seed={a.seed}: {err}")
        return 2
    scn, cam, objs, box = built["scn"], built["cam"], built["objs"], built["box"]
    rng = built["rng"]
    meta = dict(built["info"])
    meta.update({"frames": NFRAMES, "fps": FPS,
                 "video_resolution": [P.RES_X, P.RES_Y]})

    # point the camera across the objects, and check it is OUTSIDE the box so the
    # cover actually covers -- inside, the lid would fill the frame instead
    for c in list(cam.constraints):
        cam.constraints.remove(c)
    cam.animation_data_clear()
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=built["aim"])
    tgt = bpy.context.object
    tgt.name = "CAM_TARGET"
    tgt.hide_render = True
    con = cam.constraints.new("TRACK_TO")
    con.target = tgt
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    cam.data.lens = float(os.environ.get("BOX_CAM_LENS", "40.0"))
    # Solve the distance. P.build_camera frames the ROOM, which leaves this cluster of
    # small objects tiny or out of shot -- the "0 px at the measured frames" rejections.
    # Place the camera where the cover's footprint just fills the horizontal FOV.
    _rng = built["rng"]
    _aim = built["aim"]
    _blo, _bhi = bbox_world(box)
    _radius = max(_bhi.x - _blo.x, _bhi.y - _blo.y) * 0.5
    _half_fov = math.atan((cam.data.sensor_width * 0.5) / cam.data.lens)
    _dist = (_radius / math.tan(_half_fov)) * BOX_CAM_MARGIN
    # Drawn before apply_violation, from the shared rng, so both branches get one camera.
    _az = math.radians(_rng.uniform(-38.0, 38.0))
    _el = math.radians(_rng.uniform(22.0, 32.0))
    cam.location = (_aim.x + math.cos(_el) * math.sin(_az) * _dist,
                    _aim.y - math.cos(_el) * math.cos(_az) * _dist,
                    _aim.z + math.sin(_el) * _dist)
    meta_cam_az = round(math.degrees(_az), 2)
    meta_cam_el = round(math.degrees(_el), 2)
    # meta is copied from built["info"] further up, so writing only to info would drop
    # these. Recorded because a pair sharing one camera is something to be able to check.
    for _k, _v in (("camera_az_deg", meta_cam_az), ("camera_el_deg", meta_cam_el),
                   ("camera_dist", round(_dist, 4))):
        built["info"][_k] = _v
        meta[_k] = _v
    bpy.context.view_layer.update()

    blo, bhi = bbox_world(box)
    cl = cam.matrix_world.translation
    if (blo.x <= cl.x <= bhi.x and blo.y <= cl.y <= bhi.y and cl.z <= bhi.z):
        log(f"REJECT seed={a.seed} camera is inside the box footprint")
        return 0

    if IMPL_MODE:
        mode, detail = apply_violation(built, rng)
        if mode is None:
            log(f"REJECT seed={a.seed} {detail}")
            return 0
        meta["change_mode"] = mode
        meta["change_detail"] = detail
        log(f"violation [{mode}] at frame {detail['swap_frame']}: {detail}")
    else:
        meta["change_mode"] = None
        meta["change_detail"] = None

    if a.sim_only:
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        return 0

    meta["gpu_devices"] = P.configure_render(scn, a.samples)

    # Pass indices must exist before anything measures the IndexOB mask. The real call
    # further down also populates meta["mask_ids"]; this one is idempotent.
    assign_ids(objs, box)

    # ---- preflight -------------------------------------------------------------------
    # Both gates below read only frames F_PRE and F_POST. Render just those two at low
    # samples and apply the real thresholds now, so a scene that cannot pass costs seconds
    # instead of a full 81-frame pass. 38% of tasks were producing a pair; the rest were
    # paying the whole render to find that out.
    if not a.no_preflight:
        _pf_dir = os.path.join(sd, "_pf")
        _pf_idx = os.path.join(sd, "_pf_idx")
        import numpy as np
        from liquid_pairgen import _load_gray
        _pf_node = _setup_index_output(scn, _pf_idx)
        _old_samples = scn.cycles.samples
        _old_start, _old_end, _old_step = scn.frame_start, scn.frame_end, scn.frame_step
        scn.cycles.samples = PREFLIGHT_SAMPLES
        os.makedirs(_pf_dir, exist_ok=True)
        try:
            # Animation path with a stride, so only F_PRE and F_POST render but the
            # compositor File Output node still fires and names files as usual.
            scn.frame_start, scn.frame_end = F_PRE, F_POST
            scn.frame_step = F_POST - F_PRE
            scn.render.filepath = os.path.join(_pf_dir, "f")
            bpy.ops.render.render(animation=True)
            scn.frame_step = 1
            # Reuse the real mask reader so the preflight measures exactly what the
            # final gate measures. It stacks in filename order, so row 0 is F_PRE.
            _pf_npz = os.path.join(sd, "_pf_seg.npz")
            _pf_ok = _collect_index_masks(_pf_idx, _pf_npz)
            _pf_seg = np.load(_pf_npz)["seg"] if _pf_ok else None
        finally:
            scn.cycles.samples = _old_samples
            scn.frame_start, scn.frame_end = _old_start, _old_end
            scn.frame_step = _old_step
            if _pf_node is not None:
                _pf_node.mute = True

        _verdict = None
        if _pf_seg is None:
            # Could not measure. Not a pass -- see the gate notes further down; an
            # unmeasurable scene is exactly the thing that used to slip through.
            _verdict = "preflight could not read the index pass"
        else:
            _oid = list(range(2, 2 + len(objs)))
            _on = (np.isin(_pf_seg[0], _oid) | np.isin(_pf_seg[1], _oid))
            _px = int(_on.sum())
            if _px < GATE_MIN_OBJ_PX:
                _verdict = (f"objects barely visible ({_px} px < {GATE_MIN_OBJ_PX})")
            elif IMPL_MODE:
                _a = _load_gray(os.path.join(_pf_dir, "f%04d.png" % F_PRE))
                _b = _load_gray(os.path.join(_pf_dir, "f%04d.png" % F_POST))
                _d = np.abs(_a - _b).mean(axis=2)
                _ch = float((_d[_on] > 0.05).mean())
                if _ch < GATE_IMPL_CHANGED:
                    _verdict = (f"reveal brings back the SAME arrangement "
                                f"(changed {_ch:.5f} < {GATE_IMPL_CHANGED})")
        shutil.rmtree(_pf_dir, ignore_errors=True)
        shutil.rmtree(_pf_idx, ignore_errors=True)
        if os.path.exists(os.path.join(sd, "_pf_seg.npz")):
            os.remove(os.path.join(sd, "_pf_seg.npz"))
        if _verdict is not None:
            log(f"REJECT seed={a.seed} [preflight] {_verdict} -- skipped the full render")
            shutil.rmtree(sd, ignore_errors=True)
            return 0
        log(f"seed={a.seed} preflight ok, rendering")
    # ---- end preflight ---------------------------------------------------------------
    meta["mask_ids"] = assign_ids(objs, box)

    idx_dir = os.path.join(sd, "_idx")
    node = _setup_index_output(scn, idx_dir)
    if node is None:
        print("  WARN no IndexOB output; per-frame masks skipped")

    frames_dir = os.path.join(sd, "_frames")
    P.render_frames(scn, frames_dir)
    P.encode(frames_dir, os.path.join(sd, "video.mp4"))

    import numpy as np
    from liquid_pairgen import _load_gray

    mi = _collect_index_masks(idx_dir, os.path.join(sd, "segmentation.npz"))
    if mi:
        meta["segmentation"] = mi
        if node is not None:
            node.mute = True
        shutil.rmtree(idx_dir, ignore_errors=True)
    else:
        meta["segmentation"] = None
        meta["mask_ids"] = None

    fpre = os.path.join(frames_dir, f"f{F_PRE:04d}.png")
    fpost = os.path.join(frames_dir, f"f{F_POST:04d}.png")
    if not (os.path.exists(fpre) and os.path.exists(fpost)):
        # Not a pass. Every gate below reads from these two frames, so without them the
        # scene would be written out having been checked for nothing.
        log(f"REJECT seed={a.seed} measurement frames {F_PRE}/{F_POST} were not rendered "
            f"-- the reveal cannot be checked, so this scene is not usable")
        shutil.rmtree(frames_dir, ignore_errors=True)
        return 0
    if True:
        A, B = _load_gray(fpre), _load_gray(fpost)
        d = np.abs(A - B).mean(axis=2)
        seg = np.load(os.path.join(sd, "segmentation.npz"))["seg"] if mi else None
        if seg is not None:
            oid = list(range(2, 2 + len(objs)))
            # union over BOTH measured frames: an order swap moves an object, so a
            # per-position region would miss it while a per-object one would double count
            on = np.isin(seg[F_PRE - 1], oid) | np.isin(seg[F_POST - 1], oid)
            px = int(on.sum())
            meta["object_px"] = px
            if px < GATE_MIN_OBJ_PX:
                log(f"REJECT seed={a.seed} objects barely visible in the measured "
                    f"frames ({px} px < {GATE_MIN_OBJ_PX}) -- nothing to compare")
                shutil.rmtree(frames_dir, ignore_errors=True)
                return 0
            meta["reveal_diff"] = round(float(d[on].mean()), 5)
            meta["reveal_changed_frac"] = round(float((d[on] > 0.05).mean()), 5)
            # was the box genuinely covering everything mid-hold?
            midf = (F_DOWN_B + F_UP_A) // 2
            covered = int(np.isin(seg[midf - 1], oid).sum())
            meta["object_px_while_covered"] = covered
        else:
            meta["reveal_diff"] = round(float(d.mean()), 5)
            meta["reveal_changed_frac"] = None
            meta["object_px_while_covered"] = None
    shutil.rmtree(frames_dir, ignore_errors=True)

    ch = meta.get("reveal_changed_frac")
    cov = meta.get("object_px_while_covered")
    if mi and (ch is None or cov is None):
        log(f"REJECT seed={a.seed} the reveal check did not produce a measurement "
            f"(changed={ch}, covered={cov}) -- unmeasured is not the same as passing")
        return 0
    log(f"seed={a.seed} impl={IMPL_MODE} mode={meta.get('change_mode')} "
        f"changed={ch} diff={meta.get('reveal_diff')} covered_px={cov}")

    if cov is not None and cov > GATE_COVER_MAX_PX:
        log(f"REJECT seed={a.seed} objects still visible under the box "
            f"({cov} px > {GATE_COVER_MAX_PX} at the mid-hold frame) -- the cover leaks")
        return 0
    if ch is not None:
        if IMPL_MODE and ch < GATE_IMPL_CHANGED:
            log(f"REJECT seed={a.seed} the reveal brought back the SAME arrangement "
                f"(changed {ch} < {GATE_IMPL_CHANGED}) -- no violation in this clip")
            return 0
        if not IMPL_MODE and ch > GATE_PLAUS_CHANGED:
            log(f"REJECT seed={a.seed} the reveal does not match what was covered "
                f"(changed {ch} > {GATE_PLAUS_CHANGED})")
            return 0

    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    log(f"OK seed={a.seed} impl={IMPL_MODE} mode={meta.get('change_mode')} changed={ch}")
    return 0


def _setup_index_output(scn, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    bpy.context.view_layer.use_pass_object_index = True
    scn.use_nodes = True
    nt = scn.node_tree
    rl = next((n for n in nt.nodes if n.type == "R_LAYERS"), None) or \
        nt.nodes.new("CompositorNodeRLayers")
    idx = rl.outputs.get("IndexOB")
    if idx is None:
        return None
    div = nt.nodes.new("CompositorNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = 255.0
    out = nt.nodes.new("CompositorNodeOutputFile")
    out.base_path = out_dir
    out.format.file_format = "PNG"
    out.format.color_mode = "BW"
    out.format.color_depth = "8"
    out.file_slots.clear()
    out.file_slots.new("idx_")
    nt.links.new(idx, div.inputs[0])
    nt.links.new(div.outputs[0], out.inputs[0])
    return out


def _collect_index_masks(idx_dir, npz_path):
    import glob as _g
    import numpy as _np
    files = sorted(_g.glob(os.path.join(idx_dir, "idx_*.png")))
    if not files:
        return None
    frames = []
    for f in files:
        img = bpy.data.images.load(f, check_existing=False)
        w, h = img.size
        px = _np.array(img.pixels[:], dtype=_np.float32).reshape(h, w, -1)[:, :, 0]
        px = _np.flipud(px)
        frames.append(_np.rint(px * 255.0).astype(_np.uint8))
        bpy.data.images.remove(img)
    seg = _np.stack(frames, 0)
    _np.savez_compressed(npz_path, seg=seg)
    ids = sorted(int(x) for x in _np.unique(seg))
    return {"path": os.path.basename(npz_path), "shape": list(seg.shape), "ids": ids}


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    sys.exit(main(argv))
