"""Turntables: a full 360 degrees must bring the same face back.

One to three round platforms turn through exactly 360 degrees. Objects ride on them. At
the end of the turn the side facing the camera is the side that faced it at the start --
that is what a rotation IS. The implausible clip brings back a different front: a marker
that was facing you has moved to the far side while it was out of sight.

Why this is a good category and cheap to build. The violation is one comparison, between
frame 1 and the last frame, in the object's own pixels -- no simulation, no solver, no
物 physics to go unstable. Rotation is exact by construction: the platform is keyframed
0 -> 360 and rigid bodies are not involved, so "the same front" is not an approximation.

    plausible    first and last frame agree over the object
    implausible  they do not, and the change happened while the marker was hidden

THE CHANGE MUST HAPPEN OUT OF SIGHT. A marker that visibly jumps is a different and much
easier problem -- the clip would show the moment of the violation rather than requiring
the viewer to remember the opening. So the swap is keyed to the frame where the marker's
own normal points away from the camera, and that is checked rather than assumed.

    blender -b --python turntable_pairgen.py -- --seed 1 --out DIR [--samples 40]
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

N_PLAT_LO = int(os.environ.get("N_PLAT_LO", "1"))
N_PLAT_HI = int(os.environ.get("N_PLAT_HI", "3"))
PLAT_R = float(os.environ.get("PLAT_R", "0.26"))
PLAT_H = float(os.environ.get("PLAT_H", "0.045"))
OBJ_SIZE = float(os.environ.get("TT_OBJ_SIZE", "0.30"))

# The marker: a small disc stuck to one side of the object, which is what makes "the
# same front" a claim a viewer can check. Without it, a symmetric pot returning to a
# different orientation is indistinguishable from one that did not move.
# Half-object colours. Far apart so a swapped half is unmistakable at a glance;
# the violation should not depend on discriminating two similar shades.
TONES = [(0.78, 0.16, 0.14), (0.13, 0.34, 0.72), (0.93, 0.72, 0.12),
         (0.16, 0.55, 0.28), (0.55, 0.20, 0.62), (0.90, 0.45, 0.10)]

# How the front half differs after the turn. Four routes to the same claim, so the
# category cannot be answered by watching hue alone.
# pattern_scale removed: measured changed_frac 0.0/0.112/0.0/0.0003 over four
# seeds (job 780468) against a 0.30 gate. Rescaling bands does not move enough
# pixels to count as a visible change. Override with TT_MODES to bring it back.
MODES = tuple(os.environ.get(
    "TT_MODES", "colour,pattern_colour,pattern_type").split(","))
# stretch is implemented and reachable via TT_MODE=stretch or TT_MODES, but held
# out of the DEFAULT until job 785051 shows it clears the 0.30 gate -- production
# tasks read this file as they start, so a default change is a live change.
# Modes that key the OBJECT rather than its material. The attach-guard has to look
# at the right datablock, and these also move geometry rather than pixels.
GEOM_MODES = {"stretch"}
# How far a proportion may shift. Big enough to see against a rotating object,
# small enough that it still reads as the same object rather than a swap.
STRETCH_UP_LO = float(os.environ.get("STRETCH_UP_LO", "1.28"))
STRETCH_UP_HI = float(os.environ.get("STRETCH_UP_HI", "1.50"))
STRETCH_DN_LO = float(os.environ.get("STRETCH_DN_LO", "0.60"))
STRETCH_DN_HI = float(os.environ.get("STRETCH_DN_HI", "0.76"))
PAT_SCALE_LO = float(os.environ.get("PAT_SCALE_LO", "4.0"))
PAT_SCALE_HI = float(os.environ.get("PAT_SCALE_HI", "9.0"))   # of the object's radius

# The FRACTION of an object's pixels that differ between the first and last frame.
# Measured, not guessed: plausible 0.0000, implausible 0.0505 on the first pair tested.
# The mean difference separates too (0.00098 vs 0.00690) but sits far below the 0.07 I
# had assumed, because a marker is a few percent of an object and averaging buries it.
GATE_PLAUS_CHANGED = float(os.environ.get("GATE_PLAUS_CHANGED", "0.010"))
# 0.30. Repainting half the object gives 0.78 against 0.00 for the plausible clip,
# so this sits well clear of both. The old 0.025 was set for the marker version,
# where the violation was a disc covering 5% -- it would now pass clips whose
# repaint largely failed.
GATE_IMPL_CHANGED = float(os.environ.get("GATE_IMPL_CHANGED", "0.30"))
# Kept as a loose sanity bound only.
GATE_PLAUS_DIFF = float(os.environ.get("GATE_PLAUS_DIFF", "0.030"))
# And the marker must genuinely be hidden when it moves.
GATE_HIDDEN_DOT = float(os.environ.get("GATE_HIDDEN_DOT", "-0.25"))

MASK_PLAT, MASK_OBJ, MASK_MARK = 1, 2, 3


def log(m):
    print(f"[turntable] {m}", flush=True)


def build_platform(scn, rng, xy, idx):
    bpy.ops.mesh.primitive_cylinder_add(radius=PLAT_R, depth=PLAT_H,
                                        location=(xy[0], xy[1], PLAT_H * 0.5),
                                        vertices=64)
    plat = bpy.context.object
    plat.name = f"PLATFORM_{idx}"
    shade = rng.choice([(0.20, 0.20, 0.22), (0.28, 0.24, 0.20), (0.18, 0.22, 0.24)])
    P.assign(plat, P.simple_material(f"PlatMat{idx}", shade, roughness=0.5))
    plat["turntable"] = 1
    return plat


def patterned_material(name, col_a, col_b, pat_col, pattern, scale):
    """Two halves split on the object's own Y; the front half carries a pattern.

    Object texture coordinates throughout, so the paint turns WITH the object -- a
    world-space split would leave the pattern standing still while the pot rotates
    through it.

    Returns the handles the violation can key:
        base   the front half's base colour
        patc   the pattern's colour
        sel    which pattern (0 = stripes, 1 = checks)
        waves  the two texture nodes, for their Scale inputs
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.45
    tex = nt.nodes.new("ShaderNodeTexCoord")

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.inputs["Scale"].default_value = scale
    check = nt.nodes.new("ShaderNodeTexChecker")
    check.inputs["Scale"].default_value = scale
    nt.links.new(tex.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(tex.outputs["Object"], check.inputs["Vector"])

    # Which pattern. 0 keeps the stripes, 1 the checks.
    sel = nt.nodes.new("ShaderNodeMixRGB")
    sel.inputs[0].default_value = pattern
    nt.links.new(wave.outputs["Fac"], sel.inputs[1])
    nt.links.new(check.outputs["Fac"], sel.inputs[2])

    # Pattern over the front half's base colour.
    front = nt.nodes.new("ShaderNodeMixRGB")
    front.inputs[1].default_value = (*col_a, 1.0)
    front.inputs[2].default_value = (*pat_col, 1.0)
    nt.links.new(sel.outputs[0], front.inputs[0])

    # Split into halves on the object's own Y.
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.0
    nt.links.new(tex.outputs["Object"], sep.inputs[0])
    nt.links.new(sep.outputs["Y"], gt.inputs[0])

    half = nt.nodes.new("ShaderNodeMixRGB")
    half.inputs[2].default_value = (*col_b, 1.0)
    nt.links.new(gt.outputs[0], half.inputs[0])
    nt.links.new(front.outputs[0], half.inputs[1])
    nt.links.new(half.outputs[0], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return mat, {"base": front.inputs[1], "patc": front.inputs[2],
                 "sel": sel.inputs[0], "waves": (wave, check), "tree": nt}


def front_half_facing(scn, cam, obj, frame):
    """Dot of the object's local -Y axis with the direction to the camera.

    -Y is the half that faces the camera at frame 1, which is the half the implausible
    branch repaints. Clearly negative means it is turned away and can be changed unseen.
    """
    scn.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    mw = obj.evaluated_get(dg).matrix_world
    n = (mw.to_3x3() @ Vector((0.0, -1.0, 0.0))).normalized()
    to_cam = (cam.matrix_world.translation - mw.translation).normalized()
    return float(n.dot(to_cam))


def build(seed, impl):
    import random
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_indoor(rng, lib)
    # A wider pool than `interactable` alone. 60 assets across 300 scenes means the same
    # objects recur about five times each, which invites recognising the object instead
    # of reasoning about the turn.
    _pool = []
    for _cls in ("interactable", "dressing", "outdoor"):
        _pool += lib.by_cls.get(_cls, [])
    try:
        _ins = P.AssetLib(P.ASSET_INDEX_INSERTERS)
        _pool += _ins.by_cls.get("inserter", [])
    except Exception as _e:
        print(f"  WARN inserter index unavailable ({_e})")
    _asset_pool = _pool
    cam, cam_info = P.build_camera(rng, scn, env)

    n_plat = rng.randint(N_PLAT_LO, N_PLAT_HI)
    span = 0.75
    xs = [0.0] if n_plat == 1 else [(-span / 2 + span * i / (n_plat - 1))
                                    for i in range(n_plat)]

    # Camera looks at the row of platforms, level enough to see their fronts.
    for c in list(cam.constraints):
        cam.constraints.remove(c)
    cam.animation_data_clear()
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, OBJ_SIZE * 0.55))
    tgt = bpy.context.object
    tgt.name = "TT_TARGET"
    tgt.hide_render = True
    con = cam.constraints.new("TRACK_TO")
    con.target = tgt
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    cam.data.lens = float(os.environ.get("TT_LENS", "40.0"))
    cam.location = (rng.uniform(-0.08, 0.08),
                    -(1.15 + 0.42 * n_plat),
                    OBJ_SIZE * rng.uniform(0.75, 1.15))
    bpy.context.view_layer.update()

    plats, objs, mixes, tones, info_objs = [], [], [], [], []
    if len(_asset_pool) < n_plat:
        return None, f"asset pool holds only {len(_asset_pool)}"
    # A stretch run rejects most candidates on depth, so it needs a deeper bench of
    # assets to search before declaring failure.
    _per = 24 if os.environ.get("TT_MODE") == "stretch" else 6
    recs = rng.sample(_asset_pool, min(len(_asset_pool), n_plat * _per))

    _next_rec = 0
    for i in range(n_plat):
        plat = build_platform(scn, rng, (xs[i], 0.0), i)
        # Take the next asset that is not too flat. The violation is one half of the
        # object changing, split down its own Y, so a plate or a book lying flat shows
        # almost none of it to a camera looking across the turntable.
        ob = None
        while _next_rec < len(recs):
            _cand = P.instance_asset(recs[_next_rec], OBJ_SIZE * rng.uniform(0.8, 1.0),
                                     f"tt_obj_{i}")
            _next_rec += 1
            if _cand is None:
                continue
            _d = sorted(float(v) for v in _cand.dimensions)
            _ok = _d[2] > 1e-6 and (_d[0] / _d[2]) >= float(
                os.environ.get("TT_MIN_ASPECT", "0.25"))
            if _ok and os.environ.get("TT_MODE") == "stretch":
                # Stretch scales local Y. An object whose Y is its thin axis barely changes
                # its front-facing silhouette when Y is scaled, which is why the unfiltered
                # pool yielded 5%: the render happens, the gate rejects, the work is lost.
                _dims = [float(v) for v in _cand.dimensions]
                _ymax = max(_dims) or 1e-6
                _depth_ratio = _dims[1] / _ymax
                _min_ratio = float(os.environ.get("TT_STRETCH_MIN_DEPTH", "0.55"))
                _min_size = float(os.environ.get("TT_STRETCH_MIN_SIZE", "0.16"))
                if _depth_ratio < _min_ratio or max(_dims) < _min_size:
                    _ok = False
            if _ok:
                ob = _cand
                break
            bpy.data.objects.remove(_cand, do_unlink=True)
        if ob is None:
            return None, f"no asset with enough depth for platform {i}"
        _oh = ob.dimensions[2]
        ob.parent = plat
        ob.matrix_parent_inverse.identity()
        ob.location = (0.0, 0.0, PLAT_H * 0.5 + _oh * 0.5)
        # Two halves, split on the object's own Y so the paint turns with it. The -Y
        # half faces the camera at frame 1 and is the one the violation repaints.
        _ca, _cb, _cp = rng.sample(TONES, 3)
        _pat = float(rng.random() < 0.5)
        _scale = rng.uniform(PAT_SCALE_LO, PAT_SCALE_HI)
        _mat, _h = patterned_material(f"Patt{i}", _ca, _cb, _cp, _pat, _scale)
        P.assign(ob, _mat)
        mixes.append(_h)
        tones.append((_ca, _cb, _cp, _pat, _scale))
        bpy.context.view_layer.update()
        plats.append(plat)
        objs.append(ob)
        info_objs.append({"asset": os.path.basename(recs[_next_rec - 1]["path"]),
                          "x": round(xs[i], 3),
                          "front_rgb": [round(v, 3) for v in _ca],
                          "back_rgb": [round(v, 3) for v in _cb],
                          "pattern_rgb": [round(v, 3) for v in _cp],
                          "pattern": "checks" if _pat > 0.5 else "stripes",
                          "pattern_scale": round(_scale, 2)})

    # One full turn, linear, so the front returns exactly.
    for i, plat in enumerate(plats):
        d = 1.0 if rng.random() < 0.5 else -1.0
        for f, a in ((1, 0.0), (NFRAMES, d * 2.0 * math.pi)):
            plat.rotation_euler = (0.0, 0.0, a)
            plat.keyframe_insert("rotation_euler", frame=f)
        if plat.animation_data and plat.animation_data.action:
            for fc in plat.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
        info_objs[i]["direction"] = d

    info = {"seed": seed, "impl": impl, "n_platforms": n_plat,
            "objects": info_objs, "cam": cam_info, "env": env.get("kind")}
    return {"scn": scn, "cam": cam, "plats": plats, "objs": objs,
            "mixes": mixes, "tones": tones, "info": info, "rng": rng}, None


def assign_ids(scn, plats, objs):
    """One id per platform, one per object. Nothing else.

    The marker used to carry its own id, which meant the segmentation pointed straight
    at the evidence -- a model given the masks would know where to look without having
    to find it. The object's colour changes; its id does not.
    """
    for ob in bpy.data.objects:
        ob.pass_index = 0
    ids, n = {}, 1
    for i, (p_, o_) in enumerate(zip(plats, objs)):
        for role, ob in (("platform", p_), ("object", o_)):
            ob.pass_index = n
            ids[str(n)] = {"obj_name": ob.name, "role": f"{role}_{i}"}
            n += 1
    return ids


def setup_index_output(scn, out_dir):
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
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = out_dir
    fo.format.file_format = "PNG"
    fo.format.color_mode = "BW"
    fo.format.color_depth = "8"
    fo.format.compression = 0
    try:
        fo.format.color_management = "OVERRIDE"
        fo.format.view_settings.view_transform = "Standard"
    except Exception as e:
        print(f"  WARN mask colour management not overridden ({e})")
    fo.file_slots[0].path = "idx_"
    nt.links.new(idx, div.inputs[0])
    nt.links.new(div.outputs[0], fo.inputs[0])
    return fo


def collect_index_masks(idx_dir, npz_path):
    import glob as _g
    import numpy as _np
    files = sorted(_g.glob(os.path.join(idx_dir, "idx_*.png")))
    if not files:
        return None
    frames = []
    for f in files:
        img = bpy.data.images.load(f)
        try:
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        w, h = img.size
        buf = _np.empty(w * h * 4, dtype=_np.float32)
        img.pixels.foreach_get(buf)
        frames.append(_np.rint(_np.flipud(buf.reshape(h, w, 4)[:, :, 0]) * 255.0
                               ).astype(_np.uint8))
        bpy.data.images.remove(img)
    seg = _np.stack(frames, 0)
    _np.savez_compressed(npz_path, seg=seg)
    ids, c = _np.unique(seg, return_counts=True)
    return {"frames": int(seg.shape[0]), "shape": [int(x) for x in seg.shape],
            "ids": {int(i): int(c_) for i, c_ in zip(ids, c)}}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=P.CYCLES_SAMPLES)
    ap.add_argument("--sim-only", action="store_true")
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"turntable_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)
    built, err = build(a.seed, IMPL_MODE)
    if built is None:
        log(f"BUILD FAIL seed={a.seed}: {err}")
        return 2
    scn, cam = built["scn"], built["cam"]
    objs, rng = built["objs"], built["rng"]
    meta = dict(built["info"])
    meta.update({"frames": NFRAMES, "fps": FPS,
                 "video_resolution": [P.RES_X, P.RES_Y], "scenario": "turntable_360"})

    # Which object is modified, and when. The swap frame is chosen by MEASURING where
    # the marker faces away from the camera, not by assuming half-way round -- the
    # platforms turn in different directions and the camera is not exactly on axis.
    if IMPL_MODE:
        tgt_i = rng.randrange(len(objs))
        ob = objs[tgt_i]
        facing = [(f, front_half_facing(scn, cam, ob, f))
                  for f in range(6, NFRAMES - 5, 2)]
        hidden = [f for f, d in facing if d < GATE_HIDDEN_DOT]
        if not hidden:
            log(f"REJECT seed={a.seed} the front half never turns away "
                f"(min dot {min(d for _, d in facing):.3f}) -- nowhere to change it unseen")
            return 0
        swap_f = hidden[len(hidden) // 2]
        # Change the half that faces the camera at frame 1, while it is at the back.
        # A full turn brings it forward again, different.
        h = built["mixes"][tgt_i]
        ca, cb, cp, pat, scale = built["tones"][tgt_i]
        mode = os.environ.get("TT_MODE") or rng.choice(MODES)

        def key(sock, before, after, is_colour=True):
            for f, v in ((1, before), (swap_f - 1, before),
                         (swap_f, after), (NFRAMES, after)):
                sock.default_value = (*v, 1.0) if is_colour else v
                sock.keyframe_insert("default_value", frame=f)

        if mode == "colour":
            new_v = next(c for c in TONES if c not in (ca, cb, cp))
            key(h["base"], ca, new_v)
            detail = {"from": [round(x, 3) for x in ca], "to": [round(x, 3) for x in new_v]}
        elif mode == "pattern_colour":
            new_v = next(c for c in TONES if c not in (ca, cb, cp))
            key(h["patc"], cp, new_v)
            detail = {"from": [round(x, 3) for x in cp], "to": [round(x, 3) for x in new_v]}
        elif mode == "pattern_type":
            key(h["sel"], pat, 1.0 - pat, is_colour=False)
            detail = {"from": "checks" if pat > 0.5 else "stripes",
                      "to": "stripes" if pat > 0.5 else "checks"}
        elif mode == "stretch":
            # Local Y only -- the depth axis. front_half_facing() defines local -Y as
            # the camera-facing half, so this scales the front face toward or away from
            # the viewer. x would read as a width change and z as a height change, both
            # of which are visible from any angle: the clip would then be solvable
            # before the turn completes, without comparing the front to what it was.
            # 0=x width, 1=y depth (default), 2=z height. Depth is nearly invisible
            # head-on -- see the module notes -- so this exists to test a visible axis.
            _ax = int(os.environ.get("TT_STRETCH_AXIS", "1"))
            _f = (rng.uniform(STRETCH_UP_LO, STRETCH_UP_HI) if rng.random() < 0.5
                  else rng.uniform(STRETCH_DN_LO, STRETCH_DN_HI))
            _s0 = tuple(ob.scale)
            _s1 = list(_s0)
            _s1[_ax] *= _f
            _s1 = tuple(_s1)
            # Keep the base planted when stretching vertically: the origin is centred,
            # so half the growth would otherwise go down through the platform.
            _z0 = float(ob.location.z)
            _half = _z0 - PLAT_H * 0.5
            _z1 = PLAT_H * 0.5 + _half * _f if _ax == 2 else _z0
            for _f_i, _sv, _zv in ((1, _s0, _z0), (swap_f - 1, _s0, _z0),
                                   (swap_f, _s1, _z1), (NFRAMES, _s1, _z1)):
                ob.scale = _sv
                ob.location.z = _zv
                ob.keyframe_insert("scale", frame=_f_i)
                ob.keyframe_insert("location", index=2, frame=_f_i)
            detail = {"axis": "xyz"[_ax], "factor": round(_f, 3)}
        else:  # pattern_scale
            new_s = scale * (rng.uniform(2.0, 3.0) if rng.random() < 0.5
                             else rng.uniform(0.33, 0.5))
            for node in h["waves"]:
                key(node.inputs["Scale"], scale, new_s, is_colour=False)
            detail = {"from": round(scale, 2), "to": round(new_s, 2)}

        # A missing action means the change silently did not happen -- which is exactly
        # how the marker version shipped an implausible clip identical to its twin.
        # Material modes key the node TREE; geometry modes key the OBJECT. Checking the
        # wrong one would pass while the real keys were absent.
        _holder = ob if mode in GEOM_MODES else h["tree"]
        _ad = getattr(_holder, "animation_data", None)
        _act = getattr(_ad, "action", None) if _ad else None
        if _act is None:
            log(f"REJECT seed={a.seed} keyframes did not attach for mode {mode} -- "
                f"the change would not have happened")
            return 0
        for fc in _act.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"
        meta["change_mode"] = mode
        meta["change_detail"] = detail
        meta["modified_object"] = tgt_i
        meta["swap_frame"] = swap_f
        meta["swap_facing_dot"] = round(next(d for f, d in facing if f == swap_f), 4)
        log(f"object {tgt_i} changed [{mode}] at frame {swap_f} "
            f"{detail} (facing dot {meta['swap_facing_dot']}, hidden)")
    else:
        meta["modified_object"] = None

    if a.sim_only:
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        return 0

    meta["gpu_devices"] = P.configure_render(scn, a.samples)
    meta["mask_ids"] = assign_ids(scn, built["plats"], objs)
    idx_dir = os.path.join(sd, "_idx")
    node = setup_index_output(scn, idx_dir)
    if node is None:
        print("  WARN no IndexOB output; per-frame masks skipped")
    frames_dir = os.path.join(sd, "_frames")
    P.render_frames(scn, frames_dir)
    P.encode(frames_dir, os.path.join(sd, "video.mp4"))

    # The measurement: does the last frame match the first, over the objects?
    import numpy as np
    from liquid_pairgen import _load_gray
    f1 = os.path.join(frames_dir, "f0001.png")
    fN = os.path.join(frames_dir, f"f{NFRAMES:04d}.png")
    mi = collect_index_masks(idx_dir, os.path.join(sd, "segmentation.npz"))
    if mi:
        meta["segmentation"] = mi
        if node is not None:
            node.mute = True
        shutil.rmtree(idx_dir, ignore_errors=True)
    else:
        meta["segmentation"] = None
        meta["mask_ids"] = None

    # stretch is measured side-on. See the module notes: a depth change does not alter the
    # front-on silhouette, so the usual first-vs-last comparison reads ~0 for it however
    # large the change. A quarter and three quarters through the turn the object is side-on
    # and its depth projects as width, and the violation lands between those two frames.
    _fa, _fb = f1, fN
    if meta.get("change_mode") == "stretch":
        _q = max(1, int(round(NFRAMES * 0.25)))
        _tq = max(_q + 1, int(round(NFRAMES * 0.75)))
        _ca = os.path.join(frames_dir, "f%04d.png" % _q)
        _cb = os.path.join(frames_dir, "f%04d.png" % _tq)
        if os.path.exists(_ca) and os.path.exists(_cb):
            _fa, _fb = _ca, _cb
            meta["stretch_measured_frames"] = [_q, _tq]
        else:
            meta["stretch_measured_frames"] = None

    if os.path.exists(_fa) and os.path.exists(_fb):
        A, B = _load_gray(_fa), _load_gray(_fb)
        d = np.abs(A - B).mean(axis=2)
        seg = np.load(os.path.join(sd, "segmentation.npz"))["seg"] if mi else None
        if seg is not None:
            # Per object, then the worst. Ids run platform, object, marker per
            # turntable, so object i owns 3i+2 and 3i+3. Averaging over every labelled
            # pixel let one changed marker among three platforms read as 0.0006.
            per = []
            for i in range(meta.get("n_platforms", 1)):
                ids = (2 * i + 2,)
                _ia, _ib = 0, -1
                if meta.get("change_mode") == "stretch" and meta.get("stretch_measured_frames"):
                    _ia = meta["stretch_measured_frames"][0] - 1
                    _ib = meta["stretch_measured_frames"][1] - 1
                    if not (0 <= _ia < seg.shape[0] and 0 <= _ib < seg.shape[0]):
                        _ia, _ib = 0, -1
                on = np.isin(seg[_ia], ids) | np.isin(seg[_ib], ids)
                if not on.any():
                    continue
                per.append({"object": i,
                            "diff": round(float(d[on].mean()), 5),
                            "changed": round(float((d[on] > 0.05).mean()), 5),
                            "pixels": int(on.sum())})
            meta["per_object_diff"] = per
            if per:
                worst = max(per, key=lambda x: x["diff"])
                meta["front_diff"] = worst["diff"]
                meta["front_changed_frac"] = worst["changed"]
                meta["front_worst_object"] = worst["object"]
            else:
                meta["front_diff"] = None
                meta["front_changed_frac"] = None
        else:
            meta["front_diff"] = round(float(d.mean()), 5)
            meta["front_changed_frac"] = None
    shutil.rmtree(frames_dir, ignore_errors=True)

    fd = meta.get("front_diff")
    log(f"seed={a.seed} impl={IMPL_MODE} mode={meta.get('change_mode')} "
        f"front_diff={fd} "
        f"changed={meta.get('front_changed_frac')} "
        f"worst_obj={meta.get('front_worst_object')} "
        f"per_object={meta.get('per_object_diff')}")

    ch = meta.get("front_changed_frac")
    if ch is not None:
        if IMPL_MODE and ch < GATE_IMPL_CHANGED:
            log(f"REJECT seed={a.seed} the turn brought back the SAME front "
                f"(changed {ch} < {GATE_IMPL_CHANGED}) -- no violation in this clip")
            return 0
        if not IMPL_MODE and ch > GATE_PLAUS_CHANGED:
            log(f"REJECT seed={a.seed} a full turn did not restore the front "
                f"(changed {ch} > {GATE_PLAUS_CHANGED})")
            return 0
    if (not IMPL_MODE) and fd is not None and fd > GATE_PLAUS_DIFF:
        log(f"REJECT seed={a.seed} front drifted ({fd} > {GATE_PLAUS_DIFF})")
        return 0

    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    log(f"OK seed={a.seed} impl={IMPL_MODE} front_diff={fd}")
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    sys.exit(main(argv))
