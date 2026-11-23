"""Insertion pairs in a room that ALREADY HAS a mirror.

The mirror is scene furniture, not the insertion. It is built before the `with_object`
branch, so branch A contains it too and the only thing that differs between branches is the
inserted object and the reflection it casts. Inserting the mirror itself would make the
whole frame change and the pair would be meaningless.

Two insertion styles, because a reflection reads differently for each:
  shatter -- a ceramic drops in front of the glass and breaks; the shards appear twice
  roll    -- a ball rolls across in front of the glass, its reflection tracking it

Cycles path-traces reflections, so a mirror needs no probes or screen-space tricks -- it is
just metallic=1, roughness=0, and anything inserted shows up in it automatically, including
things that are off-camera.

The point of this probe is not the mirror, which is easy. It is to measure the two things
that decide whether the scenario can join the dataset:

  1. Does the reflection actually appear, strongly enough to matter? Measured as the A/B
     pixel difference INSIDE the mirror's screen region.
  2. Does the rest of the frame stay identical between branches? Measured as the A/B
     difference outside both the object mask and the mirror. This is the existing
     integrity check, and it is the one a reflection would otherwise break -- a reflection
     is a large legitimate difference sitting in what that check treats as forbidden
     territory.

The insertion mask stays what it has always been: the inserted object only. The reflection
is deliberately NOT in it -- a model should have to learn that adding an object adds its
reflection, not be told where to paint one.

    blender -b --python mirror_probe.py -- --seed 1 --out DIR [--samples 64]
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
import fracture as FR                                   # noqa: E402
import pairgen as P                                     # noqa: E402
import shatter_pairgen as S                             # noqa: E402

NFRAMES, FPS = P.NFRAMES, P.FPS
MIRROR_PASS_INDEX = 199

# ── reflection-absence violation ──────────────────────────────────────────
# IMPL_NO_REFLECT=1 strips the inserted object from GLOSSY rays, so it casts no mirror
# image while remaining fully visible to the camera. Cycles does the rest: no compositing,
# no masking, no second render layer.
IMPL_NO_REFLECT = os.environ.get("IMPL_MODE", "0") == "1"
# Shadows stay ON. Losing the reflection AND the shadow reads as a ghost or a broken
# render; keeping the shadow leaves the missing reflection as the single impossible thing.
IMPL_KEEP_SHADOW = os.environ.get("IMPL_KEEP_SHADOW", "1") == "1"

# The glass must be seen at a workable angle for the WHOLE camera move. Near edge-on, a thin
# frame filled with floor-coloured reflection stops reading as a mirror and looks like a hole
# in the floor -- visible in the last frames of prototype seed 81000.
GATE_MIN_VIEW_ANGLE_DEG = 22.0
# The reflection has to actually carry the insertion, or the pair teaches nothing about
# mirrors. Measured as the A/B difference inside the glass.
GATE_MIN_REFLECTION_DIFF = float(os.environ.get("MIRROR_GATE_REFL", "0.004"))
# Outside the object and the mirror, the two branches must still be near-identical -- the
# same integrity check every other scenario uses.
GATE_MAX_OUTSIDE_DIFF = 0.02
GATE_MAX_OUTSIDE_FRAC = 0.10
GATE_MIN_MASK_FRAC = 0.004
GATE_MAX_MASK_FRAC = 0.30


def log(m):
    print(f"[mirror] {m}", flush=True)


def stand_mirror(scn, cam, env, rng, width, height, tilt_deg):
    """A freestanding mirror on the floor, near where the camera is already looking.

    A wall was the obvious place and the wrong one. These cameras pitch 19-35 degrees down
    at props on the floor, so the highest point still inside the frame is about 1.0 m -- a
    mirror hung at 0.95-1.25 m is at or above that line. And the rooms are 12-13 m across,
    so a wall is ~6 m away and the mirror is tiny even when it does land in shot. Both
    prototype renders came back with no mirror visible at all.

    Standing it on the floor at the camera's target solves both: it is where the lens is
    already pointed, and it is close enough to fill a useful part of the frame. Angling it
    off the camera axis means the reflection shows the room and the falling object from a
    second viewpoint, rather than reflecting the empty space where the camera is.
    """
    scn.frame_set(1)
    cam_pos = cam.matrix_world.translation.copy()
    target = Vector((0.0, 0.0, 0.0))
    to_cam = (Vector((cam_pos.x, cam_pos.y, 0.0)) - target)
    if to_cam.length < 1e-6:
        to_cam = Vector((1.0, 0.0, 0.0))
    to_cam.normalize()
    yaw = math.atan2(to_cam.y, to_cam.x) + math.radians(tilt_deg)
    normal = Vector((math.cos(yaw), math.sin(yaw), 0.0))
    return normal, yaw


def facing_wall(scn, cam, env):
    """Which wall is the camera looking at, and where does its gaze land on it?

    Intersect the camera's forward ray at frame 1 with the four wall planes and keep the
    nearest hit in front of the lens. Hanging the mirror anywhere else would put it out of
    shot, and hanging it behind the camera would reflect nothing worth seeing.
    """
    scn.frame_set(1)
    origin = cam.matrix_world.translation.copy()
    fwd = (cam.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    rx, ry = env["rx"], env["ry"]
    planes = [(Vector((0.0, ry / 2, 0.0)), Vector((0.0, -1.0, 0.0))),
              (Vector((0.0, -ry / 2, 0.0)), Vector((0.0, 1.0, 0.0))),
              (Vector((rx / 2, 0.0, 0.0)), Vector((-1.0, 0.0, 0.0))),
              (Vector((-rx / 2, 0.0, 0.0)), Vector((1.0, 0.0, 0.0)))]
    best = None
    for point, inward in planes:
        denom = fwd.dot(-inward)
        if denom <= 1e-6:                  # ray parallel to, or leaving, this wall
            continue
        t = (point - origin).dot(-inward) / denom
        if t <= 0.05:
            continue
        hit = origin + fwd * t
        if best is None or t < best[0]:
            best = (t, hit, point, inward)
    return best



def assign_mirror_ids(scn):
    """One id per object: insertion, glass, frame, then each prop separately."""
    ids = {}
    for ob in bpy.data.objects:
        ob.pass_index = 0
    n = 4
    for ob in bpy.data.objects:
        if ob.get("shatter_part"):
            ob.pass_index = 1
            ids["object"] = 1
        elif ob.get("mirror_surface"):
            ob.pass_index = 2
            ids["mirror_glass"] = 2
        elif ob.name.startswith("MIRROR_FRAME") or ob.name.startswith("MIRROR_FOOT"):
            ob.pass_index = 3
            ids["mirror_frame"] = 3
        elif ob.type == "MESH" and ob.name.lower().startswith("dress"):
            ob.pass_index = n
            ids[f"prop_{n}"] = n
            n += 1
    return ids


def setup_index_output(scn, out_dir):
    """IndexOB alongside the RGB, from the same render."""
    os.makedirs(out_dir, exist_ok=True)
    vl = bpy.context.view_layer
    vl.use_pass_object_index = True
    scn.use_nodes = True
    nt = scn.node_tree
    rl = next((n for n in nt.nodes if n.type == "R_LAYERS"), None)
    if rl is None:
        rl = nt.nodes.new("CompositorNodeRLayers")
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
    """Fold idx_#### into (T,H,W) uint8 under "seg". No PIL in Blender's Python."""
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
        a = _np.flipud(buf.reshape(h, w, 4)[:, :, 0])
        frames.append(_np.rint(a * 255.0).astype(_np.uint8))
        bpy.data.images.remove(img)
    seg = _np.stack(frames, 0)
    _np.savez_compressed(npz_path, seg=seg)
    ids, counts = _np.unique(seg, return_counts=True)
    return {"frames": int(seg.shape[0]), "shape": [int(x) for x in seg.shape],
            "ids": {int(i): int(c) for i, c in zip(ids, counts)}}


def add_mirror(scn, base_xy, yaw, width, height, pitch_deg=12.0, gap=0.0):
    """A mirror standing on the floor, its glass facing along `yaw`.

    In a path tracer this is the entire implementation: a plane with a perfectly smooth
    metallic surface. No reflection probe, no second camera, no render layer.
    """
    # Pitched BACK a few degrees. Stood perfectly upright under a high camera, a mirror
    # reflects mostly the floor in front of it, and a reflection full of floor tiles reads as
    # a hole rather than as glass. Leaning it back aims it at the room and the props.
    centre = Vector((base_xy.x, base_xy.y, height / 2.0))
    rot = (math.pi / 2 - math.radians(pitch_deg), 0.0, yaw + math.pi / 2)
    span = (width, height)
    inward = Vector((math.cos(yaw), math.sin(yaw), 0.0))

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=centre, rotation=rot)
    mir = bpy.context.object
    mir.name = "MIRROR"
    mir.scale = (span[0], span[1], 1.0)
    bpy.ops.object.transform_apply(scale=True)
    mat = P.simple_material("MirrorGlass", (0.92, 0.93, 0.94), roughness=0.0, metallic=1.0)
    P.assign(mir, mat)
    mir["mirror_surface"] = 1

    # A frame, so it reads as a mirror rather than as a hole in the wall.
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=centre - inward * 0.008, rotation=rot)
    frm = bpy.context.object
    frm.name = "MIRROR_FRAME"
    frm.scale = (span[0] * 1.06, span[1] * 1.07, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    P.assign(frm, P.simple_material("MirrorFrame", (0.10, 0.08, 0.06), roughness=0.45))
    # A foot, so it reads as a standing mirror rather than a floating pane.
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(centre.x, centre.y, 0.02))
    foot = bpy.context.object
    foot.name = "MIRROR_FOOT"
    foot.scale = (max(width * 0.5, 0.10), 0.06, 0.02)
    bpy.ops.object.transform_apply(scale=True)
    foot.rotation_euler = (0.0, 0.0, yaw + math.pi / 2)
    P.assign(foot, P.simple_material("MirrorFrame2", (0.10, 0.08, 0.06), roughness=0.45))
    P.add_rb(foot, "PASSIVE", "BOX", friction=0.8)
    P.add_rb(mir, "PASSIVE", "MESH", friction=0.4)
    return mir, centre, inward


def render_region_mask(scn, path, predicate, index):
    """Frame-1 binary mask of whatever `predicate(ob)` selects. BLACK where selected."""
    vl = bpy.context.view_layer
    vl.use_pass_object_index = True
    members = []
    for ob in bpy.data.objects:
        if predicate(ob):
            members.append(ob)
        else:
            ob.pass_index = 0
    if not members:
        return None
    for ob in members:
        ob.pass_index = index

    scn.use_nodes = True
    nt = scn.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    thr = nt.nodes.new("CompositorNodeMath")
    thr.operation = "LESS_THAN"
    thr.inputs[1].default_value = index * 0.5
    comp = nt.nodes.new("CompositorNodeComposite")
    idx = rl.outputs.get("IndexOB")
    if idx is None:
        return None
    nt.links.new(idx, thr.inputs[0])
    nt.links.new(thr.outputs[0], comp.inputs["Image"])

    old = (scn.cycles.samples, scn.cycles.use_denoising,
           scn.render.image_settings.color_mode, scn.view_settings.view_transform,
           scn.render.filepath)
    scn.cycles.samples = 8
    scn.cycles.use_denoising = False
    scn.render.image_settings.color_mode = "BW"
    scn.view_settings.view_transform = "Standard"
    scn.frame_set(1)
    scn.render.filepath = path
    bpy.ops.render.render(write_still=True)
    (scn.cycles.samples, scn.cycles.use_denoising,
     scn.render.image_settings.color_mode, scn.view_settings.view_transform,
     scn.render.filepath) = old
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    scn.use_nodes = False
    vl.use_pass_object_index = False
    return path



def strip_reflection(objs_or_none=None):
    """Remove every insertion part from glossy rays -- the mirror stops seeing them.

    Applied to anything tagged `shatter_part`, which is the tag both insertion styles
    already use, so it covers the rolling ball and every shard of a broken ceramic
    without needing to know which style ran.

    visible_camera stays True (the object is still there) and visible_shadow stays True
    unless explicitly disabled: an object with no reflection AND no shadow looks like a
    render fault rather than a physical impossibility.
    """
    n = 0
    for ob in bpy.data.objects:
        if not ob.get("shatter_part"):
            continue
        for attr, val in (("visible_glossy", False),
                          ("visible_transmission", False)):
            if hasattr(ob, attr):
                setattr(ob, attr, val)
        if not IMPL_KEEP_SHADOW and hasattr(ob, "visible_shadow"):
            ob.visible_shadow = False
        n += 1
    return n


def build(seed, with_object):
    """Room, camera, props, mirror, and optionally the ceramic that falls and breaks.

    Same A/B discipline as every other scenario: all randomness is drawn before the
    `with_object` branch, so branch A walks an identical stream.
    """
    import random
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_indoor(rng, lib)
    cam, cam_info = P.build_camera(rng, scn, env)
    dressing = P.place_dressing(rng, lib, env, rng.randint(3, 5), cam_info)
    dyn = P.place_interactables(rng, lib, env, rng.choice(["cluster", "scatter"]))
    if not dyn:
        return None, "no props could be placed"
    for ob in dyn:
        if ob.rigid_body and ob.rigid_body.collision_shape == "SPHERE":
            ob.rigid_body.collision_shape = "CONVEX_HULL"
    dyn = P.presettle(scn, dyn)
    if not dyn:
        return None, "no props survived the settle pre-roll"
    settled = P.snapshot_state(dyn)

    # ---- mirror + insertion draws (all before the branch) -------------------------
    focus = Vector(cam_info.get("target", (0.0, 0.0, 0.3)))
    # Mode first, because the mirror's size depends on it.
    #
    # Weighted toward rolling. The first cut was 55% shatter purely because the shatter code
    # was to hand -- not a design decision, and the wrong one: this scenario exists to teach
    # reflections, and a rolling object demonstrates that far better than a breaking one. Its
    # reflection travels ACROSS the glass, pairing continuously with the real object, where a
    # shatter mostly shows a reflection appearing once and then a static debris field.
    mode = "roll" if rng.random() < 0.70 else "shatter"
    # Wide glass for rolling, so the reflection stays in it for most of the traverse rather
    # than entering and leaving in a few frames. Height is capped either way: these cameras
    # pitch down and only about 1.0 m of standing height is ever in frame.
    if mode == "roll":
        mir_w = rng.uniform(0.95, 1.75)
    else:
        mir_w = rng.uniform(0.85, 1.35)
    mir_h = rng.uniform(0.80, 1.10)
    tilt_deg = rng.uniform(-38.0, 38.0)
    # Nearly upright. Leaning the glass back 8-16 degrees was meant to aim it at the room
    # rather than the floor, and it did -- which is exactly wrong for this scenario, because
    # the insertion is ON the floor. Reflecting a plane tilted back by t swings the virtual
    # image down by 2t, pushing a rolling ball's reflection below the visible glass entirely:
    # 32 of 39 rejects were "no reflection", with 0.27% of glass pixels changed against 3.8%
    # for the ones that worked. A vertical mirror puts the virtual object at the same height
    # as the real one, which is where the camera can see it.
    pitch_deg = rng.uniform(0.0, 4.0)
    roll_speed = rng.uniform(0.9, 1.9)
    roll_side = 1.0 if rng.random() < 0.5 else -1.0
    roll_offset = rng.uniform(0.18, 0.38)    # how far in front of the glass it rolls
    behind = rng.uniform(0.18, 0.42)         # how far past the props the mirror stands
    kind = rng.choice(["mug", "bowl", "vase"])
    # 1.25x the shatter bands. The glass stands beyond the props, so anything placed near it
    # is further from the lens than in the plain shatter scenario, and 9 of the first 25
    # seeds were rejected for a mask below the floor.
    scale = 1.25 * (S.SHAPES[kind]["lo"]
                    + rng.random() * (S.SHAPES[kind]["hi"] - S.SHAPES[kind]["lo"]))
    colour = rng.choice(S.GLAZES)
    n_cells = rng.randint(4, 8)
    frac_seed = rng.randint(1, 999999)
    tilt = (rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(0, 6.283))
    bias_strength = rng.uniform(0.25, 0.45)
    # Closer to the glass than the prototype's 0.30-0.60: at that distance the reflected
    # copy was small and easy to miss. Nearer pairs it obviously with the real object.
    # 0.20-0.42, NOT closer. I moved this to 0.08-0.20 on the theory that reflected size
    # falls off with distance, and the reflection got WEAKER: 0.0022 -> 0.0006. From the
    # camera an object standing almost flush against the glass covers its own reflection,
    # so there is an optimum rather than a monotonic gain, and the original range was
    # already near it. Pushed slightly out instead, which separates object from image.
    stand = rng.uniform(0.20, 0.42)          # object's distance out from the glass
    lateral = rng.uniform(-0.30, 0.30)
    drop_h = rng.uniform(0.55, 0.85)         # must stay under the visible-height ceiling

    scn.frame_set(1)
    cam_pos = cam.matrix_world.translation.copy()
    away = (focus - Vector((cam_pos.x, cam_pos.y, focus.z)))
    away = away.normalized() if away.length > 1e-6 else Vector((1.0, 0.0, 0.0))
    # Stand it just beyond the props, glass turned back toward the camera and angled off
    # axis so the reflection is a second view of the room rather than of empty space.
    base = Vector((focus.x, focus.y, 0.0)) + away * behind
    yaw = math.atan2(-away.y, -away.x) + math.radians(tilt_deg)
    inward = Vector((math.cos(yaw), math.sin(yaw), 0.0))

    def framed(pt, lo=0.04, hi=0.96):
        r = P.project_ndc(scn, cam, pt)
        return r is not None and r[2] > 0 and lo <= r[0] <= hi and lo <= r[1] <= hi

    def mirror_ndc_box(f):
        """Screen-space bounding box of the glass at frame `f`."""
        scn.frame_set(f)
        us, vs = [], []
        for sx in (-0.5, 0.5):
            for sz in (0.02, 0.98):
                c = base + right * (sx * mir_w) + Vector((0.0, 0.0, mir_h * sz))
                r = P.project_ndc(scn, cam, c)
                if r is None or r[2] <= 0:
                    return None
                us.append(r[0])
                vs.append(r[1])
        return min(us), max(us), min(vs), max(vs)

    def reflected_into_glass(pt, f=1):
        """Would `pt` actually be SEEN in the mirror from this camera?

        Being in frame and being near the glass are not the same as being reflected into
        it -- 10 of the first 25 production seeds were rejected for "no reflection" while
        satisfying both. A mirror image of a point appears where the point MIRRORED through
        the glass plane projects, so reflect it and check that lands inside the glass on
        screen. Purely geometric, so it costs nothing and runs before any render.
        """
        box = mirror_ndc_box(f)
        if box is None:
            return False
        d = (pt - glass_pt).dot(glass_n)
        if d <= 0.01:                       # behind the glass: nothing to reflect
            return False
        virt = pt - glass_n * (2.0 * d)
        r = P.project_ndc(scn, cam, virt)
        if r is None or r[2] <= 0:
            return False
        u0, u1, v0, v1 = box
        pad_u, pad_v = (u1 - u0) * 0.06, (v1 - v0) * 0.06
        return (u0 + pad_u) <= r[0] <= (u1 - pad_u) and (v0 + pad_v) <= r[1] <= (v1 - pad_v)

    # Verify the mirror is actually IN SHOT before building anything. The wall version was
    # never checked, and both prototype renders came back with no mirror visible at all.
    corners_ok = True
    right = Vector((-inward.y, inward.x, 0.0))
    # TRUE normal of the glass, including its pitch. The reflection test previously used the
    # horizontal `inward`, which is only the normal when the mirror is exactly vertical --
    # so with any lean it reflected through the wrong plane and happily passed seeds whose
    # reflection was nowhere near the camera.
    _p = math.radians(pitch_deg)
    glass_n = Vector((math.cos(_p) * math.cos(yaw),
                      math.cos(_p) * math.sin(yaw),
                      math.sin(_p))).normalized()
    glass_pt = Vector((base.x, base.y, mir_h * 0.5))
    for f in (1, NFRAMES // 2, NFRAMES):
        scn.frame_set(f)
        for sx in (-0.5, 0.5):
            for sz in (0.03, 0.97):
                c = base + right * (sx * mir_w) + Vector((0.0, 0.0, mir_h * sz))
                if not framed(c):
                    corners_ok = False
    scn.frame_set(1)

    # If the first size does not fit, try smaller ones before abandoning the seed. The
    # corner test above is not relaxed -- a mirror that leaves the shot mid-clip is
    # still rejected -- but "this mirror is too big for this camera" is a reason to use
    # a smaller mirror, not a reason to throw the scene away. Four of six seeds were
    # being lost to a single oversized first guess.
    #
    # Shrinking also raises the reflection score: reflection_diff is a mean over GLASS
    # pixels, so the same reflected object in a smaller mirror is a larger fraction of
    # it. The oversized default was diluting the number I later misread as a faint
    # reflection.
    if not corners_ok:
        _fit_scales = [0.82, 0.68, 0.56, 0.46, 0.38]
        _base_w, _base_h, _base_behind = mir_w, mir_h, behind
        for _sc in _fit_scales:
            mir_w = _base_w * _sc
            mir_h = _base_h * max(_sc, 0.55)      # keep it a mirror, not a letterbox
            # Stand it a little further back as it shrinks, so it still reads as part
            # of the room rather than a panel hovering at the focus.
            behind = _base_behind * (1.0 + (1.0 - _sc) * 0.5)
            base = Vector((focus.x, focus.y, 0.0)) + away * behind
            glass_pt = Vector((base.x, base.y, mir_h * 0.5))
            corners_ok = True
            for f in (1, NFRAMES // 2, NFRAMES):
                scn.frame_set(f)
                for sx in (-0.5, 0.5):
                    for sz in (0.03, 0.97):
                        c = base + right * (sx * mir_w) + Vector((0.0, 0.0, mir_h * sz))
                        if not framed(c):
                            corners_ok = False
            scn.frame_set(1)
            if corners_ok:
                log(f"mirror shrunk to {_sc:.2f} ({mir_w:.2f}x{mir_h:.2f} m) to stay in shot")
                break
    if not corners_ok:
        return None, ("mirror will not stay in frame for this camera "
                      "at any size down to 0.38x")

    # Reject shallow viewing angles across the WHOLE move, not just frame 1. The camera
    # orbits, so a mirror that faces it at the start can be nearly edge-on by the end.
    glass_n = Vector((math.cos(yaw), math.sin(yaw), 0.0))
    worst = 90.0
    for f in (1, NFRAMES // 3, 2 * NFRAMES // 3, NFRAMES):
        scn.frame_set(f)
        to_cam = cam.matrix_world.translation - Vector((base.x, base.y, mir_h * 0.5))
        to_cam.z = 0.0
        if to_cam.length < 1e-6:
            continue
        ang = math.degrees(math.acos(max(-1.0, min(1.0, glass_n.dot(to_cam.normalized())))))
        worst = min(worst, 90.0 - abs(ang))
    scn.frame_set(1)
    if worst < GATE_MIN_VIEW_ANGLE_DEG:
        return None, f"glass goes edge-on to the camera ({worst:.0f} deg)"

    mir, mir_centre, inward = add_mirror(scn, base, yaw, mir_w, mir_h, pitch_deg)
    side = Vector((-inward.y, inward.x, 0.0)).normalized()
    spot = Vector((mir_centre.x, mir_centre.y, 0.0)) + inward * stand + side * lateral
    if mode == "roll":
        # Roll it across the front of the glass, parallel to it, so the reflection tracks
        # sideways rather than simply growing and shrinking.
        along = Vector((-inward.y, inward.x, 0.0)).normalized() * roll_side
        spot = Vector((mir_centre.x, mir_centre.y, 0.0)) + inward * roll_offset - along * 0.55
        roll_dir = along
        if not (framed(Vector((spot.x, spot.y, 0.12)))
                and framed(Vector((spot.x, spot.y, 0.12)) + along * 1.10)):
            return None, "roll path would leave the frame"
        mid = Vector((spot.x, spot.y, 0.12)) + along * 0.55
        if not reflected_into_glass(mid):
            return None, "roll path is not reflected into the glass"
    else:
        roll_dir = None
        if not (framed(Vector((spot.x, spot.y, drop_h)))
                and framed(Vector((spot.x, spot.y, 0.04)))):
            return None, "object would fall outside the frame"
        if not (reflected_into_glass(Vector((spot.x, spot.y, drop_h * 0.6)))
                or reflected_into_glass(Vector((spot.x, spot.y, 0.10)))):
            return None, "object is not reflected into the glass"

    info = {"mode": mode, "object_kind": kind, "object_scale": round(scale, 3),
            "mirror_pitch_deg": round(pitch_deg, 1),
            "view_angle_deg": round(worst, 1),
            "drop_height_m": round(drop_h, 3), "cells_requested": n_cells,
            "mirror_w": round(mir_w, 3), "mirror_h": round(mir_h, 3),
            "mirror_tilt_deg": round(tilt_deg, 1), "stand_off_m": round(stand, 3),
            "env": env.get("kind"), "cam": cam_info}

    shards, bonds, ball = [], [], None
    if with_object and mode == "roll":
        # NO rng CALLS BELOW THIS LINE.
        # make_ball draws from the asset library, so it needs an rng -- give it a private
        # one seeded from a value drawn on the shared stream, never the shared stream
        # itself. Branch A must walk an identical sequence.
        import random as _r
        # make_ball returns (object, info), not an object -- assuming otherwise cost a
        # crash on the first roll seed.
        ball, ball_info = P.make_ball(_r.Random(frac_seed), P.AssetLib(P.ASSET_INDEX),
                                      "INSERTED")
        if ball is None:
            return None, "no rollable asset available"
        info["object_label"] = ball_info.get("object_label")
        info["ball_asset"] = ball_info.get("asset")
        ball["shatter_part"] = 1          # reuse the insertion tag for the mask
        rad = max(ball.dimensions) / 2.0
        start = Vector((spot.x, spot.y, rad + 0.01))
        ball.location = start
        P.launch_rolling(ball, roll_dir, roll_speed, start)
        info["ball_radius_m"] = round(rad, 4)
        info["roll_speed_ms"] = round(roll_speed, 3)
    elif with_object:
        # NO rng CALLS BELOW THIS LINE
        ob, glaze, biscuit, vol = S.make_ceramic(kind, scale, colour)
        ob.location = (spot.x, spot.y, drop_h)
        ob.rotation_euler = tilt
        mass = S.CERAMIC_DENSITY * vol
        n_eff = max(S.MIN_CELLS, min(n_cells, int(mass / S.MIN_SHARD_MASS)))
        shards, vol0, vol1 = FR.fracture(
            ob, n_eff, seed=frac_seed,
            bias_to=(spot.x, spot.y, drop_h - 0.02), bias_strength=bias_strength,
            inner_material=biscuit, name_prefix="shard", tag="shatter_part")
        if not shards:
            return None, "fracture produced no shards"
        info.update({"shards": len(shards), "object_mass_kg": round(mass, 4),
                     "volume_kept": round(vol1 / max(vol0, 1e-12), 4)})
        for s in shards:
            FR.shrink_shard_clearance(s, S.SHARD_CLEARANCE)
        per = mass / len(shards)
        for s in shards:
            P.add_rb(s, "ACTIVE", "CONVEX_HULL", mass=per, friction=0.94, restitution=0.0)
            rb = s.rigid_body
            rb.collision_margin = S.SHARD_MARGIN
            rb.use_deactivation = True
            rb.deactivate_linear_velocity = S.DEACTIVATE_LINEAR
            rb.deactivate_angular_velocity = S.DEACTIVATE_ANGULAR
            t_fall = math.sqrt(max(2.0 * drop_h / 9.81, 1e-6))
            f_impact = 1 + t_fall * FPS
            f_lo = min(NFRAMES - 1, int(f_impact + S.DAMP_RAMP_AFTER))
            f_hi = min(NFRAMES, f_lo + S.DAMP_RAMP_SPAN)
            for f, lin, ang in ((1, S.SHARD_LINEAR_DAMPING_FALL, S.SHARD_ANGULAR_DAMPING_FALL),
                                (f_lo, S.SHARD_LINEAR_DAMPING_FALL, S.SHARD_ANGULAR_DAMPING_FALL),
                                (f_hi, S.SHARD_LINEAR_DAMPING, S.SHARD_ANGULAR_DAMPING),
                                (NFRAMES, S.SHARD_LINEAR_DAMPING, S.SHARD_ANGULAR_DAMPING)):
                rb.linear_damping = lin
                rb.angular_damping = ang
                rb.keyframe_insert("linear_damping", frame=f)
                rb.keyframe_insert("angular_damping", frame=f)

        v_impact = math.sqrt(2.0 * 9.81 * max(drop_h - 0.02, 0.05))
        threshold = max(S.BREAK_COEFF * mass * v_impact, S.BREAK_MIN)
        bonds = FR.bond_pairs(shards, k=len(shards) - 1)
        for k, (i, j) in enumerate(bonds):
            mid = (FR.shard_centroid(shards[i]) + FR.shard_centroid(shards[j])) * 0.5
            e = S.new_constraint(f"bond_{k}", mid)
            rc = e.rigid_body_constraint
            rc.type = "FIXED"
            rc.object1, rc.object2 = shards[i], shards[j]
            rc.disable_collisions = True
            rc.use_breaking = True
            rc.breaking_threshold = threshold
        rbw = scn.rigidbody_world
        if rbw is not None:
            rbw.substeps_per_frame = max(P.SUBSTEPS, 60)
            rbw.solver_iterations = max(P.SOLVER_ITERS, 80)

    return {"scn": scn, "cam": cam, "env": env, "dyn": dyn, "settled": settled,
            "shards": shards, "bonds": bonds, "ball": ball, "mirror": mir,
            "mode": mode, "info": info}, None


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=P.CYCLES_SAMPLES)
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"mirror_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)
    meta = {"seed": a.seed, "frames": NFRAMES, "fps": FPS,
            "video_resolution": [P.RES_X, P.RES_Y], "scenario": "mirror_shatter_probe"}

    built, err = build(a.seed, True)
    if built is None:
        log(f"BUILD FAIL seed={a.seed}: {err}")
        return 2
    scn, cam = built["scn"], built["cam"]
    meta.update(built["info"])
    P.bake(scn, built["dyn"], built["settled"])

    P.configure_render(scn, a.samples)
    # Two masks: the insertion (what the dataset ships) and the mirror's screen area (used
    # only to carve the reflection out of the integrity check, never shipped).
    # Rendered BEFORE the reflection is stripped, from the scene both halves share.
    mp = os.path.join(sd, "mask_first.png")
    render_region_mask(scn, mp, lambda o: bool(o.get("shatter_part")), S.SHARD_PASS_INDEX)
    meta["mask_coverage"] = round(P.mask_coverage(mp), 6)
    mm = os.path.join(sd, "mask_mirror.png")
    render_region_mask(scn, mm, lambda o: bool(o.get("mirror_surface")), MIRROR_PASS_INDEX)
    meta["mirror_coverage"] = round(P.mask_coverage(mm), 6)

    # ── both halves from the SAME baked scene ────────────────────────────
    # A first, with the object and its reflection intact: that is the plausible half,
    # and it has to contain the same ball doing the same thing as the implausible one.
    # Previously A was build(seed, False) -- an empty room -- so the pair showed
    # "nothing" against "object without a reflection" and never showed what a correct
    # reflection looks like.
    da = os.path.join(sd, "_frames_a")
    # Per-frame masks, rendered with branch A. Both branches share one build and one
    # bake and differ only in glossy visibility, so this sequence is correct for
    # video_b as well -- the objects are in identical positions.
    meta["mask_ids"] = assign_mirror_ids(scn)
    idx_dir = os.path.join(sd, "_idx")
    _idx_node = setup_index_output(scn, idx_dir)
    if _idx_node is None:
        print("  WARN no IndexOB output; per-frame masks skipped")
    P.render_frames(scn, da)
    _mi = collect_index_masks(idx_dir, os.path.join(sd, "segmentation.npz"))
    if _mi:
        meta["segmentation"] = _mi
        # Mute the node BEFORE removing the directory: branch B renders next and would
        # otherwise write a fresh set of idx_ frames straight back into it.
        if _idx_node is not None:
            _idx_node.mute = True
        shutil.rmtree(idx_dir, ignore_errors=True)
    else:
        meta["segmentation"] = None
        meta["mask_ids"] = None
        print("  WARN masks not produced for this scene")
    P.encode(da, os.path.join(sd, "video_a.mp4"))
    shutil.copyfile(os.path.join(da, "f0001.png"), os.path.join(sd, "frame_a_0001.png"))

    # Then strip the reflection and render the SAME scene again. Not a second build:
    # rebuilding re-runs the rigid-body solve, and any divergence there lands outside
    # the mirror where it has nothing to do with the violation. Two renders of one
    # baked scene differ by exactly one visibility flag, and cost one bake instead
    # of two.
    if IMPL_NO_REFLECT:
        _n = strip_reflection()
        meta["reflection_stripped_objects"] = _n
        meta["impl_keep_shadow"] = IMPL_KEEP_SHADOW
        log(f"IMPL: {_n} insertion parts removed from glossy rays "
            f"(shadow kept={IMPL_KEEP_SHADOW})")
    else:
        meta["reflection_stripped_objects"] = 0

    db = os.path.join(sd, "_frames_b")
    P.render_frames(scn, db)
    P.encode(db, os.path.join(sd, "video_b.mp4"))
    shutil.copyfile(os.path.join(db, "f0001.png"), os.path.join(sd, "frame_b_0001.png"))

    # ---- the two measurements this probe exists for ------------------------------
    import numpy as np
    from liquid_pairgen import _load_gray, _dilate
    A = _load_gray(os.path.join(sd, "frame_a_0001.png"))
    B = _load_gray(os.path.join(sd, "frame_b_0001.png"))
    obj = _load_gray(mp)[:, :, 0] < 0.5
    mirror = _load_gray(mm)[:, :, 0] < 0.5
    d = np.abs(A - B).mean(axis=2)

    obj_d = _dilate(obj, 28)
    in_mirror = mirror & ~obj_d
    outside = ~mirror & ~obj_d
    # Frame 1 kept for reference, but it is NOT what the gate judges. In a drop the
    # object is still at the top of its fall at frame 1 and in a roll it has not
    # reached the glass yet, so f0001 samples the reflection at its weakest.
    meta["reflection_diff_frame1"] = round(float(d[in_mirror].mean()) if in_mirror.any() else 0.0, 5)

    # Sweep the whole clip for the PEAK. Both sequences are already on disk -- the
    # renders happened, only f0001 was ever copied out -- so this is diffing, not
    # rendering. Peak rather than a time-average because the question is whether a
    # reflection is ever clearly there; averaging would punish a scene where the
    # object crosses the glass for a third of the clip, which is a GOOD example.
    #
    # The static mirror mask alone is the right region here: the object is identical
    # in both branches (only glossy visibility differs), so its own pixels cancel in
    # |A-B| and what survives inside the glass is the reflection.
    import glob as _glob
    _fa = sorted(_glob.glob(os.path.join(da, "f*.png")))
    _fb = sorted(_glob.glob(os.path.join(db, "f*.png")))
    _step = int(os.environ.get("MIRROR_DIFF_STEP", "3"))
    _peak, _peak_f, _peak_frac = meta["reflection_diff_frame1"], 1, 0.0
    _series = []
    for _i in range(0, min(len(_fa), len(_fb)), max(1, _step)):
        try:
            _A = _load_gray(_fa[_i])
            _B = _load_gray(_fb[_i])
        except Exception:
            continue
        _d = np.abs(_A - _B).mean(axis=2)
        if not mirror.any():
            continue
        _m = float(_d[mirror].mean())
        _series.append(round(_m, 5))
        if _m > _peak:
            _peak = _m
            _peak_f = _i + 1
            _peak_frac = float((_d[mirror] > 0.03).mean())
    meta["reflection_diff_mean"] = round(_peak, 5)
    meta["reflection_diff_peak_frame"] = _peak_f
    meta["reflection_changed_frac"] = round(_peak_frac, 5)
    meta["reflection_diff_series"] = _series
    meta["reflection_frames_compared"] = len(_series)
    meta["outside_diff_mean"] = round(float(d[outside].mean()) if outside.any() else 0.0, 5)
    meta["outside_changed_frac"] = round(float((d[outside] > 0.03).mean()) if outside.any() else 0.0, 5)

    # NOTE: reject() removes _frames_a/_frames_b, so the peak sweep above must stay
    # ABOVE this point. It reads both sequences off disk.
    def reject(reason, code):
        meta.update({"status": "rejected", "reason": reason})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        shutil.rmtree(db, ignore_errors=True)
        shutil.rmtree(da, ignore_errors=True)
        log(f"REJECT seed={a.seed} {reason}")
        return code

    if not (GATE_MIN_MASK_FRAC <= meta["mask_coverage"] <= GATE_MAX_MASK_FRAC):
        return reject(f"mask {meta['mask_coverage']:.4f}", 7)
    # The reflection must carry the insertion. Without this the pair is just an object in a
    # room that happens to contain a mirror, which teaches nothing about reflections.
    if meta["reflection_diff_mean"] < GATE_MIN_REFLECTION_DIFF:
        return reject(f"no reflection (peak {meta['reflection_diff_mean']:.4f} at "
                      f"frame {meta['reflection_diff_peak_frame']}, "
                      f"f1 {meta['reflection_diff_frame1']:.4f})", 8)
    # And everything OUTSIDE the object and the glass must still match between branches.
    if (meta["outside_diff_mean"] > GATE_MAX_OUTSIDE_DIFF
            or meta["outside_changed_frac"] > GATE_MAX_OUTSIDE_FRAC):
        return reject(f"scene mismatch outside the mirror "
                      f"({meta['outside_diff_mean']:.4f})", 9)

    kind_txt = ("a ball" if built["mode"] == "roll"
                else f"a ceramic {built['info']['object_kind']}")
    action = ("rolls across the floor in front of a mirror, its reflection following it"
              if built["mode"] == "roll"
              else "falls to the floor in front of a mirror and shatters, the pieces "
                   "and their reflections scattering")
    meta.update({
        "status": "ok",
        "object_label": "ball" if built["mode"] == "roll" else "ceramic object",
        "caption_before": "A furnished room with a mirror and objects at rest, seen from a "
                          "moving camera.",
        "caption_after": f"In a furnished room with a mirror, {kind_txt} {action}, seen "
                         f"from the same moving camera.",
        "files": {"video_a": "video_a.mp4", "video_b": "video_b.mp4",
                  "mask_first": "mask_first.png",
                  "frame_a_first": "frame_a_0001.png",
                  "frame_b_first": "frame_b_0001.png"},
    })
    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    shutil.rmtree(db, ignore_errors=True)
    shutil.rmtree(da, ignore_errors=True)
    log(f"OK seed={a.seed} {built['mode']} {meta.get('object_kind')} "
        f"mask={meta['mask_coverage']:.4f} view={meta.get('view_angle_deg')} "
        f"REFLECT={meta['reflection_diff_mean']:.4f} "
        f"OUTSIDE={meta['outside_diff_mean']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
