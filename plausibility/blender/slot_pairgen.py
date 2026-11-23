"""Hole in the wall: a shape only fits its slot in one orientation.

A wall carries a slot cut to the object's own cross-section. The object flies at it
edge-on. In the plausible clip it turns to line up and passes through with clearance. In
the implausible clip it does not turn, and goes through anyway -- the slot's edges cut
across its body where it is wider than the opening.

WHY ORIENTATION AND NOT HOLE SIZE. The obvious version -- shrink the hole -- makes the
two branches differ in the hole, so the question collapses to "is this object bigger than
that gap", a size comparison rather than a claim about matter. Here both branches carry
the SAME wall, the SAME slot and the SAME object on the SAME path, and differ in one
interpretable thing: whether the object rotated. The violation reads as "it went through
sideways", which is what the game show makes legible.

WHY THE SLOT MATTERS AT ALL. Passing through the wall away from the opening is just
phase_through, which this project already dropped -- and dropped partly for being
undetectable, on 2.4x less training data than every other category, so that verdict was
confounded. The slot turns "should it have collided" into a measurable quantity: the
object's cross-section against the opening it is crossing.

    plausible    turns to match the slot, crosses with clearance
    implausible  stays edge-on, crosses anyway

The gates are geometric and cost no render: at the crossing frame the object's
cross-section either fits the opening or overflows it, and either way the object has to
actually get to the far side.

Keyframed, not simulated -- a rigid-body solver would simply stop the object at the wall.
That is true of the box, turntable and ramp-loop too, so the asserted motion is
consistent with the rest of the set.

    blender -b --python slot_pairgen.py -- --seed 1 --out DIR [--samples 40]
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

# Wall: a slab in the XZ plane at y=0. Thick enough to read as solid, thin enough that
# the crossing is brief.
WALL_W = float(os.environ.get("SLOT_WALL_W", "2.20"))
WALL_H = float(os.environ.get("SLOT_WALL_H", "1.60"))
WALL_T = float(os.environ.get("SLOT_WALL_T", "0.22"))
WALL_Z0 = float(os.environ.get("SLOT_WALL_Z0", "0.0"))

# The object travels along +Y and crosses y=0. Rotation is about Y, the travel axis, so
# turning changes which way the cross-section presents to the slot.
Y_START = float(os.environ.get("SLOT_Y_START", "-1.15"))
Y_END = float(os.environ.get("SLOT_Y_END", "1.15"))
F_MOVE_A = int(os.environ.get("SLOT_F_MOVE_A", "6"))
F_MOVE_B = int(os.environ.get("SLOT_F_MOVE_B", "76"))
F_TURN_A = int(os.environ.get("SLOT_F_TURN_A", "12"))
F_TURN_B = int(os.environ.get("SLOT_F_TURN_B", "26"))

# Clearance built into the slot, as a multiplier on the object's aligned cross-section.
# Generous on purpose: a near-miss fit would make the plausible clip look like it is
# clipping too, and then the two branches are not visually distinct.
SLOT_CLEAR = float(os.environ.get("SLOT_CLEAR", "1.22"))

OBJ_SPAN = float(os.environ.get("SLOT_OBJ_SPAN", "0.62"))   # long axis, m
OBJ_THICK = float(os.environ.get("SLOT_OBJ_THICK", "0.16"))  # short axes, m

TONES = [(0.82, 0.24, 0.16), (0.16, 0.42, 0.78), (0.95, 0.72, 0.14),
         (0.20, 0.62, 0.34), (0.60, 0.24, 0.68)]

# Shapes that only fit one way. A square or a sphere would fit at any rotation and the
# category would have no violation to show.
SHAPES = tuple(os.environ.get(
    "SLOT_SHAPES", "bar,ell,tee,cross_uneven,oval,oval_flat").split(","))
# The flip violation needs a feature that a 180 degree roll actually moves. The shapes
# above keep their Z arms deliberately SHORT (a tall arm makes the slot tall and weakens
# the orientation violation), which also makes them nearly symmetric under a flip: `ell`
# measures only ~8% overflow when flipped. These two carry a prominent off-centre arm
# instead, and are used ONLY for the flip variant, where a tall slot costs nothing.
SHAPES_FLIP = tuple(os.environ.get("SLOT_SHAPES_FLIP", "hook,stepped").split(","))
# Slot roll: the angle the opening is cut at, and therefore the angle the plausible
# branch turns to. 0 is the old always-horizontal behaviour.
SLOT_ROLLS = tuple(float(x) for x in
                   os.environ.get("SLOT_ROLLS", "0,90").split(","))
SUB_KINDS = tuple(os.environ.get("SLOT_SUB_KINDS", "orientation,flip").split(","))
# Both branches rotate by this much; plausible ends at 0 (aligned), implausible at
# 2x it (misaligned). Equal motion on both sides, so "it turned" carries no signal.
TURN_DEG = float(os.environ.get("SLOT_TURN_DEG", "45.0"))

# At the crossing frame the cross-section must clearly fit (plausible) or clearly not
# (implausible). Set from geometry, so these are assertions rather than guesses.
GATE_PLAUS_FIT = float(os.environ.get("GATE_PLAUS_FIT", "0.95"))
GATE_IMPL_FIT = float(os.environ.get("GATE_IMPL_FIT", "1.30"))
# Fraction of the object's cross-section overlapping wall material at the crossing.
GATE_PLAUS_OVERFLOW = float(os.environ.get("GATE_PLAUS_OVERFLOW", "0.02"))
GATE_IMPL_OVERFLOW = float(os.environ.get("GATE_IMPL_OVERFLOW", "0.10"))
GATE_MIN_VIS_PX = int(os.environ.get("GATE_MIN_VIS_PX", "900"))
# Frames during which the object overlaps wall material. Overflow says how MUCH of the
# cross-section is in solid matter; nothing said for how LONG, and a 3-frame violation
# satisfied every other gate while looking exactly like the plausible twin.
GATE_MIN_CROSS_FRAMES = int(os.environ.get("GATE_MIN_CROSS_FRAMES", "8"))


def crossing_frames():
    """Frames whose object bbox straddles the wall slab, under LINEAR travel."""
    reach = WALL_T * 0.5 + OBJ_THICK * 0.5
    out = []
    for f in range(1, NFRAMES + 1):
        if f <= F_MOVE_A:
            y = Y_START
        elif f >= F_MOVE_B:
            y = Y_END
        else:
            y = Y_START + (Y_END - Y_START) * (f - F_MOVE_A) / (F_MOVE_B - F_MOVE_A)
        if abs(y) < reach:
            out.append(f)
    return out


def log(msg):
    print(f"[slot] {msg}", flush=True)


def shape_prim(kind):
    """Which primitive a shape is built from: "cube" or "cyl"."""
    return "cyl" if kind.startswith("oval") else "cube"


def shape_parts(kind):
    """(offset, half-extent) parts in the object's local frame.

    Long axis is X, so rotating 90 degrees about Y stands it on end and the slot no
    longer admits it. A shape whose cross-section survives that rotation (a circle, a
    square) would fit both ways and could not carry a violation.
    """
    s, t = OBJ_SPAN * 0.5, OBJ_THICK * 0.5
    if kind == "oval":
        return [((0, 0, 0), (s, t, t * 1.45))]
    if kind == "oval_flat":
        return [((0, 0, 0), (s, t, t * 0.72))]
    if kind == "bar":
        return [((0, 0, 0), (s, t, t))]
    # Z arms are deliberately SHORT. A tall arm makes the slot tall, and rotating 90
    # degrees then swaps a wide profile for one that nearly fits -- an 0.55*s arm
    # measured fit 1.207, under the 1.30 gate, so its violation was too weak to keep.
    if kind == "ell":
        return [((0, 0, 0), (s, t, t)),
                ((-s + t, 0, s * 0.26), (t, t, s * 0.26))]
    if kind == "tee":
        return [((0, 0, 0), (s, t, t)),
                ((0, 0, s * 0.24), (t, t, s * 0.24))]
    if kind == "hook":
        # long arm at one end only: a flip swings it to the far end and well outside
        return [((0, 0, 0), (s, t, t)),
                ((-s + t * 1.5, 0, s * 0.40), (t * 1.5, t, s * 0.40))]
    if kind == "stepped":
        # a wide shoulder on one half, so the flipped profile is a mirror image
        return [((0, 0, 0), (s, t, t)),
                ((s * 0.45, 0, s * 0.34), (s * 0.42, t, s * 0.34))]
    # cross_uneven: off-centre arm, so 180 degrees is not a free pass either
    return [((0, 0, 0), (s, t, t)),
            ((s * 0.30, 0, s * 0.22), (t, t, s * 0.22))]


def _add_part(kind, off, ext):
    """One primitive at `off` with half-extents `ext`.

    The cylinder is laid along Y, the travel axis, so its ELLIPTICAL cross-section is the
    thing the slot has to admit -- x and z scale the ellipse, y its length.
    """
    if shape_prim(kind) == "cyl":
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=48, radius=1.0, depth=2.0, location=off,
            rotation=(math.radians(90.0), 0.0, 0.0))
        ob = bpy.context.object
        ob.scale = (ext[0], ext[2], ext[1])   # x, z ellipse; y (depth) is the length
    else:
        bpy.ops.mesh.primitive_cube_add(size=2.0, location=off)
        ob = bpy.context.object
        ob.scale = ext
    return ob


def build_object(kind, tone, name="SHAPE"):
    parts = []
    for off, ext in shape_parts(kind):
        parts.append(_add_part(kind, off, ext))
    bpy.ops.object.select_all(action="DESELECT")
    for ob in parts:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    obj.name = name
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    P.assign(obj, P.simple_material("ShapeMat", tone, roughness=0.42))
    return obj


def local_xz_extent(obj):
    """Half-extents of the object's own bbox in X and Z, ignoring its transform."""
    xs = [c[0] for c in obj.bound_box]
    zs = [c[2] for c in obj.bound_box]
    return (max(xs) - min(xs)) * 0.5, (max(zs) - min(zs)) * 0.5


def world_xz_extent(obj):
    """Full extents in world X and Z with the current transform applied -- this is what
    the slot has to admit."""
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return (max(p.x for p in pts) - min(p.x for p in pts),
            max(p.z for p in pts) - min(p.z for p in pts))


def _xsec_mask(kind, roll, clear, gx, gz):
    """Boolean cross-section mask on grid (gx, gz), centred on the pass point.

    Rotation about Y by `roll`, so a world point is tested in the shape's own frame via
    the inverse rotation. Cubes are rectangles in (x, z); the cylinders are laid along
    the travel axis, so their cross-section is an ellipse with semi-axes ext[0], ext[2].
    """
    import numpy as np
    c, sn = math.cos(-roll), math.sin(-roll)
    u = gx * c + gz * sn
    v = -gx * sn + gz * c
    m = np.zeros(gx.shape, dtype=bool)
    is_cyl = shape_prim(kind) == "cyl"
    for off, ext in shape_parts(kind):
        ex, ez = ext[0] * clear, ext[2] * clear
        du, dv = u - off[0], v - off[2]
        if is_cyl:
            m |= (du / ex) ** 2 + (dv / ez) ** 2 <= 1.0
        else:
            m |= (np.abs(du) <= ex) & (np.abs(dv) <= ez)
    return m


def xsec_overflow(kind, roll, slot_roll, clear=SLOT_CLEAR, n=384):
    """Fraction of the object's cross-section lying OUTSIDE the opening.

    This is the real predicate: "passes through solid matter" means object area where
    there is wall. The bbox ratio in fit_ratio cannot express it -- a 180 degree roll has
    an identical bbox -- so gating on fit alone would reject every flip seed as having no
    violation while the notch ploughed straight through the wall.
    """
    import numpy as np
    R = max(max(abs(o[0]) + e[0], abs(o[2]) + e[2])
            for o, e in shape_parts(kind)) * clear * 1.25
    ax = np.linspace(-R, R, n)
    gx, gz = np.meshgrid(ax, ax)
    obj = _xsec_mask(kind, roll, 1.0, gx, gz)
    hole = _xsec_mask(kind, slot_roll, clear, gx, gz)
    a = int(obj.sum())
    if a == 0:
        return None
    return float((obj & ~hole).sum()) / float(a)


def build_wall(obj, rng):
    """A slab with the object's ALIGNED cross-section cut out of it, plus clearance."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, WALL_H * 0.5 + WALL_Z0))
    wall = bpy.context.object
    wall.name = "WALL"
    wall.scale = (WALL_W, WALL_T, WALL_H)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # One cube at a time. shape_parts overlaps its cubes, and joining them first leaves
    # interior faces -- non-manifold input, from which Blender's exact boolean can return
    # an EMPTY mesh. That is exactly what happened: the wall came back with 0 vertices
    # and the category rendered with no wall at all.
    n_before = len(wall.data.vertices)
    pass_z = float(obj["pass_z"])
    kind = obj["shape_kind"]
    roll = float(obj.get("slot_roll", 0.0))
    for i, (off, ext) in enumerate(shape_parts(kind)):
        # same primitive as the object, or the opening would not be its cross-section
        c = _add_part(kind, (off[0], 0.0, pass_z + off[2]),
                      (ext[0] * SLOT_CLEAR, WALL_T * 4.0, ext[2] * SLOT_CLEAR))
        c.name = f"CUTTER_{i}"
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        if abs(roll) > 1e-9:
            # Roll the cutter about the pass point, as a world matrix. Setting
            # rotation_euler[1] would compose with the cylinder's own 90-degree X
            # rotation under XYZ order and give a different opening than intended.
            from mathutils import Matrix
            piv = Vector((0.0, 0.0, pass_z))
            c.matrix_world = (Matrix.Translation(piv)
                              @ Matrix.Rotation(roll, 4, "Y")
                              @ Matrix.Translation(-piv)) @ c.matrix_world
            bpy.context.view_layer.objects.active = c
            bpy.ops.object.select_all(action="DESELECT")
            c.select_set(True)
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
            bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.update()

        m = wall.modifiers.new(f"slot_{i}", "BOOLEAN")
        m.operation = "DIFFERENCE"
        m.solver = "EXACT"
        m.object = c
        bpy.ops.object.select_all(action="DESELECT")
        wall.select_set(True)
        bpy.context.view_layer.objects.active = wall
        bpy.ops.object.modifier_apply(modifier=f"slot_{i}")
        bpy.data.objects.remove(c, do_unlink=True)
        bpy.context.view_layer.update()

    n_after = len(wall.data.vertices)
    if n_after == 0:
        raise RuntimeError("slot boolean emptied the wall (0 verts) -- no wall to cross")
    if n_after == n_before:
        raise RuntimeError(
            f"slot boolean changed nothing ({n_before} verts before and after) -- "
            f"the wall has no opening, so the plausible branch cannot pass through")

    tone = rng.choice([(0.55, 0.52, 0.46), (0.38, 0.40, 0.44), (0.62, 0.56, 0.42)])
    P.assign(wall, P.simple_material("WallMat", tone, roughness=0.75))
    # the opening, as the gate will measure it
    slot_w = (max(o[0] + e[0] for o, e in shape_parts(obj["shape_kind"])) -
              min(o[0] - e[0] for o, e in shape_parts(obj["shape_kind"]))) * SLOT_CLEAR
    slot_h = (max(o[2] + e[2] for o, e in shape_parts(obj["shape_kind"])) -
              min(o[2] - e[2] for o, e in shape_parts(obj["shape_kind"]))) * SLOT_CLEAR
    wall["verts_after_slot"] = n_after
    return wall, slot_w, slot_h


def animate(obj, impl, start_rot, end_rot):
    """Straight line through the wall, turning from start_rot to end_rot."""
    for f, y in ((1, Y_START), (F_MOVE_A, Y_START), (F_MOVE_B, Y_END), (NFRAMES, Y_END)):
        obj.location.y = y
        obj.keyframe_insert("location", index=1, frame=f)

    obj.rotation_mode = "XYZ"
    # BOTH branches turn, by the same magnitude, in opposite directions: plausible ends
    # aligned with the slot, implausible ends at twice the start angle and does not.
    # Leaving the implausible branch un-rotated made "it turned" a perfect predictor of
    # "plausible", learnable without looking at the shape or the opening at all.
    end_rot = (2.0 * start_rot) if impl else 0.0
    keys = ((1, start_rot), (F_TURN_A, start_rot),
            (F_TURN_B, end_rot), (NFRAMES, end_rot))
    for f, r in keys:
        obj.rotation_euler[1] = r
        obj.keyframe_insert("rotation_euler", index=1, frame=f)

    ad = obj.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            for kp in fc.keyframe_points:
                # LINEAR on location: BEZIER's ease-in-out is fastest at the midpoint,
                # which is the wall, cutting the crossing from 5 frames to 3. The turn
                # keeps its ease -- it completes long before contact.
                kp.interpolation = ("LINEAR" if fc.data_path == "location"
                                    else "BEZIER")
    return ad.action if ad else None


def crossing_frame():
    """Frame at which the object's centre is at the wall plane, from the Y keys."""
    span = F_MOVE_B - F_MOVE_A
    if span <= 0:
        return (F_MOVE_A + F_MOVE_B) // 2
    frac = (0.0 - Y_START) / (Y_END - Y_START)
    return int(round(F_MOVE_A + frac * span))


def build(seed, impl):
    import random
    rng = random.Random(seed * 6151 + 29)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.frame_start, scn.frame_end = 1, NFRAMES
    scn.render.fps = FPS

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_indoor(rng, lib)
    cam, cam_info = P.build_camera(rng, scn, env)

    sub = rng.choice(SUB_KINDS)
    slot_roll = math.radians(rng.choice(SLOT_ROLLS))
    kind = rng.choice(SHAPES_FLIP if sub == "flip" else SHAPES)
    tone = rng.choice(TONES)
    obj = build_object(kind, tone)
    obj["shape_kind"] = kind
    obj["slot_roll"] = slot_roll
    _, ez = local_xz_extent(obj)
    obj["pass_z"] = WALL_Z0 + max(WALL_H * 0.45, ez + 0.12)
    obj.location = (0.0, Y_START, obj["pass_z"])
    bpy.context.view_layer.update()

    wall, slot_w, slot_h = build_wall(obj, rng)
    delta = math.radians(TURN_DEG)
    if sub == "flip":
        # Equal turn, same direction, both branches: only the STARTING roll differs, by
        # 180 degrees. So "how far did it turn" and "which way did it turn" are both
        # uninformative, and the object arrives with an identical bounding box either
        # way -- the notch is simply on the wrong side.
        start_rot = slot_roll + math.pi - delta if impl else slot_roll - delta
        end_rot = slot_roll + math.pi if impl else slot_roll
    else:
        start_rot = slot_roll + delta
        end_rot = slot_roll + 2.0 * delta if impl else slot_roll
    animate(obj, impl, start_rot, end_rot)
    overflow = xsec_overflow(kind, end_rot, slot_roll)

    info = {"scenario": "slot_orientation", "seed": seed, "impl": impl,
            "sub_kind": sub,
            "slot_roll_deg": round(math.degrees(slot_roll), 2),
            "overflow": None if overflow is None else round(overflow, 4),
            "wall_verts": int(wall.get("verts_after_slot", 0)),
            "shape": kind, "slot_w": round(slot_w, 4), "slot_h": round(slot_h, 4),
            "slot_clearance": SLOT_CLEAR,
            "start_rot_deg": round(math.degrees(start_rot), 2),
            "end_rot_deg": round(math.degrees(end_rot), 2),
            "turn_magnitude_deg": round(abs(math.degrees(end_rot - start_rot)), 2),
            "turns": True,
            "crossing_frame": crossing_frame(), "camera": cam_info}
    return {"scn": scn, "cam": cam, "obj": obj, "wall": wall, "rng": rng,
            "slot": (slot_w, slot_h), "info": info,
            "sub": sub, "overflow": overflow}, None


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--sim-only", action="store_true")
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"slot_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)
    built, err = build(a.seed, IMPL_MODE)
    if built is None:
        log(f"BUILD FAIL seed={a.seed}: {err}")
        return 2
    scn, cam, obj, wall = built["scn"], built["cam"], built["obj"], built["wall"]
    slot_w, slot_h = built["slot"]
    meta = dict(built["info"])
    meta.update({"frames": NFRAMES, "fps": FPS,
                 "video_resolution": [P.RES_X, P.RES_Y]})

    # ---- geometric gates: no render needed to know whether this clip is valid ----
    cf = crossing_frame()
    scn.frame_set(cf)
    bpy.context.view_layer.update()
    ox, oz = world_xz_extent(obj)
    fit = max(ox / max(slot_w, 1e-6), oz / max(slot_h, 1e-6))
    meta["cross_extent_xz"] = [round(ox, 4), round(oz, 4)]
    meta["fit_ratio"] = round(fit, 4)

    scn.frame_set(NFRAMES)
    bpy.context.view_layer.update()
    y_end = float(obj.matrix_world.translation.y)
    meta["y_end"] = round(y_end, 4)
    crossed = y_end > 0.35
    meta["crossed"] = crossed

    if not crossed:
        log(f"REJECT seed={a.seed} object never reached the far side (y_end {y_end:.2f})")
        return 0
    xf = crossing_frames()
    meta["crossing_frames"] = xf
    meta["n_crossing_frames"] = len(xf)
    if len(xf) < GATE_MIN_CROSS_FRAMES:
        log(f"REJECT seed={a.seed} object overlaps the wall for only {len(xf)} frames "
            f"{xf} (need {GATE_MIN_CROSS_FRAMES}) -- the violation would be a flicker")
        return 0

    ovf = built["overflow"]
    meta["overflow"] = None if ovf is None else round(ovf, 4)
    if ovf is None:
        log(f"REJECT seed={a.seed} cross-section rasterised to nothing")
        return 0
    # ONE definition of "does it fit", used by both sub-kinds: how much of the object's
    # cross-section is where the wall is. fit_ratio (a bbox ratio) stays in the meta but
    # is no longer a gate -- it reports ~1.0 for a flipped notch that ploughs through.
    if IMPL_MODE and ovf < GATE_IMPL_OVERFLOW:
        log(f"REJECT seed={a.seed} [{built['sub']}] misaligned cross-section still "
            f"clears the opening (overflow {ovf:.3f} < {GATE_IMPL_OVERFLOW}, "
            f"fit {fit:.3f}) -- no impenetrability violation")
        return 0
    if (not IMPL_MODE) and ovf > GATE_PLAUS_OVERFLOW:
        log(f"REJECT seed={a.seed} [{built['sub']}] aligned cross-section overlaps the "
            f"wall (overflow {ovf:.3f} > {GATE_PLAUS_OVERFLOW}) -- the plausible clip "
            f"would clip too")
        return 0
    if built["sub"] == "orientation" and IMPL_MODE and fit < GATE_IMPL_FIT:
        log(f"REJECT seed={a.seed} cross-section would have FIT the slot "
            f"(fit {fit:.3f} < {GATE_IMPL_FIT}) -- no impenetrability violation")
        return 0
    if (not IMPL_MODE) and fit > GATE_PLAUS_FIT:
        log(f"REJECT seed={a.seed} aligned cross-section still does not fit "
            f"(fit {fit:.3f} > {GATE_PLAUS_FIT}) -- the plausible clip would clip too")
        return 0

    # camera must actually see the wall face and the object
    for c in list(cam.constraints):
        cam.constraints.remove(c)
    cam.animation_data_clear()
    bpy.ops.object.empty_add(type="PLAIN_AXES",
                             location=(0.0, 0.0, float(obj["pass_z"])))
    tgt = bpy.context.object
    tgt.name = "CAM_TARGET"
    tgt.hide_render = True
    con = cam.constraints.new("TRACK_TO")
    con.target = tgt
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    cam.data.lens = float(os.environ.get("SLOT_CAM_LENS", "38.0"))
    # three-quarter view: square-on hides the crossing, side-on hides the slot shape
    ang = math.radians(float(os.environ.get("SLOT_CAM_AZ", "38.0")))
    dist = float(os.environ.get("SLOT_CAM_DIST", "3.6"))
    cam.location = (math.sin(ang) * dist, -math.cos(ang) * dist,
                    float(obj["pass_z"]) + 0.45)
    bpy.context.view_layer.update()

    if a.sim_only:
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"SIM seed={a.seed} impl={IMPL_MODE} shape={meta['shape']} fit={fit:.3f}")
        return 0

    meta["gpu_devices"] = P.configure_render(scn, a.samples)
    for ob in bpy.data.objects:
        ob.pass_index = 0
    wall.pass_index = 1
    obj.pass_index = 2
    meta["mask_ids"] = {"1": {"obj_name": wall.name, "role": "wall"},
                        "2": {"obj_name": obj.name, "role": "object"}}

    idx_dir = os.path.join(sd, "_idx")
    node = _setup_index_output(scn, idx_dir)
    frames_dir = os.path.join(sd, "_frames")
    P.render_frames(scn, frames_dir)
    P.encode(frames_dir, os.path.join(sd, "video.mp4"))

    import numpy as np
    mi = _collect_index_masks(idx_dir, os.path.join(sd, "segmentation.npz"))
    if mi:
        meta["segmentation"] = mi
        if node is not None:
            node.mute = True
        shutil.rmtree(idx_dir, ignore_errors=True)
        seg = np.load(os.path.join(sd, "segmentation.npz"))["seg"]
        vis = int((seg[cf - 1] == 2).sum())
        meta["object_px_at_crossing"] = vis
        if vis < GATE_MIN_VIS_PX:
            log(f"REJECT seed={a.seed} object nearly invisible at the crossing "
                f"({vis} px < {GATE_MIN_VIS_PX}) -- nothing to see")
            shutil.rmtree(frames_dir, ignore_errors=True)
            return 0
    else:
        meta["segmentation"] = None
        meta["mask_ids"] = None
        meta["object_px_at_crossing"] = None
    shutil.rmtree(frames_dir, ignore_errors=True)

    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    log(f"OK seed={a.seed} impl={IMPL_MODE} shape={meta['shape']} "
        f"fit={fit:.3f} turns={meta['turns']} px={meta.get('object_px_at_crossing')}")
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
        frames.append(_np.rint(_np.flipud(px) * 255.0).astype(_np.uint8))
        bpy.data.images.remove(img)
    seg = _np.stack(frames, 0)
    _np.savez_compressed(npz_path, seg=seg)
    return {"path": os.path.basename(npz_path), "shape": list(seg.shape),
            "ids": sorted(int(x) for x in _np.unique(seg))}


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    sys.exit(main(argv))
