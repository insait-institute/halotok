"""Brick balance: a block placed past the edge has to fall.

A small brick structure is settled by the solver. One more brick is lowered into place,
overhanging the edge far enough that its centre of mass is beyond the support. The
plausible clip hands it to the rigid-body solver and it topples. The implausible clip
places it identically and it simply stays there.

WHY THIS CATEGORY IS THE STRONGEST IN THE SET. Every other one keyframes what the
plausible branch does -- the turntable's rotation, the box's lift, the slot crossing, the
ramp loop -- so "plausible" is asserted by construction. Here the plausible branch is
SIMULATED: the brick is given to the solver and whatever happens is correct physics by
definition. The violation is exactly "the solver never took over", so nothing about the
plausible outcome is claimed, only computed.

    plausible    released to the solver -> it falls
    implausible  identical placement, never released -> it holds an impossible pose

THE INSTABILITY IS CONSTRUCTED, NOT MEASURED. Rather than compute a support polygon and
hope, the brick is placed with a sampled fraction of its length past the supporting edge.
Above 0.5 the centre of mass is beyond the support, so toppling follows from geometry.
The gate then checks the OUTCOME: the plausible branch must actually move, and the
implausible one must actually not. That is the check that has caught silent no-ops in
every category here, and it matters doubly with a solver in the loop -- friction and a
marginal overhang can leave a brick standing that "should" have fallen.

Stacked rigid bodies are the classic instability case, so substeps are high: the ramp
category needed 220/300 before its energy figures meant anything, and a tower is worse.

    blender -b --python brick_pairgen.py -- --seed 1 --out DIR [--samples 40]
"""
import argparse
import json
import math
import os
import shutil
import sys

import bpy
from mathutils import Vector, Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairgen as P  # noqa: E402

NFRAMES = P.NFRAMES
FPS = P.FPS
IMPL_MODE = os.environ.get("IMPL_MODE", "0") == "1"

BRICK_L = float(os.environ.get("BRICK_L", "0.26"))
BRICK_W = float(os.environ.get("BRICK_W", "0.13"))
BRICK_H = float(os.environ.get("BRICK_H", "0.085"))
# The T: a stem standing on end, and a hat laid across it. The stem's footprint is
# what the combined centre of mass has to stay inside, so it is deliberately narrow --
# that is what makes an off-centre load tip the whole assembly rather than just slide.
# Taller stem and longer hat so the structure reads as a T. Both reduce stability,
# which is why DAMPING below is not optional.
STEM_H = float(os.environ.get("BRICK_STEM_H", "0.42"))
STEM_W = float(os.environ.get("BRICK_STEM_W", "0.16"))
# Damping bleeds the energy that thin box-on-box contacts inject during a topple --
# the cause of hat displacements from 2.7 m to 204 m. It also stops the placed brick
# skating off instead of levering the hat over, which is why two accepted clips showed
# a 3-degree slide rather than a fall.
DAMP_LIN = float(os.environ.get("BRICK_DAMP_LIN", "0.35"))
DAMP_ANG = float(os.environ.get("BRICK_DAMP_ANG", "0.55"))
# Which structure. "tee" expects a fall, "table" expects stability, so the pair
# semantics invert between them and motion stops predicting the label.
# tee_on_table is deliberately NOT here: the raised tee sheds its hat with no load on it,
# which invalidates both branches. Still buildable via BRICK_STRUCT for another attempt.
STRUCTS = tuple(os.environ.get(
    "BRICK_STRUCTS", "tee,table,double_table").split(","))
# Which family a structure belongs to. FALL_LIKE expects the plausible clip to come
# down; the rest expect it to hold. Membership drives the gate, the placement and the
# topple, so a new structure only has to declare which of the two it is.
FALL_LIKE = frozenset(("tee", "tee_on_table"))
TABLE_LIKE = frozenset(("table", "double_table"))
# The placed block, relative to a base brick. Larger so it is visibly a load worth
# worrying about rather than another brick of the same size.
PLACED_SCALE = float(os.environ.get("BRICK_PLACED_SCALE", "2.0"))
# Table geometry: a wide top on two uprights, well inside the top edges.
TABLE_TOP_LEN = float(os.environ.get("BRICK_TABLE_TOP", "0.86"))
TABLE_LEG_H = float(os.environ.get("BRICK_TABLE_LEG_H", "0.34"))
TABLE_LEG_GAP = float(os.environ.get("BRICK_TABLE_LEG_GAP", "0.46"))
# Friction the legs get in the IMPLAUSIBLE table branch: near zero, so they splay and
# the table comes down under its own weight. Invisible to a viewer, fully simulated.
COLLAPSE_FRICTION = float(os.environ.get("BRICK_COLLAPSE_FRICTION", "0.02"))
# Legs lean outward by this much, identically in BOTH branches. Without a lateral
# component the load runs straight down the legs and friction has nothing to act on --
# measured 0.0000 m of motion even at friction 0.02. With the lean, friction alone
# decides between standing and splaying.
# Legs vertical now. The lean existed only so near-zero friction could splay them; the
# bench topple is keyframed instead, and a tilted box rests on an edge, which is what
# diverged the plausible branch by hundreds of metres.
LEG_LEAN_DEG = float(os.environ.get("BRICK_LEG_LEAN_DEG", "0.0"))
# How far the bench rotates when it goes over, and over which frames.
# Past 90 so the bench actually lands on its side; 78 left it balanced on edge.
TOPPLE_DEG = float(os.environ.get("BRICK_TOPPLE_DEG", "96.0"))
# The block is released at frame 30. The bench must be standing until then and go
# over afterwards -- that ordering IS the violation being shown.
TOPPLE_A = int(os.environ.get("BRICK_TOPPLE_A", "40"))
TOPPLE_B = int(os.environ.get("BRICK_TOPPLE_B", "70"))
# The bench sweeps a wide arc as it goes over; the tee barely moves, so only the
# table structure needs the extra room.
TABLE_CAM_PULLBACK = float(os.environ.get("BRICK_TABLE_CAM_PULLBACK", "1.45"))
# A displacement this large is the solver diverging, not the structure tipping.
# 294 m and 54 m were both measured before this existed, and a "did it move" gate
# scores a blow-up as a flawless success.
EXPLODE_M = float(os.environ.get("BRICK_EXPLODE_M", "1.5"))
# For keyframed motion. A bench going over travels about 0.7 m and a two-tier stack about
# 1.1 m, so this is a sanity bound on the parenting, not a physics bound.
EXPLODE_KEYFRAMED_M = float(os.environ.get("BRICK_EXPLODE_KEYFRAMED_M", "4.0"))
# The placed brick rests just ABOVE the hat, never touching it while kinematic: a
# kinematic body has infinite mass, and a hair of overlap ejects the hat at absurd
# velocity (5 m and 278 m were both measured).
PLACE_GAP = float(os.environ.get("BRICK_PLACE_GAP", "0.004"))
HAT_LEN = float(os.environ.get("BRICK_HAT_LEN", "0.92"))
# Where along the hat the third block lands, as a fraction of the hat's half-length.
# Beyond ~0.45 the combined CoM leaves the stem footprint and the structure tips.
OFF_LO = float(os.environ.get("BRICK_OFF_LO", "0.62"))
OFF_HI = float(os.environ.get("BRICK_OFF_HI", "0.92"))
# A centred placement, for the stable variant.
CENTRE_MAX = float(os.environ.get("BRICK_CENTRE_MAX", "0.12"))
# EDGE placement, in units of the top surface half-span measured from its centre.
# 1.0 puts the block centre exactly over the lip; past that its centre of mass is
# unsupported and it must rotate off. Kept close to 1.0 so part of the block still
# rests on the surface -- it topples off rather than dropping through thin air.
EDGE_LO = float(os.environ.get("BRICK_EDGE_LO", "0.35"))
EDGE_HI = float(os.environ.get("BRICK_EDGE_HI", "0.75"))
# How often a scene uses edge placement instead of the structure-stability setup.
EDGE_PROB = float(os.environ.get("BRICK_EDGE_PROB", "0.5"))
# BRICK_STABLE=1 places it centred (stable) instead of out at the end.
STABLE_MODE = os.environ.get("BRICK_STABLE", "0") == "1"

# Fraction of the new brick's length hanging past the supporting edge. Above 0.5 the
# centre of mass is beyond the support. Sampled well above it: at 0.52-0.58 friction and
# a wide contact patch can hold a brick that should tip, which produces a plausible clip
# where nothing happens and the pair says nothing.
OVER_LO = float(os.environ.get("BRICK_OVER_LO", "0.64"))
OVER_HI = float(os.environ.get("BRICK_OVER_HI", "0.82"))

F_DESCEND_A = int(os.environ.get("BRICK_F_A", "10"))
F_RELEASE = int(os.environ.get("BRICK_F_REL", "30"))

# How high above the placement the brick starts. 0.42 put it outside the frame at
# frame 1 (measured 0 px), so the placing action began off-screen.
HOVER = float(os.environ.get("BRICK_HOVER", "0.24"))
# The new brick must be on screen from the start, or the clip does not show it
# being placed -- which is the whole setup.
GATE_MIN_BRICK_PX_F1 = int(os.environ.get("GATE_MIN_BRICK_PX_F1", "250"))
SUBSTEPS = int(os.environ.get("BRICK_SUBSTEPS", "220"))
SOLVER_ITERS = int(os.environ.get("BRICK_SOLVER_ITERS", "300"))

# Outcome gates, measured after the bake.
GATE_PLAUS_FALL_M = float(os.environ.get("GATE_PLAUS_FALL_M", "0.055"))
GATE_PLAUS_TILT_DEG = float(os.environ.get("GATE_PLAUS_TILT_DEG", "16.0"))
GATE_IMPL_STILL_M = float(os.environ.get("GATE_IMPL_STILL_M", "0.010"))
TONES = [(0.72, 0.34, 0.22), (0.78, 0.62, 0.42), (0.46, 0.44, 0.42),
         (0.62, 0.28, 0.24), (0.36, 0.42, 0.50)]


def log(msg):
    print(f"[brick] {msg}", flush=True)


def make_brick(name, tone, loc, scale=1.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    ob = bpy.context.object
    ob.name = name
    ob.scale = (BRICK_L * scale, BRICK_W * scale, BRICK_H * scale)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    P.assign(ob, P.simple_material(f"{name}Mat", tone, roughness=0.72))
    return ob


def _make_tier(rng, z0, top_len, leg_h, tag):
    """One table: two uprights on a slab, built from z0 up. Returns (parts, top_z).

    Drawn from rng in a fixed order with no branch conditionals, so both halves of a pair
    build the identical tier -- the implausible clip differs only in what happens later.
    """
    parts = []
    for sgn in (-1.0, 1.0):
        bpy.ops.mesh.primitive_cube_add(
            size=1.0, location=(sgn * TABLE_LEG_GAP * 0.5, 0.0, z0 + leg_h * 0.5))
        lg = bpy.context.object
        # Tagged per tier: two tiers of "leg_L" would collide and Blender would silently
        # rename one to leg_L.001, which the pivot lookup and the id map both read.
        lg.name = "leg_%s%d" % ("L" if sgn < 0 else "R", tag)
        lg.scale = (BRICK_W, BRICK_W * 1.4, leg_h)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        P.assign(lg, P.simple_material("LegMat%d" % tag, rng.choice(TONES), roughness=0.72))
        P.add_rb(lg, "ACTIVE", "BOX", mass=2.0,
                 friction=rng.uniform(0.80, 0.95), restitution=0.02)
        lg.rigid_body.linear_damping = DAMP_LIN
        lg.rigid_body.angular_damping = DAMP_ANG
        parts.append(lg)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=(0.0, 0.0, z0 + leg_h + BRICK_H * 0.5))
    top = bpy.context.object
    top.name = "top%d" % tag
    top.scale = (top_len, BRICK_W * 1.6, BRICK_H)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    P.assign(top, P.simple_material("TopMat%d" % tag, rng.choice(TONES), roughness=0.72))
    P.add_rb(top, "ACTIVE", "BOX", mass=1.1,
             friction=rng.uniform(0.80, 0.95), restitution=0.02)
    top.rigid_body.linear_damping = DAMP_LIN
    top.rigid_body.angular_damping = DAMP_ANG
    parts.append(top)
    return parts, z0 + leg_h + BRICK_H


def build(seed, impl):
    import random
    rng = random.Random(seed * 5779 + 41)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.frame_start, scn.frame_end = 1, NFRAMES
    scn.render.fps = FPS

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_indoor(rng, lib)
    cam, cam_info = P.build_camera(rng, scn, env)

    if scn.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    rbw = scn.rigidbody_world
    if rbw.collection is None:
        rbw.collection = bpy.data.collections.new("RigidBodyWorld")
    rbw.substeps_per_frame = SUBSTEPS
    rbw.solver_iterations = SOLVER_ITERS
    rbw.point_cache.frame_start = 1
    rbw.point_cache.frame_end = NFRAMES

    struct = os.environ.get("BRICK_STRUCT") or rng.choice(STRUCTS)
    # Drawn unconditionally and before the branch, so both halves of a pair build the
    # same scene and the rng does not fork between them.
    _edge_roll = rng.random()
    placement = os.environ.get("BRICK_PLACEMENT") or (
        "edge" if _edge_roll < EDGE_PROB else "structure")
    # ---- the T: stem upright on the floor, hat laid across its top ----
    # stem: a brick stood on end, so its FOOTPRINT is small
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, STEM_H * 0.5))
    stem = bpy.context.object
    stem.name = "stem"
    # A proper stem: taller than wide, so the T is recognisable. Narrower than before,
    # which costs stability -- paid for with damping and a heavier base rather than by
    # flattening the shape back out.
    stem.scale = (STEM_W, BRICK_W, STEM_H)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    P.assign(stem, P.simple_material("StemMat", rng.choice(TONES), roughness=0.72))
    P.add_rb(stem, "ACTIVE", "BOX", mass=5.0,
             friction=rng.uniform(0.80, 0.95), restitution=0.02)
    stem.rigid_body.linear_damping = DAMP_LIN
    stem.rigid_body.angular_damping = DAMP_ANG

    # hat: laid across the stem, centred, so the balanced T is the resting state
    bpy.ops.mesh.primitive_cube_add(size=1.0,
                                    location=(0.0, 0.0, STEM_H + BRICK_H * 0.5))
    hat = bpy.context.object
    hat.name = "hat"
    hat.scale = (HAT_LEN, BRICK_W * 1.15, BRICK_H)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    P.assign(hat, P.simple_material("HatMat", rng.choice(TONES), roughness=0.72))
    P.add_rb(hat, "ACTIVE", "BOX", mass=0.55,
             friction=rng.uniform(0.80, 0.95), restitution=0.02)
    hat.rigid_body.linear_damping = DAMP_LIN
    hat.rigid_body.angular_damping = DAMP_ANG

    if struct in TABLE_LIKE:
        # A table: wide top on two uprights set well inside its edges. Stable, and the
        # supported region between the legs is visible, so a centred load is obviously
        # fine. double_table stacks a second, slightly smaller tier on the first.
        bpy.data.objects.remove(stem, do_unlink=True)
        bpy.data.objects.remove(hat, do_unlink=True)
        base, z0 = [], 0.0
        tiers = 2 if struct == "double_table" else 1
        for _t in range(tiers):
            # Upper tier a little smaller, so the stack reads as deliberate rather than
            # as one table clipping through another.
            parts, z0 = _make_tier(rng, z0,
                                   TABLE_TOP_LEN * (1.0 - 0.14 * _t),
                                   TABLE_LEG_H * (1.0 - 0.22 * _t), _t)
            base += parts
        # Freeze in BOTH branches. The bench is the same object either way -- the
        # implausible clip differs only in going over AFTER the block lands, and that
        # topple is keyframed below, once presettle can no longer disturb it.
        for _ob in base:
            if _ob.rigid_body is not None:
                _ob.rigid_body.kinematic = True
    elif struct == "tee_on_table":
        # The same T, stood on a table. Only the hat stays dynamic: the pedestal and the
        # stem are frozen, so a taller stack cannot drift apart under solver noise before
        # the block lands, and the fall that does happen is the one the block caused.
        parts, z0 = _make_tier(rng, 0.0, TABLE_TOP_LEN, TABLE_LEG_H, 0)
        for _ob in (stem, hat):
            # Small clearance: presettle then lowers the tee into contact, rather than the
            # solver resolving a face-to-face penetration by shoving the stem upward.
            _ob.location.z += z0 + PLACE_GAP
        bpy.context.view_layer.update()
        # Pedestal only. Freezing the stem too made the hat fall off unloaded: the plain
        # tee balances a long hat on a narrow ACTIVE stem, and that contact is what lets
        # it settle. Against a kinematic stem the same contact pushes the hat off.
        for _ob in parts:
            if _ob.rigid_body is not None:
                _ob.rigid_body.kinematic = True
        base = parts + [stem, hat]
    else:
        base = [stem, hat]
    if placement == "edge":
        # Only the block may move. A block toppling off the lip can also tip a live
        # structure, and a clip showing both failures cannot be scored for either.
        for _ob in base:
            if _ob.rigid_body is not None:
                _ob.rigid_body.kinematic = True
    bpy.context.view_layer.update()
    kept = P.presettle(scn, base)
    base = [o for o in base if o.name in {k.name for k in kept}] or base
    bpy.context.view_layer.update()
    if len(base) < 2:
        return None, "the T did not survive presettle"

    if struct in TABLE_LIKE and impl and placement != "edge":
        # NOT for edge placement. There the violation is the block staying cantilevered on
        # the lip; toppling the bench as well would put two violations in one clip and the
        # gate could not attribute either.
        # Topple the INTACT bench, and only now. presettle writes each object's settled
        # WORLD transform back into o.location, which is parent-relative once parented --
        # so parenting before it ran scattered the bench and opened the clip mid-collapse.
        # Here presettle is done and cannot touch this. The bodies stay kinematic rather
        # than being removed, so the bench still collides and carries the block over.
        _legs = [o for o in base if o.name.startswith("leg_")] or base
        _pivot_x = max(o.matrix_world.translation.x for o in _legs) + BRICK_W * 0.5
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=(_pivot_x, 0.0, 0.0))
        _piv = bpy.context.object
        _piv.name = "TOPPLE_PIVOT"
        _piv.hide_render = True
        # Explicit REST inverse. Reading _piv.matrix_world here samples its rotation
        # fcurve at the current frame, which presettle left at PRESETTLE_FRAMES, not 1.
        _rest_inv = Matrix.Translation((-_pivot_x, 0.0, 0.0))
        for _ob in base:
            _ob.parent = _piv
            _ob.matrix_parent_inverse = _rest_inv
        _piv.rotation_mode = "XYZ"
        # Accelerating, then a contact. Even spacing gave a constant-speed rotation
        # that does not read as falling; the last two keys are the bench settling
        # against the floor rather than stopping dead at full angle.
        _span = TOPPLE_B - TOPPLE_A
        _full = math.radians(TOPPLE_DEG)
        for _f, _r in ((1, 0.0),
                       (TOPPLE_A, 0.0),
                       (TOPPLE_A + int(_span * 0.35), _full * 0.10),
                       (TOPPLE_A + int(_span * 0.65), _full * 0.42),
                       (TOPPLE_B, _full),
                       (TOPPLE_B + 5, _full * 0.965),
                       (NFRAMES, _full * 0.965)):
            _piv.rotation_euler[1] = _r
            _piv.keyframe_insert("rotation_euler", index=1, frame=min(_f, NFRAMES))
        # Back to the rest pose: the placement maths below reads matrix_world off the
        # bench, and must see it standing rather than part-way through the topple.
        scn.frame_set(1)
        bpy.context.view_layer.update()

    # ---- where on the hat the third block lands ----
    # Centred, the load runs straight down the stem and nothing moves. Out at the end,
    # the combined centre of mass leaves the stem footprint and the whole T tips. The
    # offset is CONSTRUCTED rather than measured, so which case this is, is known before
    # the sim -- and the gate then checks what physics actually did.
    top = max(base, key=lambda o: o.matrix_world.translation.z)   # the hat
    tl = top.matrix_world.translation
    side = 1.0 if rng.random() < 0.5 else -1.0
    span = TABLE_TOP_LEN if struct in TABLE_LIKE else HAT_LEN
    # Every draw happens on both branches; only the selection differs, and it is the same
    # selection on both because placement was decided from the shared rng above.
    _centre_frac = rng.uniform(0.0, CENTRE_MAX)
    _off_frac = rng.uniform(OFF_LO, OFF_HI)
    _edge_frac = rng.uniform(EDGE_LO, EDGE_HI)
    if placement == "edge":
        # Off the REAL surface, not a nominal span. See module notes: the constant span
        # overshot on double_table and undershot on table by less than the contact margin.
        _corners = [top.matrix_world @ Vector(c[:]) for c in top.bound_box]
        _edge_x = max(c.x for c in _corners) if side > 0 else min(c.x for c in _corners)
        # Overhang in units of the block's own half-length, so it means the same thing
        # whatever the top is. _edge_frac in [0.35, 0.75]: above 0 the centre of mass is
        # past the lip and it must tip; below 1 part of the block still rests on the
        # surface, so it rotates off rather than dropping through thin air.
        _blk_half = BRICK_L * PLACED_SCALE * 0.5
        frac = _edge_frac
        over = _edge_frac
        new_x = _edge_x + side * _blk_half * _edge_frac
        place = Vector((new_x, tl.y, tl.z + BRICK_H * 0.5
                        + BRICK_H * PLACED_SCALE * 0.5 + PLACE_GAP))
    elif struct in TABLE_LIKE:
        # dead centre, between the legs: the load is properly supported
        frac = _centre_frac
    else:
        frac = _off_frac
    if placement != "edge":
        over = frac
        new_x = tl.x + side * frac * (span * 0.5)
        place = Vector((new_x, tl.y, tl.z + BRICK_H * 0.5
                        + BRICK_H * PLACED_SCALE * 0.5 + PLACE_GAP))

    brick = make_brick("NEW_BRICK", rng.choice(TONES),
                       (place.x, place.y, place.z + HOVER), scale=PLACED_SCALE)
    # The implausible branch keeps the brick OUT of the solver entirely. As a kinematic
    # body it would be an infinite-mass obstacle that shoves the hat around; absent, the
    # structure is left to stand on its own, which is exactly the claim being made.
    # Edge placement inverts what this condition is for. There the block is the subject
    # of the clip: it must be simulated on the plausible branch so it can topple off, and
    # out of the solver on the implausible one so it can hang there. The structure-
    # stability rules below are about keeping the block from disturbing the STRUCTURE,
    # which is a different concern and does not apply when the structure is frozen anyway.
    if placement == "edge":
        _drop_rb = bool(impl)
    else:
        _drop_rb = (impl and struct == "tee") or ((not impl) and struct == "table")
    if _drop_rb:
        # The T holds an off-centre load: the brick leaves the solver entirely, so it
        # cannot shove the hat around as an infinite-mass obstacle.
        P.add_rb(brick, "ACTIVE", "BOX", mass=0.6, friction=0.82, restitution=0.02)
        bpy.context.view_layer.objects.active = brick
        try:
            bpy.ops.rigidbody.object_remove()
        except Exception:
            pass
    else:
        P.add_rb(brick, "ACTIVE", "BOX", mass=0.9, friction=0.82, restitution=0.02)
        brick.rigid_body.linear_damping = DAMP_LIN
        brick.rigid_body.angular_damping = DAMP_ANG
        brick.rigid_body.kinematic = True

    # descend into place while kinematic (animation drives it), then hand to the solver
    for f, z in ((1, place.z + HOVER), (F_DESCEND_A, place.z + HOVER),
                 (F_RELEASE, place.z)):
        brick.location = (place.x, place.y, z)
        brick.keyframe_insert("location", frame=f)
    # kinematic is keyframable: True until release, then the solver owns it. The
    # implausible branch simply never flips it, so the brick holds the placed pose.
    if brick.rigid_body is not None:
        brick.rigid_body.kinematic = True
        brick.keyframe_insert('rigid_body.kinematic', frame=F_RELEASE - 1)
        brick.rigid_body.kinematic = False           # solver owns it from here
        brick.keyframe_insert('rigid_body.kinematic', frame=F_RELEASE)
        brick.keyframe_insert('rigid_body.kinematic', frame=NFRAMES)
    ad = brick.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            for kp in fc.keyframe_points:
                if "kinematic" in fc.data_path:
                    kp.interpolation = "CONSTANT"

    if struct in TABLE_LIKE and impl and placement != "edge":
        _piv = bpy.data.objects.get("TOPPLE_PIVOT")
        if _piv is not None:
            brick.parent = _piv
            brick.matrix_parent_inverse = Matrix.Translation(
                (-_piv.location.x, -_piv.location.y, -_piv.location.z))

    info = {"scenario": "brick_balance_tee", "seed": seed, "impl": impl,
            "n_base": len(base), "offset_frac": round(over, 4),
            "overhang_frac": round(over, 4),   # legacy key, same value
            "structure": struct,
            "placement": placement,
            "expected": ("block_falls_off" if placement == "edge"
                         else ("fall" if struct in FALL_LIKE else "stay")),
            "placed_scale": PLACED_SCALE,
            "stable_placement": STABLE_MODE,
            "stem_h": STEM_H, "hat_len": HAT_LEN,
            "released": (not impl), "release_frame": F_RELEASE,
            "place_xyz": [round(v, 4) for v in place], "hover": HOVER,
            "camera": cam_info}
    # aim above the top brick, halfway to where the new brick starts, so the structure
    # AND the incoming brick are both in shot from frame 1
    aim = Vector((tl.x + (place.x - tl.x) * 0.5, tl.y, tl.z + HOVER * 0.55))
    return {"scn": scn, "cam": cam, "base": base, "brick": brick, "rng": rng,
            "place": place, "aim": aim, "info": info}, None


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--sim-only", action="store_true")
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"brick_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)
    built, err = build(a.seed, IMPL_MODE)
    if built is None:
        log(f"BUILD FAIL seed={a.seed}: {err}")
        return 2
    scn, cam, brick = built["scn"], built["cam"], built["brick"]
    meta = dict(built["info"])
    meta.update({"frames": NFRAMES, "fps": FPS,
                 "video_resolution": [P.RES_X, P.RES_Y]})

    # side-on-ish view: the overhang is the evidence, and it only reads in profile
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
    # built["rng"], not a fresh generator: both branches share the seed and draw
    # order, so the camera path is identical between them. A differing camera would
    # leak the label as surely as differing motion would.
    _rng = built["rng"]
    cam.data.lens = float(os.environ.get("BRICK_CAM_LENS", "45.0")) * _rng.uniform(0.9, 1.1)
    aim = built["aim"]
    # Varied per seed, and moving: a fixed viewpoint made every clip in the category look
    # like the same shot. Both branches share the seed, so the path is identical between
    # them -- a differing camera would itself leak the label.
    az0 = math.radians(_rng.uniform(-34.0, 34.0))
    sweep = math.radians(_rng.uniform(6.0, 15.0)) * (1.0 if _rng.random() < 0.5 else -1.0)
    dist = _rng.uniform(1.70, 2.35)
    if meta.get("structure") in TABLE_LIKE:
        # The bench sweeps a wide arc going over and left the frame at this distance.
        # Applied in BOTH branches -- a branch-dependent camera would leak the label.
        dist *= TABLE_CAM_PULLBACK
    hgt = aim.z + _rng.uniform(0.16, 0.52)
    for f, frac in ((1, 0.0), (NFRAMES, 1.0)):
        # NOT `a`: that is the argparse namespace, and shadowing it broke every later
        # a.seed reference.
        _az = az0 + sweep * frac
        cam.location = (aim.x + math.sin(_az) * dist, aim.y - math.cos(_az) * dist, hgt)
        cam.keyframe_insert("location", frame=f)
    if cam.animation_data and cam.animation_data.action:
        for fc in cam.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
    meta["camera_az_deg"] = round(math.degrees(az0), 2)
    meta["camera_sweep_deg"] = round(math.degrees(sweep), 2)
    meta["camera_dist"] = round(dist, 3)
    bpy.context.view_layer.update()

    P.bake(scn)

    # ---- outcome, measured from the bake rather than assumed ----
    # The claim is that the STRUCTURE tips, so the hat is what to watch. A block that
    # slides off a stationary hat is a different (and much weaker) event.
    hat = max(built["base"], key=lambda o: o.matrix_world.translation.z)
    scn.frame_set(F_RELEASE)
    bpy.context.view_layer.update()
    p0 = brick.matrix_world.translation.copy()
    q0 = brick.matrix_world.to_quaternion()
    h0 = hat.matrix_world.translation.copy()
    hq0 = hat.matrix_world.to_quaternion()
    scn.frame_set(NFRAMES)
    bpy.context.view_layer.update()
    p1 = brick.matrix_world.translation.copy()
    q1 = brick.matrix_world.to_quaternion()
    h1 = hat.matrix_world.translation.copy()
    hq1 = hat.matrix_world.to_quaternion()
    moved = (p1 - p0).length
    tilt = math.degrees(q0.rotation_difference(q1).angle)
    hat_moved = (h1 - h0).length
    hat_tilt = math.degrees(hq0.rotation_difference(hq1).angle)
    meta["brick_moved_m"] = round(moved, 5)
    meta["brick_tilt_deg"] = round(tilt, 3)
    meta["hat_moved_m"] = round(hat_moved, 5)
    meta["hat_tilt_deg"] = round(hat_tilt, 3)

    log(f"seed={a.seed} impl={IMPL_MODE} offset={meta['offset_frac']} "
        f"stable={STABLE_MODE} brick_moved={moved:.4f} hat_moved={hat_moved:.4f} "
        f"hat_tilt={hat_tilt:.1f}")

    # The stay-family implausible branch is keyframed about a pivot, not simulated, so a
    # solver-divergence bound does not apply to it -- a taller stack simply sweeps a wider
    # arc. Keep a loose sanity bound there: it is what caught the 128 m parenting bug.
    _keyframed = (meta.get("structure") in TABLE_LIKE) and bool(IMPL_MODE)
    _bound = EXPLODE_KEYFRAMED_M if _keyframed else EXPLODE_M
    if max(moved, hat_moved) > _bound:
        log(f"REJECT seed={a.seed} "
            f"{'the keyframed topple went somewhere impossible' if _keyframed else 'solver diverged'}"
            f" (brick {moved:.1f} m, hat {hat_moved:.1f} m > {_bound})")
        return 0

    # Each structure carries its own expectation, and the branches invert between them.
    # A table that correctly stands still was previously rejected for "not tipping".
    _struct = meta.get("structure", "tee")
    _placement = meta.get("placement", "structure")

    if _placement == "edge":
        # Different claim, so a different measurement. These scenes assert the BLOCK came
        # off while the structure stood. Checking hat movement would score the wrong
        # object, and a run where the structure ALSO collapsed has to fail rather than
        # pass on the block having moved -- that clip shows two failures at once.
        if not IMPL_MODE:
            if moved < GATE_PLAUS_FALL_M and tilt < GATE_PLAUS_TILT_DEG:
                log(f"REJECT seed={a.seed} [{_struct}/edge] the block stayed on the lip "
                    f"(moved {moved:.4f} m, tilt {tilt:.1f} deg) -- both branches would "
                    f"show the same outcome")
                return 0
            if hat_moved > GATE_IMPL_STILL_M:
                log(f"REJECT seed={a.seed} [{_struct}/edge] the structure moved too "
                    f"(hat {hat_moved:.4f} > {GATE_IMPL_STILL_M}) -- does not isolate "
                    f"the block")
                return 0
        else:
            if moved > GATE_IMPL_STILL_M or hat_moved > GATE_IMPL_STILL_M:
                log(f"REJECT seed={a.seed} [{_struct}/edge] nothing was supposed to move "
                    f"(brick {moved:.4f}, hat {hat_moved:.4f} > {GATE_IMPL_STILL_M})")
                return 0
    else:
        _should_move = (_struct in FALL_LIKE) != bool(IMPL_MODE)
        if _should_move:
            if hat_moved < GATE_PLAUS_FALL_M and hat_tilt < GATE_PLAUS_TILT_DEG:
                log(f"REJECT seed={a.seed} [{_struct}] the structure did not come down "
                    f"(hat moved {hat_moved:.4f} m, tilt {hat_tilt:.1f} deg) -- both "
                    f"branches would show the same outcome")
                return 0
        else:
            if moved > GATE_IMPL_STILL_M or hat_moved > GATE_IMPL_STILL_M:
                log(f"REJECT seed={a.seed} [{_struct}] the structure was supposed to hold "
                    f"but drifted (brick {moved:.4f}, hat {hat_moved:.4f} > "
                    f"{GATE_IMPL_STILL_M})")
                return 0

    if a.sim_only:
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        return 0

    meta["gpu_devices"] = P.configure_render(scn, a.samples)
    for ob in bpy.data.objects:
        ob.pass_index = 0
    ids = {}
    brick.pass_index = 1
    ids["1"] = {"obj_name": brick.name, "role": "new_brick"}
    for i, ob in enumerate(built["base"]):
        ob.pass_index = 2 + i
        ids[str(2 + i)] = {"obj_name": ob.name, "role": f"base_{i}"}
    meta["mask_ids"] = ids

    idx_dir = os.path.join(sd, "_idx")
    node = _setup_index_output(scn, idx_dir)
    frames_dir = os.path.join(sd, "_frames")
    P.render_frames(scn, frames_dir)
    P.encode(frames_dir, os.path.join(sd, "video.mp4"))
    mi = _collect_index_masks(idx_dir, os.path.join(sd, "segmentation.npz"))
    if mi:
        meta["segmentation"] = mi
        if node is not None:
            node.mute = True
        shutil.rmtree(idx_dir, ignore_errors=True)
    else:
        meta["segmentation"] = None
        meta["mask_ids"] = None
    shutil.rmtree(frames_dir, ignore_errors=True)

    # Read the RENDER, not the intent: is the brick actually on screen when the clip
    # opens? The first two scenes measured 0 px at frame 1 while every numeric gate
    # passed, because those gates only ever saw my own constants.
    if mi:
        import numpy as _np
        _seg = _np.load(os.path.join(sd, "segmentation.npz"))["seg"]
        _px1 = int((_seg[0] == 1).sum())
        meta["brick_px_frame1"] = _px1
        if _px1 < GATE_MIN_BRICK_PX_F1:
            log(f"REJECT seed={a.seed} the new brick is not on screen at frame 1 "
                f"({_px1} px < {GATE_MIN_BRICK_PX_F1}) -- the placing action starts "
                f"off-frame")
            return 0

    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    log(f"OK seed={a.seed} impl={IMPL_MODE} overhang={meta['overhang_frac']} "
        f"moved={moved:.4f} tilt={tilt:.1f}")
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
