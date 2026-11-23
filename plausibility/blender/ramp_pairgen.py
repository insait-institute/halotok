"""Conservation of energy: a ball released into a U-shaped ramp.

A ball let go at height h on one side rolls through the trough and up the far side. It
can never exceed h, and with rolling resistance and drag it arrives measurably lower.
The implausible clip has it climb HIGHER than it started, which no passive system does.

Why this category is worth having: the violation is a single scalar the whole clip is
about. Cloth asks "is that the same shape under the sheet", pour asks "is that the same
quantity", and both needed several metrics before one of them measured the right thing.
Here the question is h_far / h_release, it is visible in the frame, and there is no
plausible reading in which a ball climbs higher than it was dropped from.

    plausible    h_far / h_release   0.55 - 0.90     energy lost to rolling and drag
    implausible  h_far / h_release   >= 1.12         energy from nowhere

HOW THE IMPLAUSIBLE HALF IS MADE. A passive rigid body cannot exceed its release height,
so the energy has to be injected -- and the injection has to be invisible. A WIND force
field along +X, keyframed on only while the ball is travelling toward the far wall, does
it: the ball is still integrated by the ordinary rigid-body solver, so the motion stays
smooth and natural, and the only thing wrong with it is the energy budget. Nothing about
the scene looks like it is being pushed.

The alternative -- baking the plausible motion and rescaling the trajectory -- is what
the shatter category needed, and it produces subtly wrong contact behaviour at the
turning point. Letting the solver do the work and lying about the forces is cleaner.

Both branches are built from the SAME seed and differ only in whether the field is
enabled, so the ramp, ball, camera, room and release point are identical.

    blender -b --python ramp_pairgen.py -- --seed 1 --out DIR [--samples 40]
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
# "perpetual": the ball keeps returning to the same height, swing after
# swing. "climb": the older single-overshoot version, driven by a wind
# field. Perpetual is the default because a single overshoot can be read as
# a steeper ramp, and three identical peaks cannot be read as anything.
IMPL_STYLE = os.environ.get("IMPL_STYLE", "perpetual")

# Ramp: z = CURVE_K * x^2, a parabolic trough. A parabola rather than a circular arc
# because its slope grows without a corner at the rim, so a ball that overshoots rolls
# back rather than launching off an edge -- the failure that would make the far-side
# height meaningless.
RAMP_HALF_W = float(os.environ.get("RAMP_HALF_W", "1.15"))   # x extent each side, m
RAMP_RISE = float(os.environ.get("RAMP_RISE", "0.62"))       # height at the rim, m
# Per-scene shape. RAMP_RISE/RAMP_HALF_W above stay the defaults and the centre of
# these ranges; the values actually used are drawn per seed and reassigned onto those
# globals before anything reads them. Rim slope 2*RISE/HALF_W spans ~41-54 deg.
RISE_LO = float(os.environ.get("RISE_LO", "0.54"))
RISE_HI = float(os.environ.get("RISE_HI", "0.72"))
HALF_W_LO = float(os.environ.get("HALF_W_LO", "1.05"))
HALF_W_HI = float(os.environ.get("HALF_W_HI", "1.25"))
# Asymmetry between the two walls, as a multiplier on the far side's half-width.
# 1.0 would restore the symmetric trough.
ASYM_LO = float(os.environ.get("ASYM_LO", "0.78"))
ASYM_HI = float(os.environ.get("ASYM_HI", "1.28"))
# Set per scene; module defaults here only so the functions below are importable.
RAMP_HALF_W_L = RAMP_HALF_W
RAMP_HALF_W_R = RAMP_HALF_W
RAMP_DEPTH = float(os.environ.get("RAMP_DEPTH", "0.42"))     # extent along y, m
RAMP_SEGS = int(os.environ.get("RAMP_SEGS", "480"))           # profile resolution

BALL_R = float(os.environ.get("BALL_R", "0.062"))

# Largest a prop may be. The trough is 2.3 m across and the category is about
# reading heights on it, so furniture that competes for the frame is furniture
# in the way.
PROP_MAX_DIM = float(os.environ.get("PROP_MAX_DIM", "0.22"))

# Release height as a fraction of the rim. Not at the very rim: a ball started exactly
# there sits on the steepest part and its first contact is a slide rather than a roll.
REL_FRAC_LO = float(os.environ.get("REL_FRAC_LO", "0.52"))
REL_FRAC_HI = float(os.environ.get("REL_FRAC_HI", "0.86"))

# Rolling resistance and drag. Blender's rigid body has no rolling-friction term, so the
# loss has to come from damping -- which is the honest model anyway: a real ball loses to
# deformation at the contact patch and to air, both roughly velocity-dependent.
DAMP_LIN_LO = float(os.environ.get("DAMP_LIN_LO", "0.045"))
DAMP_LIN_HI = float(os.environ.get("DAMP_LIN_HI", "0.095"))
DAMP_ANG_LO = float(os.environ.get("DAMP_ANG_LO", "0.11"))
DAMP_ANG_HI = float(os.environ.get("DAMP_ANG_HI", "0.21"))

# 9.0 within a 0.55 m sphere. Bracketed on seed 90001, whose plausible half is 0.816:
#     wind  8 / r 0.55  ratio 1.164  cross 0.868   ball stays on the ramp
#     wind 14 / r 0.55  ratio 1.423  cross 0.961   nearly at the rim
#     wind 22 / r 0.55  ratio 1.560  cross 3.941   launched off the end
#     wind 14 / r 0.85  ratio 1.547  cross 3.887   launched off the end
# The usable window is narrow and the radius matters more than the strength: widening
# the sphere to 0.85 m throws the ball off at a strength that is fine at 0.55 m,
# because the push then continues while the ball is already climbing.
WIND_STRENGTH = float(os.environ.get("WIND_STRENGTH", "13.0"))

GATE_PLAUS_LO = float(os.environ.get("GATE_PLAUS_LO", "0.55"))
GATE_PLAUS_HI = float(os.environ.get("GATE_PLAUS_HI", "0.90"))
# 1.15: the ball must end clearly ABOVE where it started, not marginally. Used by the
# "climb" style only.
GATE_IMPL_MIN = float(os.environ.get("GATE_IMPL_MIN", "1.15"))
# The peak SEQUENCE, which is what the perpetual style violates. A real ball measured
# 0.425, 0.373 and 0.315 m over three swings -- 0.74 of its first peak. The looped one
# holds 1.00. Two swings minimum, or "it keeps returning" is not a claim the clip makes.
GATE_MIN_SWINGS = int(os.environ.get("GATE_MIN_SWINGS", "3"))
GATE_PLAUS_DECAY_MAX = float(os.environ.get("GATE_PLAUS_DECAY_MAX", "0.90"))
GATE_IMPL_DECAY_MIN = float(os.environ.get("GATE_IMPL_DECAY_MIN", "0.97"))
# The ball has to actually get to the other side, or the ratio describes nothing.
GATE_MIN_CROSS = float(os.environ.get("GATE_MIN_CROSS", "0.25"))
# And it must NOT leave the ramp. Past the rim the ball is airborne and its peak height
# stops being a statement about the trough at all -- the energy ratio would then be
# measuring a projectile. The implausible branch is what pushes against this bound: at
# wind 22 the ball reaches 3.9 half-widths, which is off the end of the world.
GATE_MAX_CROSS = float(os.environ.get("GATE_MAX_CROSS", "0.97"))

MASK_BALL, MASK_RAMP = 1, 2


def log(msg):
    print(f"[ramp] {msg}", flush=True)


# Mesh thickness, and the height the whole profile is lifted by so the trough's
# UNDERSIDE rests on the floor rather than its surface. At zero the solid extended
# below z=0 and the floor plane cut through it, splitting the trough visibly in two.
RAMP_THICK = float(os.environ.get("RAMP_THICK", "0.05"))
RAMP_Z0 = RAMP_THICK + 0.004


def _k_for(x):
    """Curvature of the wall on x's side. Both walls are flat at x=0, so the two
    parabolas join smoothly however different their widths."""
    w = RAMP_HALF_W_L if x < 0 else RAMP_HALF_W_R
    return RAMP_RISE / (w * w)


def profile_z(x):
    """The trough's surface height at x, including the lift off the floor."""
    return _k_for(x) * x * x + RAMP_Z0


def x_for_height(h, side=-1.0):
    """Distance from the bottom at which a wall reaches height h.

    side < 0 is the release wall, side > 0 the far wall. Defaults to the release
    wall because that is what places the ball.
    """
    w = RAMP_HALF_W_L if side < 0 else RAMP_HALF_W_R
    k = RAMP_RISE / (w * w)
    return math.sqrt(max(0.0, h) / k)


def build_ramp(scn, rng):
    """A solid parabolic trough, built as a swept profile.

    Given a MESH collision shape so the ball rolls on the actual curve. A convex hull
    would fill the trough in and the ball would roll across the top of nothing.
    """
    verts, faces = [], []
    n = RAMP_SEGS
    thick = RAMP_THICK
    for i in range(n + 1):
        x = -RAMP_HALF_W_L + (RAMP_HALF_W_L + RAMP_HALF_W_R) * i / n
        z = profile_z(x)
        for y in (-RAMP_DEPTH * 0.5, RAMP_DEPTH * 0.5):
            verts.append((x, y, z))            # surface
        for y in (-RAMP_DEPTH * 0.5, RAMP_DEPTH * 0.5):
            verts.append((x, y, z - thick))    # underside
    for i in range(n):
        a = i * 4
        b = (i + 1) * 4
        faces.append((a, a + 1, b + 1, b))            # top
        faces.append((a + 2, b + 2, b + 3, a + 3))    # bottom
        faces.append((a, b, b + 2, a + 2))            # side -y
        faces.append((a + 1, a + 3, b + 3, b + 1))    # side +y
    faces.append((0, 2, 3, 1))
    faces.append((n * 4, n * 4 + 1, n * 4 + 3, n * 4 + 2))

    me = bpy.data.meshes.new("ramp")
    me.from_pydata(verts, [], faces)
    me.validate()
    me.update()
    ramp = bpy.data.objects.new("RAMP", me)
    scn.collection.objects.link(ramp)
    try:
        me.shade_smooth()
    except Exception:
        pass
    col = rng.choice([(0.16, 0.17, 0.20), (0.21, 0.18, 0.15), (0.14, 0.19, 0.18)])
    P.assign(ramp, P.simple_material("RampMat", col, roughness=0.55))
    P.add_rb(ramp, "PASSIVE", "MESH", friction=rng.uniform(0.55, 0.85), restitution=0.05)
    ramp["ramp_surface"] = 1
    ramp.pass_index = MASK_RAMP
    return ramp


def build_ball(scn, rng, release_h):
    """The ball, resting on the surface at its release point on the -x side."""
    x0 = -x_for_height(release_h, side=-1.0)
    # Sit it ON the surface, offset along the surface normal so it is not intersecting.
    k = RAMP_RISE / (RAMP_HALF_W_L ** 2)
    slope = 2.0 * k * x0
    nz = 1.0 / math.sqrt(1.0 + slope * slope)
    nx = -slope * nz
    cx = x0 + nx * BALL_R
    cz = profile_z(x0) + nz * BALL_R
    bpy.ops.mesh.primitive_uv_sphere_add(radius=BALL_R, location=(cx, 0.0, cz),
                                         segments=48, ring_count=24)
    ball = bpy.context.object
    ball.name = "BALL"
    try:
        ball.data.shade_smooth()
    except Exception:
        pass
    hue = rng.choice([(0.72, 0.14, 0.11), (0.10, 0.32, 0.68), (0.90, 0.62, 0.10),
                      (0.15, 0.55, 0.28)])
    P.assign(ball, P.simple_material("BallMat", hue, roughness=0.35))
    P.add_rb(ball, "ACTIVE", "SPHERE", mass=rng.uniform(0.25, 0.7),
             friction=rng.uniform(0.55, 0.9), restitution=rng.uniform(0.02, 0.12))
    rb = ball.rigid_body
    # Blender has no rolling-friction term; damping is where the loss has to come from.
    if IMPL_MODE and IMPL_STYLE == "perpetual":
        # Near-frictionless for this branch: the half-period being looped should start
        # and end at nearly the same height, or one side of the oscillation sits visibly
        # lower than the other for the whole clip.
        rb.linear_damping = float(os.environ.get("PERP_DAMP_LIN", "0.004"))
        rb.angular_damping = float(os.environ.get("PERP_DAMP_ANG", "0.010"))
    else:
        rb.linear_damping = rng.uniform(DAMP_LIN_LO, DAMP_LIN_HI)
        rb.angular_damping = rng.uniform(DAMP_ANG_LO, DAMP_ANG_HI)
    ball["ramp_ball"] = 1
    ball.pass_index = MASK_BALL
    return ball, cx, cz


def loop_half_period(scn, ball, track_pos, track_rot, turn_frame):
    """Replace the ball's motion with a half-period played forward, back, forward...

    turn_frame is the first moment the ball is at rest at the far side. Frame 1 is the
    other moment it is at rest. Between them is one half-period of honest simulation;
    repeating it mirrored gives an oscillation that never decays.

    The rigid body has to go: a rigid body overrides keyframed transforms, so leaving it
    on would silently discard every key written here and the clip would be the ordinary
    physics again -- the same trap the shatter category hit, where copied debris kept its
    rigid body and froze at the drop pose.
    """
    if ball.rigid_body is not None:
        bpy.context.view_layer.objects.active = ball
        bpy.ops.rigidbody.object_remove()
    ball.animation_data_clear()
    ball.rotation_mode = "QUATERNION"

    span = max(2, turn_frame - 1)          # frames of one half-period
    period = 2 * span
    for f in range(1, NFRAMES + 1):
        phase = (f - 1) % period
        src = 1 + phase if phase < span else 1 + (period - phase)
        src = min(max(src, 1), len(track_pos))
        ball.location = track_pos[src - 1]
        ball.rotation_quaternion = track_rot[src - 1]
        ball.keyframe_insert("location", frame=f)
        ball.keyframe_insert("rotation_quaternion", frame=f)
    # Linear interpolation: the source frames already carry the physical easing, so
    # Bezier smoothing between them would round off the turning points and slow the
    # ball where it should be briefly still.
    if ball.animation_data and ball.animation_data.action:
        for fc in ball.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    return {"half_period_frames": span, "period_frames": period}


def add_energy_field(scn, rng, strength):
    """A wind field along +X, confined to a sphere around the trough.

    This is the violation. The rigid-body solver still integrates the motion, so nothing
    about the ball looks synthetic -- it rolls, it spins, it decelerates near the top.
    The only thing wrong is that it arrives with more energy than it left with.

    SPATIALLY limited, not keyframed. The obvious design was to key the strength on for
    the ascent window, and it does nothing at all: Blender's rigid-body bake does not
    evaluate animated field settings. Measured directly -- keyframed strength 5 and
    strength 40 both give the no-field answer to four decimals (ratio 0.8437), while a
    CONSTANT strength 5 gives 1.2376. A field that appears in the file, is keyed to a
    correct window, and silently contributes nothing.

    Confining it to a sphere around the trough gets the same effect honestly: the ball is
    pushed while it is low and moving fast, and outside that radius the field is off
    because it is out of range rather than because a keyframe says so. It also keeps the
    push away from the release point, so the ball is not shoved before it is let go.
    """
    bpy.ops.object.effector_add(type="WIND", location=(0.0, 0.0, 0.10))
    f = bpy.context.object
    f.name = "ENERGY_FIELD"
    # WIND blows along the effector's local +Z, so aim +Z at world +X.
    f.rotation_euler = (0.0, math.pi / 2, 0.0)
    fs = f.field
    fs.strength = strength
    fs.flow = 0.0
    fs.use_max_distance = True
    fs.distance_max = float(os.environ.get("FIELD_RADIUS", "0.55"))
    fs.falloff_type = "SPHERE"
    f.hide_render = True
    f.hide_viewport = False
    return f


def track_ball(scn, ball, with_rot=False):
    """World position of the ball's centre on every frame, optionally its orientation."""
    out, rots = [], []
    for f in range(1, NFRAMES + 1):
        scn.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        mw = ball.evaluated_get(dg).matrix_world
        t = mw.to_translation()
        out.append((float(t.x), float(t.y), float(t.z)))
        if with_rot:
            rots.append(mw.to_quaternion().copy())
    return (out, rots) if with_rot else out


def turning_points(track):
    """Frames where the ball reverses direction, with the height it reached.

    These are what the category is now about: a swing that keeps its height is
    impossible, and three of them in a clip make it obvious.
    """
    xs = [x for x, _, _ in track]
    zs = [z for _, _, z in track]
    out = []
    for i in range(1, len(xs) - 1):
        if (xs[i] - xs[i - 1]) * (xs[i + 1] - xs[i]) < 0:
            out.append((i + 1, zs[i]))
    return out


def measure(track, release_z):
    """h_far / h_release, plus the checks that make that ratio mean anything.

    Heights are of the ball's CENTRE above the trough floor, and the release height is
    measured, not assumed -- the ball is placed on the surface along its normal, so its
    centre does not start at exactly profile_z + r.
    """
    floor_z = min(z for _, _, z in track)
    rel_h = release_z - floor_z
    far = [(x, z) for x, _, z in track if x > 0.0]
    crossed = len(far) > 0
    max_far = max((z for _, z in far), default=None)
    far_h = (max_far - floor_z) if max_far is not None else 0.0
    # How far up the far side, as a fraction of the release height, the ball got.
    ratio = far_h / rel_h if rel_h > 1e-6 else 0.0
    # Did it get meaningfully past the trough at all?
    x_max = max((x for x, _, z in track), default=0.0)
    _turns = turning_points(track)
    _peaks = [round(z - floor_z, 4) for _, z in _turns]
    _decay = round(_peaks[-1] / _peaks[0], 4) if len(_peaks) >= 2 and _peaks[0] > 1e-6 else None
    return {
        "turning_frames": [f for f, _ in _turns],
        "peak_heights_m": _peaks,
        "n_swings": len(_peaks),
        "peak_decay": _decay,
        "release_h_m": round(rel_h, 4),
        "far_h_m": round(far_h, 4),
        "energy_ratio": round(ratio, 4),
        "crossed": bool(crossed),
        "x_max_m": round(x_max, 4),
        "cross_frac": round(x_max / RAMP_HALF_W_R, 4),
        "floor_z": round(floor_z, 4),
    }



def setup_index_output(scn, out_dir):
    """IndexOB written alongside the RGB, from the same render pass."""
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
    """Fold idx_#### into (T,H,W) uint8 under "seg", read through bpy.

    Blender's bundled Python has no PIL. Non-Color so the ids are not bent by an sRGB
    curve, and rows flipped because bpy pixels run bottom-up.
    """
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


def build(seed, impl):
    import random
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES

    # Substeps and solver iterations. pairgen sets these (20/30) inside its own scene
    # builders, which this generator does not use -- so it was silently running Blender's
    # defaults of 10/10, and the contact solver bled energy every frame. With near-zero
    # damping the ball still only reached 42% of its release height, which is not a
    # physical loss, it is the integrator.
    rbw = scn.rigidbody_world
    if rbw is None:
        bpy.ops.rigidbody.world_add()
        rbw = scn.rigidbody_world
    rbw.substeps_per_frame = int(os.environ.get("RAMP_SUBSTEPS", "220"))
    rbw.solver_iterations = int(os.environ.get("RAMP_SOLVER_ITERS", "300"))
    rbw.point_cache.frame_start = 1
    rbw.point_cache.frame_end = NFRAMES

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_indoor(rng, lib)
    cam, cam_info = P.build_camera(rng, scn, env)

    # Everything random is drawn BEFORE the branch, so both halves get an identical
    # scene and the only difference is the field.
    #
    # Trough shape first: release_h is a fraction of RAMP_RISE, so the rise has to be
    # settled before the release height means anything. Rebinding the globals is
    # sufficient -- every consumer recomputes k from them at call time.
    global RAMP_RISE, RAMP_HALF_W, RAMP_HALF_W_L, RAMP_HALF_W_R
    RAMP_RISE = rng.uniform(RISE_LO, RISE_HI)
    RAMP_HALF_W_L = rng.uniform(HALF_W_LO, HALF_W_HI)
    RAMP_HALF_W_R = RAMP_HALF_W_L * rng.uniform(ASYM_LO, ASYM_HI)
    # kept for any consumer still reading the single-value name
    RAMP_HALF_W = max(RAMP_HALF_W_L, RAMP_HALF_W_R)

    release_frac = rng.uniform(REL_FRAC_LO, REL_FRAC_HI)
    release_h = RAMP_RISE * release_frac

    ramp = build_ramp(scn, rng)
    ball, bx, bz = build_ball(scn, rng, release_h)

    # Side-on elevation. This category is entirely about comparing two heights, so the
    # camera looks ACROSS the trough at about half the rim height rather than down into
    # it -- a high angle foreshortens exactly the quantity being judged.
    for _c in list(cam.constraints):
        cam.constraints.remove(_c)
    cam.animation_data_clear()          # build_camera keyframes a path; drop it
    _aim_z = RAMP_RISE * float(os.environ.get("CAM_AIM_FRAC", "0.42"))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, _aim_z))
    _target = bpy.context.object
    _target.name = "CAM_TARGET"
    _target.hide_render = True
    con = cam.constraints.new("TRACK_TO")
    con.target = _target
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    cam.data.lens = float(os.environ.get("CAM_LENS", "38.0"))
    _cam_h = _aim_z + RAMP_RISE * rng.uniform(0.10, 0.30)

    def _frame_ramp(dist):
        """Do both rim tops sit inside the frame at this distance?"""
        cam.location = (rng_x, -dist, _cam_h)
        bpy.context.view_layer.update()
        scn.frame_set(1)
        for _sx, _w in ((-1.0, RAMP_HALF_W_L), (1.0, RAMP_HALF_W_R)):
            for _sy in (-0.5, 0.5):
                _pt = Vector((_sx * _w, _sy * RAMP_DEPTH, RAMP_RISE))
                _r = P.project_ndc(scn, cam, _pt)
                if _r is None or _r[2] <= 0:
                    return False
                if not (0.04 <= _r[0] <= 0.96 and 0.04 <= _r[1] <= 0.96):
                    return False
        return True

    rng_x = rng.uniform(-0.12, 0.12)
    _dist, _ok = 2.6, False
    for _d in [2.6 + 0.25 * i for i in range(14)]:
        if _frame_ramp(_d):
            _dist, _ok = _d, True
            break
    if not _ok:
        _dist = 6.0
        cam.location = (rng_x, -_dist, _cam_h)
    cam_info["ramp_cam_distance_m"] = round(_dist, 3)
    cam_info["ramp_cam_height_m"] = round(_cam_h, 3)
    cam_info["ramp_cam_lens"] = cam.data.lens
    cam_info["ramp_both_rims_framed"] = bool(_ok)

    # Dressing AFTER the camera is solved. It used to run before, with the cam_info
    # build_camera produced -- and this generator then moves the camera to a side-on
    # elevation, so every prop was positioned for a viewpoint that no longer existed and
    # fell outside the shot. That is why the scenes are bare.
    bpy.context.view_layer.update()
    # No place_dressing here. It sizes for a generic room and only avoids the camera,
    # so it put a cabinet in front of the trough. Everything is placed explicitly below,
    # small and off to the sides, where it furnishes the shot without hiding it.
    dressing = []

    # And a few props placed deliberately along the trough, so the room is furnished
    # where the camera is actually pointing rather than wherever the room generator
    # happened to put things.
    _extra = []
    _n_props = rng.randint(3, 5)
    for _i in range(_n_props):
        _recs = lib.sample(rng, "dressing", 1)
        _rec = _recs[0] if _recs else None
        if _rec is None:
            break
        # Small on purpose. The trough is 2.3 m across, so anything above ~0.22 m starts
        # competing with it for the frame; the cabinet that ruined a scene was metres.
        _o = P.instance_asset(_rec, rng.uniform(0.10, PROP_MAX_DIM), f"ramp_prop_{_i}")
        if _o is None:
            continue
        # Out past the rims, or well behind the trough -- never between it and the
        # camera, which sits at -y looking toward +y.
        if _i % 2 == 0:
            _side = -1.0 if (_i // 2) % 2 == 0 else 1.0
            _w = RAMP_HALF_W_L if _side < 0 else RAMP_HALF_W_R
            _x = _side * rng.uniform(_w * 1.05, _w * 1.5)
            _y = rng.uniform(-0.1, 0.5)
        else:
            _x = rng.uniform(-RAMP_HALF_W_L * 0.9, RAMP_HALF_W_R * 0.9)
            _y = rng.uniform(0.55, 1.1)          # behind the trough
        _o.location = (_x, _y, 0.0)
        P.add_rb(_o, "PASSIVE", "CONVEX_HULL", friction=0.7)
        _extra.append(_o)
    dressing = list(dressing) + _extra

    # Drop anything standing between the camera and the trough. place_dressing keeps
    # clear of the camera but knows nothing about the subject, and a cabinet in front of
    # the ramp hides the very thing the clip is of while every gate still passes.
    def _screen_box(ob):
        """Screen-space box of an object's bounding box, plus its camera depth."""
        xs, ys, ds = [], [], []
        for c in ob.bound_box:
            w = ob.matrix_world @ Vector(c)
            r = P.project_ndc(scn, cam, w)
            if r is None or r[2] <= 0:
                continue
            xs.append(r[0])
            ys.append(r[1])
            ds.append(r[2])
        if not xs:
            return None
        return (min(xs), max(xs), min(ys), max(ys), min(ds))

    scn.frame_set(1)
    bpy.context.view_layer.update()
    _ramp_box = _screen_box(ramp)

    def _occludes_ramp(ob):
        if _ramp_box is None:
            return False
        b = _screen_box(ob)
        if b is None:
            return False
        # Nearer than the trough, and overlapping it on screen.
        if b[4] >= _ramp_box[4]:
            return False
        ox = min(b[1], _ramp_box[1]) - max(b[0], _ramp_box[0])
        oy = min(b[3], _ramp_box[3]) - max(b[2], _ramp_box[2])
        if ox <= 0 or oy <= 0:
            return False
        # Ignore slivers -- a prop clipping the very edge of the trough is fine.
        return (ox * oy) > 0.02

    _dropped = []
    for _o in list(dressing):
        try:
            if _occludes_ramp(_o):
                _dropped.append(_o.name)
                bpy.data.objects.remove(_o, do_unlink=True)
                dressing.remove(_o)
        except Exception:
            pass
    if _dropped:
        log(f"removed {len(_dropped)} prop(s) occluding the trough: {_dropped}")
    cam_info["props_removed_for_occlusion"] = _dropped

    # Each object its own id, assigned by SCANNING the scene rather than by trusting
    # the list place_dressing returns -- numbering that list left three of six props
    # unlabelled, and the mask is the thing that has to be right, not the bookkeeping.
    def _is_room(ob):
        n = ob.name.lower()
        return (ob.get("is_floor") or n.startswith("floor") or n.startswith("wall")
                or n.startswith("ceiling") or n.startswith("room"))

    _ids = {str(MASK_BALL): {"obj_name": "BALL", "role": "ball"},
            str(MASK_RAMP): {"obj_name": "RAMP", "role": "ramp"}}
    _next = 3
    for _o in scn.objects:
        if _o.type != "MESH" or _o is ball or _o is ramp or _is_room(_o):
            continue
        if not _o.data or not len(_o.data.vertices):
            continue
        _o.pass_index = _next
        # The real object name, not a positional label. The room-surface heuristic
        # below is name-based and demonstrably imperfect -- it let a 2.4M-pixel
        # backdrop through as "prop_8" -- so the map records what the object IS and
        # leaves the interpretation open.
        _ids[str(_next)] = {"obj_name": _o.name,
                            "role": "room" if _is_room(_o) else "prop"}
        _next += 1
    # Room surfaces stay at 0 on purpose: they are the background this category is
    # measured against, and every object standing on them now has its own id.
    info_mask_ids = _ids

    field = None
    if impl and IMPL_STYLE == "climb":
        # Scale with the ball's MASS. A wind field applies a force, so the acceleration
        # it produces is F/m -- and mass is drawn per seed over 0.25-0.7 kg, nearly a
        # factor of three. At fixed strength the violation was therefore a lottery:
        # across six seeds the energy ratio came out 1.209, 1.052, 1.016, 1.007, 1.006
        # and 0.985, so the lightest ball got a clear violation and the heaviest got
        # none at all. Scaling by mass makes the ENERGY ADDED consistent, which is what
        # the category is actually about.
        _m = ball.rigid_body.mass
        field = add_energy_field(scn, rng, WIND_STRENGTH * _m / 0.45)

    info = {
        "seed": seed, "impl": impl,
        "substeps": rbw.substeps_per_frame,
        "solver_iters": rbw.solver_iterations,
        "release_frac": round(release_frac, 4),
        "release_h_target_m": round(release_h, 4),
        "ramp": {"half_w": RAMP_HALF_W, "half_w_l": round(RAMP_HALF_W_L, 4),
                 "half_w_r": round(RAMP_HALF_W_R, 4),
                 "wall_deg_l": round(math.degrees(math.atan(
                     2.0 * RAMP_RISE / RAMP_HALF_W_L)), 2),
                 "wall_deg_r": round(math.degrees(math.atan(
                     2.0 * RAMP_RISE / RAMP_HALF_W_R)), 2),
                 "rise": RAMP_RISE, "depth": RAMP_DEPTH,
                 "segs": RAMP_SEGS},
        "ball_r": BALL_R,
        "ball_mass": round(ball.rigid_body.mass, 4),
        "ball_friction": round(ball.rigid_body.friction, 4),
        "linear_damping": round(ball.rigid_body.linear_damping, 4),
        "angular_damping": round(ball.rigid_body.angular_damping, 4),
        "cam": cam_info, "env": env.get("kind"),
        "mask_ids_built": info_mask_ids,
        "n_dressing": len(dressing),
    }
    return {"scn": scn, "cam": cam, "ramp": ramp, "ball": ball, "field": field,
            "ball_z0": bz, "info": info}, None


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=P.CYCLES_SAMPLES)
    ap.add_argument("--sim-only", action="store_true")
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"ramp_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)

    built, err = build(a.seed, IMPL_MODE)
    if built is None:
        log(f"BUILD FAIL seed={a.seed}: {err}")
        return 2
    scn, ball = built["scn"], built["ball"]
    meta = dict(built["info"])
    meta.update({"frames": NFRAMES, "fps": FPS,
                 "video_resolution": [P.RES_X, P.RES_Y], "scenario": "ramp_energy"})

    if built["field"] is not None:
        meta["field_strength"] = WIND_STRENGTH
        meta["field_radius"] = built["field"].field.distance_max
        meta["field_strength_scaled"] = round(built["field"].field.strength, 3)
        log(f"energy field {meta['field_strength_scaled']} "
            f"(base {WIND_STRENGTH} x mass/0.45) within "
            f"{meta['field_radius']} m of the trough")

    P.bake(scn, None, None)

    if IMPL_MODE and IMPL_STYLE == "perpetual":
        _pos, _rot = track_ball(scn, ball, with_rot=True)
        _turns = turning_points([(x, 0.0, z) for (x, _, z) in _pos])
        if not _turns:
            log(f"REJECT seed={a.seed} ball never turned around, so there is no "
                f"half-period to repeat")
            return 0
        _tf = _turns[0][0]
        meta["loop"] = loop_half_period(scn, ball, _pos, _rot, _tf)
        meta["loop"]["source_turn_frame"] = _tf
        track = track_ball(scn, ball)
        meta.update(measure(track, built["ball_z0"]))
        log(f"looped a {meta['loop']['half_period_frames']}-frame half-period "
            f"-> peaks {meta.get('peak_heights_m')}")
    else:
        track = track_ball(scn, ball)
        meta.update(measure(track, built["ball_z0"]))

    # CALIBRATE THE VIOLATION PER SEED. A single wind strength cannot serve every scene:
    # the energy a field adds depends on the ball's speed through the trough and how long
    # it dwells there, which vary with release height, friction and damping. At a fixed
    # base of 13 the ratio came out 1.25, 1.19, 1.16 and 1.08 across four seeds -- the
    # last of those is not a violation anyone would see. Pushing the base to 17 fixed it
    # and threw two of the four off the ramp entirely.
    #
    # So search instead of compromising. The sim is about three seconds, which is far
    # cheaper than shipping a clip whose violation is 8%, or than tuning a constant that
    # cannot satisfy both ends of the distribution.
    if IMPL_MODE and IMPL_STYLE == "climb" and built["field"] is not None:
        _base_str = _base = WIND_STRENGTH
        _m = ball.rigid_body.mass
        _best = None                      # (ratio, mult) that satisfies BOTH bounds
        _tries = [(1.0, meta["energy_ratio"], meta["cross_frac"])]
        if meta["energy_ratio"] >= GATE_IMPL_MIN and meta["cross_frac"] <= GATE_MAX_CROSS:
            _best = (meta["energy_ratio"], 1.0)
        # Finer ladder than the first attempt, which stepped 1.0 -> 1.35 and threw seed
        # 90005 clean off the ramp (2.52 half-widths) when a smaller increment would have
        # landed it in band. Keep climbing while the ball stays on the ramp, remember the
        # best result that satisfies both bounds, and stop as soon as it overshoots --
        # past that point a stronger push can only make it worse.
        for _mult in (1.15, 1.32, 1.5, 1.72):
            if _best is not None and _best[0] >= GATE_IMPL_MIN * 1.06:
                break                     # comfortably in band, no need to push harder
            built["field"].field.strength = _base * _mult * _m / 0.45
            P.bake(scn, None, None)
            track = track_ball(scn, ball)
            _r = measure(track, built["ball_z0"])
            _tries.append((_mult, _r["energy_ratio"], _r["cross_frac"]))
            log(f"  calib x{_mult}: ratio={_r['energy_ratio']} cross={_r['cross_frac']}")
            if _r["cross_frac"] > GATE_MAX_CROSS:
                break                     # overshot; stronger cannot help
            if (_r["energy_ratio"] >= GATE_IMPL_MIN
                    and (_best is None or _r["energy_ratio"] > _best[0])):
                _best = (_r["energy_ratio"], _mult)
        if _best is not None:
            # Re-bake at the chosen strength so the RENDERED clip is the measured one.
            built["field"].field.strength = _base * _best[1] * _m / 0.45
            P.bake(scn, None, None)
            track = track_ball(scn, ball)
            meta.update(measure(track, built["ball_z0"]))
            meta["calibration_mult"] = _best[1]
        else:
            meta.update(measure(track, built["ball_z0"]))
        meta["calibration_tries"] = [[round(a, 3), b, c] for a, b, c in _tries]
        meta["field_strength_final"] = round(built["field"].field.strength, 3)
    meta["ball_track_z"] = [round(z, 4) for _, _, z in track][::3]
    meta["ball_track_x"] = [round(x, 4) for x, _, _ in track][::3]

    log(f"seed={a.seed} impl={IMPL_MODE} release {meta['release_h_m']} m -> "
        f"far {meta['far_h_m']} m  ratio={meta['energy_ratio']}  "
        f"peaks={meta.get('peak_heights_m')} decay={meta.get('peak_decay')}  "
        f"cross={meta['cross_frac']}")

    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)

    if not meta["crossed"] or meta["cross_frac"] < GATE_MIN_CROSS:
        log(f"REJECT seed={a.seed} ball never reached the far side "
            f"(x_max {meta['x_max_m']} m, {meta['cross_frac']} of half-width)")
        return 0
    if meta["cross_frac"] > GATE_MAX_CROSS:
        log(f"REJECT seed={a.seed} ball left the ramp "
            f"({meta['cross_frac']} of half-width > {GATE_MAX_CROSS}) -- "
            f"its peak height is a projectile, not a statement about the trough")
        return 0
    if meta.get("n_swings", 0) < GATE_MIN_SWINGS:
        log(f"REJECT seed={a.seed} only {meta.get('n_swings')} swing(s) in the clip "
            f"(need {GATE_MIN_SWINGS}) -- with fewer, neither decay nor its absence "
            f"is visible")
        return 0

    if IMPL_MODE and IMPL_STYLE == "perpetual":
        _d = meta.get("peak_decay")
        if _d is None or _d < GATE_IMPL_DECAY_MIN:
            log(f"REJECT seed={a.seed} peaks decayed to {_d} "
                f"(need >= {GATE_IMPL_DECAY_MIN}) -- the ball is losing height, so "
                f"nothing impossible is happening")
            return 0
    elif IMPL_MODE:
        if meta["energy_ratio"] < GATE_IMPL_MIN:
            log(f"REJECT seed={a.seed} implausible ratio {meta['energy_ratio']} "
                f"< {GATE_IMPL_MIN} -- the ball did not gain energy, so there is no "
                f"violation in this clip")
            return 0
    else:
        _d = meta.get("peak_decay")
        if _d is not None and _d > GATE_PLAUS_DECAY_MAX:
            log(f"REJECT seed={a.seed} peaks barely decayed ({_d} > "
                f"{GATE_PLAUS_DECAY_MAX}) -- too close to the violation to pair against")
            return 0
        if not (GATE_PLAUS_LO <= meta["energy_ratio"] <= GATE_PLAUS_HI):
            log(f"REJECT seed={a.seed} plausible ratio {meta['energy_ratio']} outside "
                f"[{GATE_PLAUS_LO}, {GATE_PLAUS_HI}]")
            return 0

    if a.sim_only:
        return 0

    meta["gpu_devices"] = P.configure_render(scn, a.samples)
    meta["mask_ids"] = meta.get("mask_ids_built") or {
        "ball": MASK_BALL, "ramp": MASK_RAMP}
    idx_dir = os.path.join(sd, "_idx")
    if setup_index_output(scn, idx_dir) is None:
        print("  WARN no IndexOB output; per-frame masks skipped")
    frames_dir = os.path.join(sd, "_frames")
    P.render_frames(scn, frames_dir)
    P.encode(frames_dir, os.path.join(sd, "video.mp4"))
    mi = collect_index_masks(idx_dir, os.path.join(sd, "segmentation.npz"))
    if mi:
        meta["segmentation"] = mi
        # Fold the measured pixel counts into the id map, so a "prop" that turns out
        # to cover a third of the frame is obvious without loading the array.
        _counts = mi.get("ids") or {}
        for _k, _v in (meta.get("mask_ids") or {}).items():
            if isinstance(_v, dict):
                _v["pixels"] = int(_counts.get(int(_k), 0))
        shutil.rmtree(idx_dir, ignore_errors=True)
    else:
        # Say so in the metadata rather than leaving mask_ids to imply masks exist.
        meta["segmentation"] = None
        meta["mask_ids"] = None
        print("  WARN masks not produced for this scene")
    shutil.rmtree(frames_dir, ignore_errors=True)
    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    if IMPL_MODE and IMPL_STYLE == "perpetual":
        log(f"OK seed={a.seed} impl=True PERPETUAL peaks={meta.get('peak_heights_m')} "
            f"decay={meta.get('peak_decay')} swings={meta.get('n_swings')}")
    else:
        log(f"OK seed={a.seed} impl={IMPL_MODE} ratio={meta['energy_ratio']} "
            f"decay={meta.get('peak_decay')} swings={meta.get('n_swings')}")
    return 0


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    sys.exit(main(argv))
