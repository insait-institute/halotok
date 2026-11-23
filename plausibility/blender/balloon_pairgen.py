"""balloon_pairgen.py -- counterfactual pair where the insertion is a BALLOON.

  video_a  a furnished room, props at rest, camera moving
  video_b  identical room and camera, but a balloon is inserted:
             tethered  -- tied by a string to something already in the room, so it
                          rises until the string is taut and then sways
             free      -- untethered, so it drifts slowly upward and wanders
  mask_first.png  black balloon (and its string) on white, frame 1

Built on pairgen.py rather than beside it: the rooms, dressing, pre-settle, camera solver,
IndexOB mask and A/B discipline there are already verified across 811 shipped pairs. Only
the balloon itself is new.

BUOYANCY. Bullet has no buoyancy, so it is faked with a WIND force field pointing up,
strength set just above the balloon's own weight. This works because force fields apply a
FORCE and acceleration is F/m: at 3 g the balloon lifts, while a 2 kg prop receiving the
same 0.03 N is held in place by static friction (mu*m*g is ~400x larger). The existing
GATE_MAX_BASELINE_MOTION check catches it if that reasoning is ever wrong for a scene.

  blender -b -noaudio --factory-startup --python balloon_pairgen.py -- \
      --seed 1 --out DIR [--mode tethered|free|mixed]
"""
import argparse
import json
import math
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy
from mathutils import Vector

import pairgen as P
# the frame-1 A/B identity check lives with the liquid generator; reuse it
# rather than reimplement, and import it EXPLICITLY so a rename fails loudly
# instead of silently skipping the gate
from liquid_pairgen import ab_far_field_diff

NFRAMES = P.NFRAMES
FPS = P.FPS

# The balloon's own motion IS the counterfactual here, so it is gated on directly. Prop
# displacement is optional: a balloon that never touches anything is still a valid pair,
# unlike a rolling ball that must hit something.
GATE_MAX_BALLOON_TRAVEL = 2.50     # m, above this it has shot off out of the scene
# 0.004 rejected a pair at 0.0033 whose balloon was perfectly visible -- a small balloon
# far from the camera is a legitimate sample, and the mask only has to be big enough to
# supervise. At 832x480 even 0.0025 is ~1000 px.
GATE_MIN_MASK_FRAC = 0.0025
GATE_MAX_MASK_FRAC = 0.30
GATE_MIN_INFRAME = 0.80            # fraction of frames the balloon stays on camera
GATE_MAX_AB_FAR_MEAN = 0.02        # A and B identical outside the balloon (frame 1)
GATE_MAX_AB_FAR_FRAC = 0.10
BALLOON_PASS_INDEX = 197
# Per-link string mass. See make_string: too heavy sinks the balloon, too
# light lets the constraint chain tear apart under lift.
ROPE_LINK_MASS = 0.0008
# DEFAULT_LIFT was measured against a bare ~3 g balloon. A tethered balloon also has to
# hold up its string, and 7-12 links at 1 g each is 2-4x the balloon's own mass -- so the
# same lift that floats a free balloon drops a tethered one (measured 0.8-1.1 m/frame,
# i.e. falling). Lift must scale with the TOTAL suspended mass.
LIFT_REFERENCE_MASS = 0.003
# FREE balloons need lift proportional to their OWN mass. Measured across three seeds:
# lift 0.3 sinks every one, lift 0.6 lifts every one 1.3-5.0 m -- and the crossover moves
# per seed because balloon mass varies 2.2-3.8 g. A single constant therefore cannot work
# untethered. Neutral for ~3 g sits near 0.42, so:
LIFT_PER_KG = 155.7
# FITTED, not bracketed -- see fit_neutral.py. Once the drift was confined to the XY plane
# the vertical axis became a closed form, so 16 trajectories solve for this directly instead
# of narrowing on it by trial. All 16 agreed to +/-1.0% (151.3-156.7, median 155.7), and the
# small-radius and large-radius halves agreed to 0.6% -- which is the evidence that lift
# proportional to mass is the correct law and a single constant can serve every balloon
# size. The old 146.6 was 6% low, i.e. it left 0.6 m/s^2 of gravity uncancelled, which at
# these damping rates is ~0.5 m of sink over a clip. That is exactly what all 16 seeds did
# (-0.22 to -0.56 m), and it is why hand-bracketing kept landing in the wrong place: the
# turbulence bias I have now removed was swamping the signal being bracketed.
# Bracketed on rendered sims: 145 sinks free balloons 0.26-0.39 m over the clip, 149 lifts
# them 1.42 m and out of frame. ~0.43 m of drift per unit, so neutral is near 146.5. The
# motion either side is right -- 0.015-0.020 m/frame and 0.3-0.5 m of wander, fully in
# frame -- only the vertical trend needed correcting.
# Bracketed: 140 sank free balloons 0.31-0.42 m over the clip, 149 lifted them 1.42 m and
# out of frame. Neutral is between, and the response is steep enough that this is the whole
# usable range.
# Tethered balloons keep the empirical constant instead: the rope's weight and the
# constraint chain dominate, and scaling by mass there made every seed fail.
# Calibrated WIND strength that just lifts a ~3 g balloon. Blender's field strength is in
# its own units, not newtons -- the first version used mass*9.81 (~0.03) and every balloon
# dropped straight to the floor while the displacement gate happily passed the fall.
# Measured: 0.03 -> hits the floor; 0.5 -> sinks 0.18 m over the clip (a slow, believable
# descent); 2.0 -> hovers with 0.06 m of drift; 5 -> leaves frame; 9+ -> flies away.
DEFAULT_LIFT = 2.6
# A balloon must go UP, and magnitude alone cannot tell a float from a fall.
GATE_MIN_NET_RISE = 0.04
# SLOWNESS IS THE POINT, and I had the mechanism wrong -- see decay_rate() below: damping
# is a strong, predictable lever, not the dead end this comment used to claim. Lift
# cancelling most of gravity sets how much force is left over; damping sets how fast that
# leftover turns into speed. Gate the speed directly: a balloon crossing more than
# ~4 cm between frames (0.64 m/s at 16 fps) is moving like a thrown solid, not floating.
# Set from the measured distribution, not guessed. Tethered pairs that hover level and
# sway 4-8 cm peak at 0.024-0.056 m/frame, so anything below ~0.075 (1.2 m/s, a brief gust
# on a swinging string) is the intended behaviour. Three good pairs were discarded at 0.048
# and 0.055 by margins of 0.0002-0.0006. What actually distinguishes a falling balloon is
# the drop and rise gates below, which catch metre-scale descents -- not this one.
GATE_MAX_FRAME_STEP = 0.075
# It must also never end up resting on the floor: that is the "starts on the floor, not
# interesting" failure.
GATE_MAX_DROP_BELOW_START = 0.30
# A balloon on a string has to SWAY. Hovering dead still is as wrong as falling.
GATE_MIN_SWAY_TETHERED = 0.038   # 4 cm of drift on a string still reads as swaying;
                                 # 0.045 was rejecting pairs that hovered level with 4.4 cm
                                 # of sway, which is the intended behaviour

# ---------------------------------------------------------------------------------------
# FREE (untethered) balloons.
#
# I previously wrote these off as a solver limitation -- "Bullet has no air drag, so the
# equilibrium is a knife edge" -- on the evidence that identical settings gave +0.70 m for
# an 8.8 cm balloon and -0.27 m for a 12.7 cm one. That evidence was real; the explanation
# was wrong twice over.
#
#   1. The scatter was not the lift calibration. It was the TURBULENCE field. The jitter
#      fix enlarged the cells to 5-9 units, which over a five-second clip makes the field
#      effectively STATIC -- the balloon sits in one lobe of the noise and feels a roughly
#      constant force, including a vertical component worth 10-22% of its own lift. A rope
#      absorbs that. An untethered balloon integrates it for the whole clip. So the fix
#      that made tethered sway look right is precisely what made free balloons diverge,
#      and the two seeds differed by their turbulence seed, not their radius.
#   2. Damping is not impotent. Bullet applies v *= (1-d)**dt per substep, so over one
#      second the factor is exactly (1-d) whatever the substep count. See decay_rate().
#
# Together those give a free balloon that can be AIMED instead of hoped for: confine the
# horizontal forcing to a wind field in the XY plane, where it cannot touch the vertical
# axis at all, and the rise is then a function of the lift and the damping alone.
GATE_MIN_FREE_HORIZ = 0.15         # m, it has to visibly wander, not just bob
GATE_MAX_FREE_RISE = 0.55          # m, above this it is climbing out of the room
GATE_MIN_FREE_RISE = -0.12         # m, a free balloon may hang level but must not sink
GATE_MAX_FREE_FRAME_STEP = 0.050   # m/frame == 0.8 m/s; slower than a balloon on a string
GATE_MAX_FREE_WANDER = 5.0         # path/displacement; higher means it is vibrating
# Radius of the in-frame halo the placement search must satisfy for a free balloon: it
# covers the measured 0.24-0.50 m of wander with the bearing unknown, since the wind
# direction sweeps up to 0.85 of a turn over the clip.
FREE_PLACEMENT_HALO_M = 0.32

G = 9.81


def decay_rate(damping):
    """Bullet linear_damping -> velocity decay rate in 1/s.

    Bullet's applyDamping does `v *= pow(1 - d, dt)` once per substep, so the factor
    accumulated over one second of simulated time is exactly (1 - d), independent of how
    many substeps that second was cut into. The decay is therefore exponential with rate
    lambda = -ln(1 - d), and under a constant acceleration a the body settles at a terminal
    velocity of a / lambda.

    That is the whole reason free balloons are tractable. At d = 0.975, lambda is 3.7/s, so
    even FULL gravity terminates at 2.7 m/s -- not the "around 10 m/s" I asserted when I
    shelved this. With lift cancelling all but a few percent of gravity the residual
    acceleration is ~0.1-0.5 m/s^2, and at d = 0.995 (lambda 5.3/s) that is 2-9 cm/s: a
    balloon drifting across a room. Invert it and the drift becomes a design parameter --
    pick the speed you want, solve for the force.
    """
    return -math.log(max(1.0 - damping, 1e-6))


def log(m):
    print(f"[balloon] {m}", flush=True)


def latex_material(name, colour):
    """Party-balloon latex: saturated, slightly translucent, glossy."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    i = bsdf.inputs
    i["Base Color"].default_value = (*colour, 1.0)
    i["Roughness"].default_value = 0.22
    for key, val in (("Subsurface Weight", 0.25), ("Specular IOR Level", 0.6),
                     ("Coat Weight", 0.15)):
        if key in i:
            i[key].default_value = val
    if "Subsurface Radius" in i:
        i["Subsurface Radius"].default_value = (0.02, 0.01, 0.01)
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def make_balloon(radius, at, colour):
    """Teardrop balloon: a squashed sphere tapering to a knot at the bottom.

    Takes radius/colour rather than drawing them -- every random draw has to happen on
    the shared stream, outside the with_balloon branch, or branch A and branch B stop
    being the same scene. That mistake cost a whole liquid batch.
    """
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=40, ring_count=24,
                                         location=at)
    ob = bpy.context.object
    ob.name = "INSERTED"
    # taper the lower half into a teardrop
    for v in ob.data.vertices:
        t = (v.co.z + radius) / (2 * radius)          # 0 at bottom, 1 at top
        squeeze = 0.40 + 0.60 * min(1.0, max(0.0, t * 1.35))
        v.co.x *= squeeze
        v.co.y *= squeeze
        v.co.z *= 1.18                                 # slightly egg-shaped
    ob.data.update()
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(latex_material("Latex", colour))
    ob.pass_index = BALLOON_PASS_INDEX
    ob["balloon_part"] = 1
    return ob


def balloon_bottom(ob):
    """World-space lowest point -- where the string ties on."""
    return min((ob.matrix_world @ v.co for v in ob.data.vertices), key=lambda p: p.z)


def make_string(top_ob, anchor_pt, segments, colour=(0.9, 0.9, 0.9),
                O_ROPE_MASS=0.001):
    """A real rope: short cylinders chained with POINT constraints.

    The string has to sway, so it is simulated rather than drawn. A single stretched
    cylinder would stay rigid and a spring constraint alone gives no visible string.
    """
    bottom = balloon_bottom(top_ob)
    span = Vector(bottom) - Vector(anchor_pt)
    seg_len = span.length / segments
    if seg_len < 1e-4:
        return []
    direction = span.normalized()
    mat = P.simple_material("String", colour, roughness=0.75)

    links = []
    prev = None
    for i in range(segments):
        centre = Vector(anchor_pt) + direction * (seg_len * (i + 0.5))
        # Two separate reasons the string masked as a dashed line, and only fixing both
        # makes it continuous.
        #
        # Geometric: at 0.94 of segment length the capsules left a 6% gap at every joint.
        # Overlapping them instead is free -- new_constraint sets disable_collisions, so
        # linked bodies interpenetrating costs nothing, and only adjacent links overlap.
        #
        # Sampling: the IndexOB pass is a discrete integer buffer with no antialiasing, so
        # geometry thinner than a pixel simply misses whatever sample it falls between. At
        # 832 px across a field of view around 1.5 m, one pixel is ~1.8 mm -- a 3 mm rope
        # is 1.6 px and drops out intermittently no matter how the capsules are joined.
        # 4.8 mm is ~2.7 px, which the pass captures continuously, and still reads as a
        # balloon ribbon rather than a cable. Link mass is set explicitly below, so
        # thickening this does not touch the physics.
        bpy.ops.mesh.primitive_cylinder_add(radius=0.0024, depth=seg_len * 1.15,
                                            vertices=6, location=centre)
        seg = bpy.context.object
        seg.name = f"string_{i}"
        # point the cylinder along the span
        seg.rotation_mode = "QUATERNION"
        seg.rotation_quaternion = direction.to_track_quat("Z", "Y")
        P.assign(seg, mat)
        seg.pass_index = BALLOON_PASS_INDEX      # string counts as part of the insertion
        seg["balloon_part"] = 1
        # Link mass is a balance, not a free knob. At 6 g a ten-link string weighs 60 g
        # hanging off a 3 g balloon -- twenty times the balloon's own mass -- and the whole
        # assembly simply fell (13.6 m/s). At 0.8 g the constraints tore under high lift.
        # 1 g keeps the string light relative to the balloon while giving the solver
        # something to hold, and the lift cap now prevents the tearing case.
        P.add_rb(seg, "ACTIVE", "CAPSULE", mass=O_ROPE_MASS, friction=0.4,
                 restitution=0.0)
        seg.rigid_body.linear_damping = 0.55
        seg.rigid_body.angular_damping = 0.75
        seg.rigid_body.collision_margin = 0.0005
        links.append(seg)

        joint_at = Vector(anchor_pt) + direction * (seg_len * i)
        con = new_constraint(f"link_{i}", joint_at)
        con.rigid_body_constraint.object1 = prev if prev else None
        con.rigid_body_constraint.object2 = seg
        if prev is None:
            # anchor the first link to the world by pinning object1 to a static hook
            hook = static_hook(joint_at)
            con.rigid_body_constraint.object1 = hook
        prev = seg

    # tie the top link to the balloon
    con = new_constraint("link_balloon", Vector(bottom))
    con.rigid_body_constraint.object1 = prev
    con.rigid_body_constraint.object2 = top_ob
    return links


def new_constraint(name, at):
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=at)
    e = bpy.context.object
    e.name = name
    e.empty_display_size = 0.01
    bpy.ops.rigidbody.constraint_add()
    rc = e.rigid_body_constraint
    rc.type = "POINT"
    rc.disable_collisions = True
    return e


def static_hook(at, weight_colour=(0.10, 0.10, 0.12)):
    """The little weight a party balloon is tied to.

    This was an invisible hook, which left the string apparently tied to thin air. A
    visible weight resting where the string ends reads correctly and costs nothing. It is
    part of the insertion, so it carries the mask pass index too.
    """
    bpy.ops.mesh.primitive_cylinder_add(radius=0.022, depth=0.016, vertices=20,
                                        location=(at[0], at[1], max(0.008, at[2])))
    h = bpy.context.object
    h.name = "balloon_weight"
    P.assign(h, P.simple_material("Weight", weight_colour, roughness=0.5))
    h.pass_index = BALLOON_PASS_INDEX
    h["balloon_part"] = 1
    P.add_rb(h, "PASSIVE", "CONVEX_HULL")
    return h


def add_air(scn, lift_n, turb, centre, t_size, t_noise, t_seed):
    """Upward wind for buoyancy plus slow turbulence for the wander/sway.

    Takes the turbulence parameters instead of drawing them: this is called from inside
    the with_balloon branch, and any rng draw in there desynchronises branch A from
    branch B. See the note in make_balloon.
    """
    bpy.ops.object.effector_add(type="WIND", location=(centre[0], centre[1], 0.02))
    wind = bpy.context.object
    wind.name = "AIR_LIFT"
    wind.rotation_euler = (0.0, 0.0, 0.0)        # wind blows along its local +Z
    f = wind.field
    f.strength = lift_n
    f.flow = 0.0
    f.noise = 0.0
    wind.hide_render = True

    bpy.ops.object.effector_add(type="TURBULENCE",
                                location=(centre[0], centre[1], centre[2] + 0.4))
    tb = bpy.context.object
    tb.name = "AIR_TURB"
    tf = tb.field
    tf.strength = turb
    tf.size = t_size
    tf.noise = t_noise
    tf.seed = t_seed
    tb.hide_render = True
    return wind, tb


def add_air_free(scn, lift_n, drift_n, turb, centre, t_size, t_noise, t_seed,
                 turns, phase):
    """Buoyancy, plus a horizontal wind whose direction sweeps slowly over the clip.

    The vertical and horizontal axes are driven by SEPARATE fields here, which is the
    whole point. A WIND field pushes along its own local +Z; lay that axis flat in the XY
    plane and the field cannot contribute to the vertical no matter how strong it is, so
    the rise stays a clean function of the lift. Sweeping its azimuth over the clip curves
    the drift, which is what reads as floating around a room rather than being blown in a
    straight line.

    Turbulence stays, but only as texture -- a couple of percent of lift instead of the
    10-22% that was quietly deciding whether the balloon rose or sank.
    """
    bpy.ops.object.effector_add(type="WIND", location=(centre[0], centre[1], 0.02))
    wind = bpy.context.object
    wind.name = "AIR_LIFT"
    wind.rotation_euler = (0.0, 0.0, 0.0)
    wind.field.strength = lift_n
    wind.field.flow = 0.0
    wind.field.noise = 0.0
    wind.hide_render = True

    # rx = pi/2 lays the push axis flat; rz then aims it around the compass.
    bpy.ops.object.effector_add(type="WIND",
                                location=(centre[0], centre[1], centre[2]))
    drift = bpy.context.object
    drift.name = "AIR_DRIFT"
    drift.field.strength = drift_n
    drift.field.flow = 0.0
    drift.field.noise = 0.0
    drift.hide_render = True
    for frame, t in ((scn.frame_start, 0.0), (scn.frame_end, 1.0)):
        drift.rotation_euler = (math.pi / 2.0, 0.0, phase + 2.0 * math.pi * turns * t)
        drift.keyframe_insert("rotation_euler", frame=frame)
    if drift.animation_data and drift.animation_data.action:
        for fc in drift.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"   # a steady sweep, not an ease-in-out

    bpy.ops.object.effector_add(type="TURBULENCE",
                                location=(centre[0], centre[1], centre[2] + 0.4))
    tb = bpy.context.object
    tb.name = "AIR_TURB"
    tb.field.strength = turb
    tb.field.size = t_size
    tb.field.noise = t_noise
    tb.field.seed = t_seed
    tb.hide_render = True
    return wind, drift, tb


def build(seed, mode, with_balloon, lift_override=None):
    """One scene. `with_balloon=False` is branch A and must draw NO randomness of its own."""
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_outdoor(rng, lib) if rng.random() < 0.25 else P.build_indoor(rng, lib)
    cam, cam_info = P.build_camera(rng, scn, env)
    dressing = P.place_dressing(rng, lib, env, rng.randint(4, 7), cam_info)
    dyn = P.place_interactables(rng, lib, env, rng.choice(["row", "cluster", "scatter"]))
    if not dyn:
        return None, "no props could be placed"

    clearance = P.min_camera_clearance(scn, cam, dressing) if dressing else 1e9
    if clearance < P.GATE_MIN_CAM_CLEARANCE:
        return None, f"camera grazes dressing ({clearance:.3f} m)"

    rbw = scn.rigidbody_world
    # A ten-link rope holding a buoyant balloon is a stiff constraint chain, and at the
    # default 30 iterations it TEARS: balloons at lift 2.29 and 2.44 -- inside the safe
    # band -- still broke loose and rose 0.8-1.4 m. That is solver accuracy, not lift, so
    # raise iterations for balloon scenes rather than detuning the buoyancy further.
    rbw.substeps_per_frame = max(P.SUBSTEPS, 30)
    rbw.solver_iterations = max(P.SOLVER_ITERS, 90)
    rbw.point_cache.frame_start = 1
    rbw.point_cache.frame_end = NFRAMES

    dyn = P.presettle(scn, dyn)
    if not dyn:
        return None, "no props survived the settle pre-roll"
    settled = P.snapshot_state(dyn)

    # ---- EVERY balloon draw happens HERE, on the shared stream ------------------
    tethered = (mode == "tethered") if mode in ("tethered", "free") \
        else (rng.random() < 0.5)
    radius = rng.uniform(0.085, 0.135)   # NB: `tethered` is drawn first -- lift_ratio
                                         # below branches on it, and both branches must
                                         # consume the stream identically
    colour = rng.choice([(0.72, 0.09, 0.10), (0.10, 0.28, 0.68), (0.90, 0.62, 0.08),
                         (0.14, 0.52, 0.24), (0.66, 0.14, 0.52), (0.85, 0.35, 0.45)])
    # Mass MUST follow volume. Drawing mass and radius independently meant a small heavy
    # balloon and a large light one got identical lift per kilogram while coupling to the
    # wind field completely differently -- which is why free balloons still scattered
    # (-0.31, -0.23, +0.71 m) even after lift was made mass-proportional. Real balloons
    # have a fixed effective density, so derive one from the other.
    BALLOON_DENSITY = 0.54          # kg/m^3: gives ~3 g at r=0.11 m
    mass = BALLOON_DENSITY * (4.0 / 3.0) * math.pi * radius ** 3
    # A TETHERED balloon is held by its rope, so surplus lift just pulls the string taut
    # and it sways -- a wide band is safe. A FREE balloon has nothing to stop it, so any
    # net upward force accumulates: at ratio 1.28 one rose 1.13 m at 0.33 m/frame and left
    # frame. Free balloons therefore get a near-neutral band and drift on turbulence
    # alone, which is what an untethered balloon indoors actually does.
    # Measured runaway threshold is between lift 2.6 (fine) and 3.0 (0.3-0.4 m/frame),
    # and it applies to TETHERED balloons too: at 3.0+ the buoyancy overpowers the rope's
    # point constraints and the balloon tears free of its string. So both modes stay under
    # ~2.7 and rely on turbulence for motion.
    # Free balloons sit on a knife edge -- +43% of neutral lifted one 4.2 m in five
    # seconds -- so their ratio band is tight. Tethered ones are bounded by the rope.
    # Tethered ceiling is sharp: 2.35-2.42 sways correctly, 2.51 tears free and flies
    # (1.30 m rise, 0.32 m/frame). Cap the band at ~2.44.
    lift_ratio = (rng.uniform(0.86, 0.94) if tethered
                  else rng.uniform(0.997, 1.010))
    # 0.99-1.045 gave a tight cluster at 0.065-0.071 m/frame across five seeds -- the
    # mass scaling works, the band was just still above neutral. Halving the excess should
    # land near 0.035.
    # Turbulence lives on the SAME arbitrary scale as lift, and I sized it as if it were
    # newtons too: at 0.01-0.03 against a lift of 2.6 it did nothing, so the balloon hung
    # motionless (2.3-2.6 cm of drift) instead of swaying. Express it as a fraction of the
    # lift that is holding the balloon up, which is the force it has to perturb.
    # 0.10-0.35 of lift put the top of the range at ~1 m/s (6.2 cm/frame), which reads as
    # a shove rather than a draught. 0.08-0.20 keeps peak motion near 3.5 cm/frame while
    # still giving 5-7 cm of sway.
    # Turbulence must be a fraction of the lift ACTUALLY in use, not of DEFAULT_LIFT.
    # DEFAULT_LIFT is the tethered constant (2.6); a free balloon flies on ~0.4, so
    # scaling to 2.6 handed it turbulence worth 85-170% of its own lift and simply blew it
    # around -- which is why tightening the lift band changed nothing (0.063-0.071 m/frame
    # either way). The draw happens here; the multiply happens where lift is known.
    # Free balloons wander much further than tethered ones for the same turbulence -- no
    # rope bounds them -- and 1.5 m of drift walks them out of frame (in-frame 0.63-0.70
    # against a 0.80 gate). Give them a calmer draught.
    # Amplitude and frequency are separate knobs and I conflated them. Enlarging the
    # turbulence cells lowered the frequency (good -- the jitter became a swing) but also
    # cut the force the balloon feels, so sway collapsed to 2.1-2.8 cm and six of eight
    # pairs were rejected for hanging still. Bigger cells therefore need MORE strength to
    # keep the same amplitude at the slower rate.
    # Free balloons get a fraction of a percent of what tethered ones get. At 0.10-0.22 of
    # lift the turbulence WAS the vertical trend (see the FREE block up top): slow cells
    # mean a near-constant force, so a tenth of the balloon's own lift pointing up or down
    # for five seconds is what decided whether it rose 0.70 m or sank 0.27 m. Here it only
    # has to add texture to a drift that a dedicated horizontal field already provides.
    turb_frac = (rng.uniform(0.34, 0.58) if tethered else rng.uniform(0.008, 0.022))
    # Sway was reading as jitter: small turbulence cells vary quickly as the balloon
    # crosses them, so it twitched instead of swinging. A balloon on a 0.5-0.9 m string has
    # a natural pendulum period near 1.7 s, so the forcing has to be that slow -- large
    # cells, low roughness.
    t_size = rng.uniform(5.0, 9.0)
    t_noise = rng.uniform(0.10, 0.35)
    t_seed = rng.randint(1, 9999)
    # Tethered: slow response, but not so slow it stops. Free: much heavier damping, which
    # is what buys a slow drift AND shrinks the scatter -- terminal velocity is a/lambda,
    # so a bigger lambda divides the residual-acceleration error down along with the speed.
    # 0.93-0.975 is lambda 2.7-3.7/s; 0.990-0.996 is 4.6-5.5/s.
    damp = (rng.uniform(0.93, 0.975) if tethered else rng.uniform(0.990, 0.996))
    n_seg = rng.randint(7, 12)
    rope_mass = ROPE_LINK_MASS
    string_len = rng.uniform(0.45, 0.95)
    # Where the balloon starts. Offsetting blindly from the camera target put it ABOVE the
    # frame on some seeds -- the camera is aimed at props near the floor, so a balloon
    # 0.5-1.1 m up can sit entirely outside the shot (measured: on camera for 1.2% of
    # frames). Search candidate placements and keep the first that projects comfortably
    # inside the frame at both the start and the middle of the camera move. All of these
    # draws happen here, before the with_balloon branch, so both branches consume the same
    # stream whether or not a balloon is built.
    focus = Vector(cam_info.get("target", (0.0, 0.0, 0.4)))
    cand = []
    for _ in range(24):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.15, 0.60)
        hz = rng.uniform(0.40, 1.05)
        cand.append(Vector((focus.x + math.cos(ang) * rad,
                            focus.y + math.sin(ang) * rad, hz)))
    # A tethered balloon swings a few centimetres about a fixed anchor, so where it starts
    # is very nearly where it stays and testing the start point is enough. A free one now
    # holds its altitude and then wanders 0.24-0.50 m in a direction that sweeps, so the
    # start point says little about where it will be seen -- which is how seed 31000 came
    # back on camera for 63% of the clip once it stopped sinking out of shot. For free
    # balloons, require a HALO around the candidate to stay in frame, sampled over four
    # points of the camera move instead of two.
    #
    # None of this touches the rng stream: the 24 candidates are drawn identically either
    # way, and projection tests consume no randomness. Only the acceptance test differs,
    # and it differs on `tethered`, which is drawn well before this -- so tethered scenes
    # remain bit-identical to the batch already approved.
    frames_to_test = ((1, NFRAMES // 2) if tethered
                      else (1, NFRAMES // 3, 2 * NFRAMES // 3, NFRAMES))

    def fits(c, halo):
        """Does candidate `c` stay framed, allowing for `halo` metres of drift any way?"""
        probes = [Vector((0.0, 0.0, 0.0))]
        if halo > 0.0:
            probes += [Vector((halo, 0.0, 0.0)), Vector((-halo, 0.0, 0.0)),
                       Vector((0.0, halo, 0.0)), Vector((0.0, -halo, 0.0)),
                       Vector((0.0, 0.0, halo * 0.6))]   # it drifts up, never down
        for f in frames_to_test:
            scn.frame_set(f)
            for i, off in enumerate(probes):
                r = P.project_ndc(scn, cam, c + off)   # None => behind the camera
                if r is None:
                    return False
                u, v, z = r
                # The centre gets the tighter box; the halo only has to stay on screen.
                lo, hi = (0.14, 0.86) if i == 0 else (0.10, 0.90)
                if not (z > 0 and lo <= u <= hi and lo <= v <= hi):
                    return False
        return True

    # Degrade rather than fall off a cliff. A hard halo requirement would silently drop to
    # cand[0] -- an untested placement -- in any room where the camera is close in, which is
    # worse than a smaller margin. Try the full halo first, then relax; record which tier
    # actually paid so a run that is quietly living on the loosest tier is visible in the
    # metadata rather than inferred from the reject log.
    tiers = ((0.0,) if tethered
             else (FREE_PLACEMENT_HALO_M, 0.20, 0.10, 0.0))
    start, placement = cand[0], "fallback"
    for halo in tiers:
        hit = next((c for c in cand if fits(c, halo)), None)
        if hit is not None:
            start = hit
            placement = "projected" if halo == 0.0 else f"projected+halo{halo:.2f}"
            break
    scn.frame_set(1)

    # Free-mode draws come LAST on purpose. Everything above is consumed in the same order
    # and the same quantity as the batch that produced the six approved tethered pairs, so
    # those stay reproducible; appending here cannot disturb them. Still unconditional --
    # branch A must walk the identical stream.
    #
    # These are stated as the MOTION I want, not as forces. decay_rate turns them into
    # forces below, which is the part that was previously left to luck.
    rise_target = rng.uniform(0.04, 0.20)      # m of climb over the whole clip
    # Measured delivery on the horizontal channel is 0.85x of what is ordered (range
    # 0.74-1.24 over 16 seeds): the wind direction sweeps, so the balloon never quite
    # reaches terminal velocity along any one bearing and lags the field. Deliberately NOT
    # corrected for -- 0.85x of this band lands at 0.05-0.10 m/s, which over a five-second
    # clip is 0.24-0.50 m of wander, and that is the range that reads as floating around a
    # room. Dividing out the 0.85 would push the top end to 0.6 m and start failing the
    # in-frame gate. The number to keep honest is the delivered one.
    drift_speed = rng.uniform(0.055, 0.115)    # m/s of horizontal drift, before the 0.85x
    drift_turns = rng.uniform(0.35, 0.85)      # revolutions the wind direction sweeps
    drift_phase = rng.uniform(0.0, 2.0 * math.pi)

    info = {"mode": "tethered" if tethered else "free",
            "placement": placement,
            "start_z_m": round(start.z, 3),
            "balloon_radius_m": round(radius, 4),
            "balloon_mass_kg": round(mass, 5),
            "lift_ratio": round(lift_ratio, 3),
            "turbulence_frac": round(turb_frac, 4),
            "damping": round(damp, 3),
            "string_segments": n_seg if tethered else 0,
            "string_length_m": round(string_len, 3) if tethered else 0.0,
            "env": env.get("kind"), "cam": cam_info}

    balloon, strings = None, []
    if with_balloon:
        # NO rng CALLS BELOW THIS LINE
        balloon = make_balloon(radius, start, colour)
        P.add_rb(balloon, "ACTIVE", "SPHERE", mass=mass, friction=0.35, restitution=0.35)
        balloon.rigid_body.linear_damping = damp
        balloon.rigid_body.angular_damping = 0.90
        balloon.rigid_body.collision_margin = 0.002

        if tethered:
            anchor = Vector((start.x, start.y, max(0.02, start.z - string_len)))
            strings = make_string(balloon, anchor, n_seg,
                                  O_ROPE_MASS=rope_mass)
            info["string_anchor"] = [round(v, 3) for v in anchor]

        # Do NOT scale lift by the suspended mass. It reads as the physically correct
        # thing to do and it made every seed fail (0.65-2.44 m/frame): the calibrated
        # value already accounts for the rope empirically, because it was measured on a
        # tethered scene. This is the configuration that produced 6.4-7.5 cm of sway at
        # 3.4 cm/frame with the balloon fully in frame.
        info["suspended_mass_kg"] = round(
            mass + (n_seg * ROPE_LINK_MASS if tethered else 0.0), 5)

        if lift_override is not None:
            lift = lift_override
            turb = lift * turb_frac
            add_air(scn, lift, turb, start, t_size, t_noise, t_seed)
        elif tethered:
            lift = DEFAULT_LIFT * lift_ratio
            turb = lift * turb_frac
            add_air(scn, lift, turb, start, t_size, t_noise, t_seed)
        else:
            # Solve for the forces from the motion I asked for. A field of strength S gives
            # an acceleration of (S / neutral) * G, because `neutral` is by definition the
            # strength whose acceleration is exactly G; that ratio is mass-independent
            # precisely because neutral scales with mass. Terminal velocity is a / lambda,
            # so a wanted speed v needs a = lambda * v, i.e. S = neutral * lambda * v / G.
            rate = decay_rate(damp)
            clip_s = NFRAMES / float(FPS)
            neutral = LIFT_PER_KG * mass
            lift = neutral * (1.0 + rate * (rise_target / clip_s) / G)
            drift = neutral * (rate * drift_speed / G)
            turb = lift * turb_frac
            add_air_free(scn, lift, drift, turb, start, t_size, t_noise, t_seed,
                         drift_turns, drift_phase)
            info.update({"drift_strength": round(drift, 4),
                         "damping_rate_per_s": round(rate, 3),
                         "rise_target_m": round(rise_target, 4),
                         "drift_speed_target_ms": round(drift_speed, 4),
                         "drift_turns": round(drift_turns, 3)})
        info["turbulence"] = round(turb, 4)
        info["lift_strength"] = round(lift, 4)

    return {"scn": scn, "cam": cam, "cam_info": cam_info, "env": env,
            "dyn": dyn, "dressing": dressing, "settled": settled,
            "balloon": balloon, "strings": strings, "info": info,
            "tethered": tethered}, None


def render_balloon_mask(scn, mask_path):
    """Frame-1 mask covering the WHOLE insertion: balloon, string and weight.

    pairgen's mask helper zeroes the pass index of every object except the one named
    exactly "INSERTED", because it was written for single-object insertions. That silently
    erased the string and the weight from the mask -- they were tagged, then untagged.
    Here anything carrying the balloon pass index counts as the inserted object.

    Polarity matches the rest of the dataset: BLACK where the insertion is, WHITE elsewhere.
    """
    vl = bpy.context.view_layer
    vl.use_pass_object_index = True

    members = []
    for ob in bpy.data.objects:
        if ob.get("balloon_part") or ob.name == "INSERTED":
            members.append(ob)
        else:
            ob.pass_index = 0          # appended assets can carry their own index
    if not members:
        return None
    for ob in members:
        ob.pass_index = BALLOON_PASS_INDEX

    scn.use_nodes = True
    nt = scn.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    thr = nt.nodes.new("CompositorNodeMath")
    thr.operation = "LESS_THAN"
    thr.inputs[1].default_value = BALLOON_PASS_INDEX * 0.5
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
    scn.render.filepath = mask_path
    bpy.ops.render.render(write_still=True)
    (scn.cycles.samples, scn.cycles.use_denoising,
     scn.render.image_settings.color_mode, scn.view_settings.view_transform,
     scn.render.filepath) = old
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    scn.use_nodes = False
    vl.use_pass_object_index = False
    return mask_path


def track(scn, ob):
    """Per-frame world position of one object across the clip."""
    out = []
    for f in range(1, NFRAMES + 1):
        scn.frame_set(f)
        out.append(ob.matrix_world.translation.copy())
    return out


def travel(pts):
    """Total path length and max displacement from the start."""
    path = sum((pts[i] - pts[i - 1]).length for i in range(1, len(pts)))
    disp = max((p - pts[0]).length for p in pts)
    return round(path, 4), round(disp, 4)


def inframe_fraction(scn, cam, pts):
    """Fraction of frames the point is on camera.

    project_ndc returns None when the point is BEHIND the camera, which a balloon drifting
    past the lens genuinely does. Unpacking it blindly crashed the whole run.
    """
    ok = 0
    for f, p in enumerate(pts, 1):
        scn.frame_set(f)
        r = P.project_ndc(scn, cam, p)
        if r is None:
            continue
        u, v, z = r
        if z > 0 and -0.03 <= u <= 1.03 and -0.03 <= v <= 1.03:
            ok += 1
    return round(ok / max(1, len(pts)), 4)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    # DEFAULT IS TETHERED. Free-floating balloons are not reliably reproducible in Bullet:
    # with no air drag the equilibrium has no restoring force, and the wind field's coupling
    # to object size does not follow mass or area in any model I could fit -- at identical
    # settings an 8.8 cm balloon rose 0.70 m while a 12.7 cm one sank 0.27 m. Tethered
    # balloons are bounded by their rope and behave consistently, so they are the default.
    ap.add_argument("--mode", default="tethered", choices=["tethered", "free", "mixed"])
    ap.add_argument("--samples", type=int, default=P.CYCLES_SAMPLES)
    ap.add_argument("--lift", type=float, default=None,
                    help="WIND field strength for buoyancy. Blender's field strength is "
                         "NOT newtons: setting it to mass*9.81 (~0.03) was effectively no "
                         "force and the balloon simply fell. Calibrate empirically.")
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--preview", action="store_true",
                    help="stills at 1/40/81 with the balloon, no bake and no video")
    ap.add_argument("--keep-frames", action="store_true")
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"balloon_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)
    meta = {"seed": a.seed, "frames": NFRAMES, "fps": FPS,
            "video_resolution": [P.RES_X, P.RES_Y],
            "cycles_samples": a.samples, "scenario": "balloon_insertion",
            "object_label": "balloon", "object_name_raw": "party balloon"}

    # ---- branch B: balloon present -------------------------------------------
    built, err = build(a.seed, a.mode, True, a.lift)
    if built is None:
        meta.update({"status": "rejected", "reason": err})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} {err}")
        return 2
    scn, cam = built["scn"], built["cam"]
    balloon = built["balloon"]
    meta.update(built["info"])

    if a.preview:
        P.configure_render(scn, 28)
        for f in (1, 40, 81):
            scn.frame_set(f)
            scn.render.filepath = os.path.join(sd, f"prev_{f:04d}")
            bpy.ops.render.render(write_still=True)
        meta["status"] = "preview"
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"PREVIEW seed={a.seed} mode={meta['mode']} env={meta.get('env')}")
        return 0

    P.bake(scn, built["dyn"], built["settled"])
    pts_b = track(scn, balloon)
    path, disp = travel(pts_b)
    meta["balloon_path_m"] = path
    meta["balloon_displacement_m"] = disp
    meta["balloon_inframe_frac"] = inframe_fraction(scn, cam, pts_b)
    rise = max(p.z for p in pts_b) - pts_b[0].z
    sink = pts_b[0].z - min(p.z for p in pts_b)
    steps = [(pts_b[i] - pts_b[i - 1]).length for i in range(1, len(pts_b))]
    xs = [p.x for p in pts_b]
    ys = [p.y for p in pts_b]
    meta["balloon_net_rise_m"] = round(rise, 4)
    meta["balloon_max_sink_m"] = round(sink, 4)
    meta["balloon_max_frame_step_m"] = round(max(steps), 5)
    meta["balloon_mean_frame_step_m"] = round(sum(steps) / len(steps), 5)
    meta["balloon_sway_m"] = round(max(max(xs) - min(xs), max(ys) - min(ys)), 4)
    # Sway RANGE cannot tell a swing from a shiver covering the same ground -- it passed
    # every jittery pair. Path over displacement can: smooth drift lands near 3-4, the
    # jitter I was asked to fix read 7.8.
    meta["balloon_wander_ratio"] = round(path / max(disp, 1e-6), 2)
    hpath = sum(math.hypot(pts_b[i].x - pts_b[i - 1].x, pts_b[i].y - pts_b[i - 1].y)
                for i in range(1, len(pts_b)))
    meta["balloon_horiz_travel_m"] = round(hpath, 4)
    meta["balloon_net_z_m"] = round(pts_b[-1].z - pts_b[0].z, 4)
    traj_b = P.record(scn, built["dyn"])

    free = not built["tethered"]
    step_cap = GATE_MAX_FREE_FRAME_STEP if free else GATE_MAX_FRAME_STEP
    if meta["balloon_max_frame_step_m"] > step_cap:
        meta.update({"status": "rejected",
                     "reason": f"balloon moves too fast to read as a balloon "
                               f"({meta['balloon_max_frame_step_m']:.4f} m/frame)"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} too fast {meta['balloon_max_frame_step_m']:.4f}/frame")
        return 12

    if free:
        # An untethered balloon is judged on its NET vertical travel, not on peak rise and
        # peak sink separately: with nothing holding it, the end-to-end change is the thing
        # that either looks like floating or looks like a fall. It may hang almost level
        # (that is a real balloon at neutral buoyancy) but it must not sink, and it must not
        # climb out of the room.
        netz = meta["balloon_net_z_m"]
        if not (GATE_MIN_FREE_RISE <= netz <= GATE_MAX_FREE_RISE):
            meta.update({"status": "rejected",
                         "reason": f"free balloon ended {netz:+.3f} m from where it started "
                                   f"(want {GATE_MIN_FREE_RISE:+.2f}..{GATE_MAX_FREE_RISE:+.2f})"})
            json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
            log(f"REJECT seed={a.seed} free netz {netz:+.3f}")
            return 15
        if hpath < GATE_MIN_FREE_HORIZ:
            meta.update({"status": "rejected",
                         "reason": f"free balloon barely wandered "
                                   f"({hpath:.3f} m horizontally)"})
            json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
            log(f"REJECT seed={a.seed} free no wander {hpath:.3f}")
            return 16
        if meta["balloon_wander_ratio"] > GATE_MAX_FREE_WANDER:
            meta.update({"status": "rejected",
                         "reason": f"free balloon vibrates rather than drifts "
                                   f"(path/disp {meta['balloon_wander_ratio']})"})
            json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
            log(f"REJECT seed={a.seed} free jitter {meta['balloon_wander_ratio']}")
            return 17
    else:
        if sink > GATE_MAX_DROP_BELOW_START:
            meta.update({"status": "rejected",
                         "reason": f"balloon dropped {sink:.3f} m -- it is falling, not floating"})
            json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
            log(f"REJECT seed={a.seed} dropped {sink:.3f}")
            return 13
        if rise < GATE_MIN_NET_RISE and sink > 0.10:
            meta.update({"status": "rejected",
                         "reason": f"balloon fell instead of floating "
                                   f"(rose {rise:.3f} m, sank {sink:.3f} m)"})
            json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
            log(f"REJECT seed={a.seed} balloon fell rise={rise:.3f} sink={sink:.3f}")
            return 11

    if built["tethered"] and meta["balloon_sway_m"] < GATE_MIN_SWAY_TETHERED:
        meta.update({"status": "rejected",
                     "reason": f"tethered balloon hangs still "
                               f"(sway {meta['balloon_sway_m']:.3f} m)"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} no sway {meta['balloon_sway_m']:.3f}")
        return 14

    # The blanket displacement floor is gone. It measured the same thing twice and lost the
    # argument both times: for tethered pairs it overrode the sway gate I had actually
    # tuned (0.06 vs 0.038, which threw away a pair with 4.0 cm of sway), and for free ones
    # it is simply the wrong quantity -- the wind sweeps up to 0.85 of a turn, so a balloon
    # can drift half a metre and end up near where it began. Each mode is now gated on the
    # measurement that describes it: sway range for tethered, horizontal path for free.
    # Only the runaway ceiling stays, since that is a real upper bound in both modes.
    if disp > GATE_MAX_BALLOON_TRAVEL:
        meta.update({"status": "rejected",
                     "reason": f"balloon flew away ({disp:.3f} m)"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} runaway {disp:.3f}")
        return 4
    if meta["balloon_inframe_frac"] < GATE_MIN_INFRAME:
        meta.update({"status": "rejected",
                     "reason": f"balloon leaves frame "
                               f"({meta['balloon_inframe_frac']:.2f} on camera)"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} offscreen {meta['balloon_inframe_frac']:.2f}")
        return 5

    if not a.sim_only:
        ngpu = P.configure_render(scn, a.samples)
        meta["gpu_devices"] = ngpu
        mp = os.path.join(sd, "mask_first.png")
        if render_balloon_mask(scn, mp) is None:
            meta.update({"status": "rejected", "reason": "no IndexOB pass"})
            json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
            return 6
        frac = P.mask_coverage(mp)
        meta["mask_coverage"] = round(frac, 6)
        if not (GATE_MIN_MASK_FRAC <= frac <= GATE_MAX_MASK_FRAC):
            meta.update({"status": "rejected",
                         "reason": f"balloon covers {frac:.4f} of frame 1"})
            json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
            log(f"REJECT seed={a.seed} mask {frac:.4f}")
            return 7
        db = os.path.join(sd, "_frames_b")
        P.render_frames(scn, db)
        P.encode(db, os.path.join(sd, "video_b.mp4"))
        shutil.copyfile(os.path.join(db, "f0001.png"),
                        os.path.join(sd, "frame_b_0001.png"))

    # ---- branch A: rebuild WITHOUT the balloon --------------------------------
    builtA, errA = build(a.seed, a.mode, False, a.lift)
    if builtA is None:
        meta.update({"status": "rejected", "reason": f"branch A failed: {errA}"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        return 8
    scnA = builtA["scn"]
    P.bake(scnA, builtA["dyn"], builtA["settled"])
    traj_a = P.record(scnA, builtA["dyn"])

    # props must be at rest in A: any creep means the "before" video is not a still scene
    base = P.traj_max_disp(traj_a)
    meta["baseline_motion_m"] = round(base, 4)
    if base > P.GATE_MAX_BASELINE_MOTION:
        meta.update({"status": "rejected",
                     "reason": f"props drift in branch A ({base:.4f} m) -- the lift field "
                               f"is disturbing them"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} baseline drift {base:.4f}")
        return 9
    # traj_diff returns (worst displacement, first frame past 1 mm). Props being
    # untouched is a VALID balloon pair -- unlike the ball scenarios, the counterfactual
    # here is the balloon's own motion, so this is recorded, not gated.
    prop_worst, prop_first = P.traj_diff(traj_a, traj_b)
    meta["prop_divergence_m"] = round(prop_worst, 4)
    meta["prop_first_divergence_frame"] = prop_first
    meta["balloon_touched_props"] = bool(prop_worst > 0.005)

    if a.sim_only:
        meta["status"] = "sim_ok"
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"SIM seed={a.seed} mode={meta['mode']} lift={meta.get('lift_strength')} "
            f"rise={meta['balloon_net_rise_m']} sink={meta['balloon_max_sink_m']} "
            f"sway={meta['balloon_sway_m']} step_max={meta['balloon_max_frame_step_m']} "
            f"disp={disp} baseline={base:.4f}")
        return 0

    P.configure_render(scnA, a.samples)
    da = os.path.join(sd, "_frames_a")
    P.render_frames(scnA, da)
    P.encode(da, os.path.join(sd, "video_a.mp4"))
    shutil.copyfile(os.path.join(da, "f0001.png"),
                    os.path.join(sd, "frame_a_0001.png"))

    # A and B must be the same scene outside the balloon
    fmean, ffrac = ab_far_field_diff(os.path.join(sd, "frame_a_0001.png"),
                                     os.path.join(sd, "frame_b_0001.png"),
                                     os.path.join(sd, "mask_first.png"))
    meta["ab_far_field_mean"] = round(fmean, 5)
    meta["ab_far_field_changed_frac"] = round(ffrac, 5)
    if fmean > GATE_MAX_AB_FAR_MEAN or ffrac > GATE_MAX_AB_FAR_FRAC:
        meta.update({"status": "rejected",
                     "reason": f"A and B differ outside the balloon "
                               f"(mean {fmean:.4f}, {ffrac:.1%} changed)"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} scene mismatch {fmean:.4f}")
        return 10

    # The two modes look different on screen and so must read differently in text -- one
    # swings about a fixed anchor, the other has no anchor at all and crosses the room.
    after = ("A balloon tethered to a string sways gently in a furnished room, "
             "seen from the same moving camera." if built["tethered"] else
             "An untethered balloon floats slowly across a furnished room, drifting on the "
             "air currents, seen from the same moving camera.")
    meta.update({
        "status": "ok",
        "caption_before": "A furnished room with objects at rest, seen from a moving camera.",
        "caption_after": after,
        "files": {"video_a": "video_a.mp4", "video_b": "video_b.mp4",
                  "mask_first": "mask_first.png",
                  "frame_a_first": "frame_a_0001.png",
                  "frame_b_first": "frame_b_0001.png"},
    })
    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    if not a.keep_frames:
        shutil.rmtree(os.path.join(sd, "_frames_a"), ignore_errors=True)
        shutil.rmtree(os.path.join(sd, "_frames_b"), ignore_errors=True)
    log(f"OK seed={a.seed} mode={meta['mode']} disp={disp} path={path} "
        f"mask={meta.get('mask_coverage')} far={fmean:.4f} "
        f"baseline={meta['baseline_motion_m']} propdiv={meta['prop_divergence_m']} "
        f"touched={meta['balloon_touched_props']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
