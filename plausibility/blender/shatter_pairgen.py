"""Counterfactual pairs: a ceramic object is inserted, falls, and shatters on the floor.

Branch A is the room as it is. Branch B is the same room, same camera move, with a mug or
plate or bowl or vase already in the air on frame 1 -- which then lands and breaks apart,
scattering shards that can strike the props. The insertion rewrites the physics of the
scene rather than merely adding an object to it.

    blender -b --python shatter_pairgen.py -- --seed 1 --out DIR

The fracture is Voronoi, implemented in fracture.py rather than taken from an add-on: the
pairing depends on branch B consuming ZERO randomness from the shared stream, and an
operator with its own RNG is exactly the hidden draw that desynchronised the first liquid
batch. Every value the fracture needs is drawn before the branch and passed in.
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
from balloon_pairgen import (track, travel, inframe_fraction,  # noqa: E402
                             new_constraint)
from liquid_pairgen import ab_far_field_diff            # noqa: E402

NFRAMES = P.NFRAMES
FPS = P.FPS
SHARD_PASS_INDEX = 198
CERAMIC_DENSITY = 2400.0        # kg/m^3, fired stoneware

# Bullet's breaking_threshold is an impulse per substep, not a force: a 5 kg body hanging on
# one constraint loads it at 49 N, which at 30 substeps and 16 fps is 49/480 ~ 0.10, and it
# breaks at 0.05 while holding at 100000. Impact impulse scales as mass x speed, so one
# coefficient should serve every object -- and measured across 4x mass and 2.5x drop height
# it does: 0.30 kg/0.9 m broke 65 of 71 bonds, 0.60 kg/1.2 m broke 57, 0.45 kg/1.5 m broke 67.
# Lowered from 0.0048 when bonding went from each shard's 4 nearest to every pair. More
# constraints share the same impact impulse, so each one sees less of it: bonds-broken fell
# from 0.70 to 0.40 on one seed and another stopped breaking altogether. The coefficient has
# to come down by roughly the ratio of bonds per shard.
BREAK_COEFF = 0.0026
# Floor on the threshold. The one case that blew up in calibration was the lightest object
# (0.15 kg) at a threshold of 0.0025, which threw shards 101 m -- Bullet's solver going
# unstable when the per-substep impulse budget approaches its own numerical noise. Nothing
# in the shipped size range needs a threshold below this.
BREAK_MIN = 0.0024

# Per-shard mass floor and the clearance shrink both exist to keep Bullet stable; see
# fracture.shrink_shard. Below ~8 g a fragment is light enough that ordinary contact
# impulses read as an explosion.
MIN_SHARD_MASS = 0.008         # kg
MIN_CELLS = 4
# Collision margin and clearance are one decision, not two -- and BOTH have to stay small
# enough to be invisible, which the zoomed framing made me get wrong. At 3 mm of clearance a
# thin seam was plainly visible down the side of the intact object on frame 1, before it had
# been dropped. Clearance only exists to stop UNBONDED neighbours starting in contact, so with
# every pair bonded (see bond_pairs below) it can drop to a fifth of a millimetre. Chasing the explosions I drove
# the margin down to 0.1 mm, which is the wrong direction: Bullet needs a real margin to build
# a stable contact manifold, and starved of one it leaves resting bodies trembling forever --
# measured at 0.0008-0.0022 m/frame through the last second and a half of the clip, which is
# the debris buzzing after it lands. A 0.6 mm margin gives solid contacts; clearance is then
# set to 3x that so neighbouring shards still begin genuinely separated. 1.8 mm is about half
# a pixel at the distance these objects sit, so the object still reads as whole in the air.
SHARD_MARGIN = 0.0004
SHARD_CLEARANCE = 0.0002
# Debris must come to REST, and damping is what bleeds off micro-motion the solver cannot
# resolve. But damping is NOT free during the break, contrary to what I first wrote here:
# raising it to 0.60/0.82 took settle from 0.0022 to 0.0002 m/frame and simultaneously cut
# bonds-broken from 0.92 to 0.85, from 0.88 to 0.63, and stopped one seed breaking at all.
# It removes exactly the energy the fracture needs.
#
# So it is keyframed instead: almost none while the object falls and breaks, full value once
# the pieces are down. The impact frame does not need the simulation to be known -- free fall
# gives t = sqrt(2h/g) -- so the ramp can be scheduled when the scene is built.
SHARD_LINEAR_DAMPING_FALL = 0.04
SHARD_ANGULAR_DAMPING_FALL = 0.10
SHARD_LINEAR_DAMPING = 0.92
SHARD_ANGULAR_DAMPING = 0.99
DAMP_RAMP_AFTER = 3            # frames past predicted impact before damping starts rising
DAMP_RAMP_SPAN = 5             # frames over which it reaches full value
DEACTIVATE_LINEAR = 0.09       # m/s
DEACTIVATE_ANGULAR = 0.45      # rad/s
# Set from two measured distributions, not from a target. Undamped debris trembles at
# 0.00078-0.00219 m/frame through the closing frames; with damping keyframed in after the
# break it is 0.00033-0.00061. This threshold sits in the gap, so it rejects every unfixed
# pair and passes every fixed one. For scale, a pixel is about 3.6 mm at the depth these
# objects sit: the old behaviour was 0.6 px/frame of visible buzz, the new one is 0.17 px.
GATE_MAX_SETTLE = 0.0007       # m/frame averaged over the closing frames

GATE_VOLUME_LO = 0.96          # shards must tile the original
GATE_VOLUME_HI = 1.06          # (the 16-neighbour cap can leave cells slightly large)
GATE_MIN_SHARD_FRAC = 0.80     # of the cells requested
GATE_MIN_BROKEN_FRAC = 0.35    # it has to visibly come apart
GATE_MAX_SCATTER = 1.50        # m from the impact point; beyond this is a solver explosion
GATE_MIN_SCATTER = 0.020       # m; below this nothing actually moved
GATE_BREAK_AIR_MARGIN = 2      # frames before impact that still counts as breaking early
GATE_MIN_INFRAME = 0.75
# Set from the MEASURED distribution, twice now. 0.0025 was inherited from the balloons,
# where a small distant balloon is a legitimate sample; a shatter has to be legible, so it
# went up. But 0.006 was an aspiration rather than a measurement and rejected the whole
# batch by margins of 0.0001-0.0004 -- the same hair-width discarding that cost good balloon
# pairs earlier. The placement fix is what actually makes objects bigger; this floor just
# has to sit under what placement can deliver.
# Third setting, and the last time I move it. 0.0025 came from the balloons; 0.006 was an
# aspiration that rejected an entire batch by hair-widths; this sits under what placement and
# per-shape scaling actually deliver, so mugs are not excluded as a whole class while bowls
# and plates pass. Legibility beyond this floor is a judgement to make from the video.
GATE_MIN_MASK_FRAC = 0.004
GATE_MAX_MASK_FRAC = 0.30
GATE_MAX_AB_FAR_MEAN = 0.02
GATE_MAX_AB_FAR_FRAC = 0.10

# Profiles are closed cross-sections revolved about Z: base radius, rim radius, height,
# wall. All four are watertight solids -- a Solidify shell is not a solid, and a non-solid
# does not fracture into solids either.
# Each shape carries its OWN scale band. A single shared band was a mistake: a mug's rim is
# 4.3 cm against a plate's 11.5 cm, so the same multiplier renders mugs about three times
# smaller on screen and they failed the mask gate as a class while plates passed. The bands
# below bring rim radius into a common 5.5-12 cm window, which keeps every object a plausible
# piece of tableware rather than scaling a mug to the size of a bucket to fill the frame.
SHAPES = {
    "mug":   dict(r_base=0.040, r_rim=0.043, h=0.088, wall=0.005, lo=1.25, hi=1.62),
    "bowl":  dict(r_base=0.035, r_rim=0.078, h=0.055, wall=0.005, lo=1.00, hi=1.40),
    "plate": dict(r_base=0.055, r_rim=0.115, h=0.022, wall=0.006, lo=1.00, hi=1.30),
    "vase":  dict(r_base=0.038, r_rim=0.052, h=0.150, wall=0.005, lo=1.30, hi=1.78),
}
GLAZES = [(0.82, 0.80, 0.74), (0.15, 0.22, 0.40), (0.60, 0.16, 0.13),
          (0.11, 0.30, 0.26), (0.75, 0.48, 0.13), (0.24, 0.24, 0.27)]


def log(m):
    print(f"[shatter] {m}", flush=True)


def make_ceramic(kind, scale, colour, inner_colour=(0.90, 0.88, 0.83)):
    """A watertight ceramic vessel, revolved from a closed profile.

    Returns (object, glaze_material, biscuit_material). The biscuit is the unglazed body
    that a break exposes; without it the shards are glazed on every face and read as
    plastic rather than pottery.
    """
    import bmesh
    s = SHAPES[kind]
    r_b, r_r = s["r_base"] * scale, s["r_rim"] * scale
    h, wall = s["h"] * scale, s["wall"] * scale
    t = min(wall, h * 0.3)

    bm = bmesh.new()
    segs = 40
    profile = [(r_b, 0.0), (r_r, h), (max(r_r - wall, r_r * 0.4), h),
               (max(r_b - wall, r_b * 0.4), t)]
    rings = []
    for pr, pz in profile:
        rings.append([bm.verts.new((pr * math.cos(2 * math.pi * i / segs),
                                    pr * math.sin(2 * math.pi * i / segs), pz))
                      for i in range(segs)])
    for a, b in zip(rings, rings[1:]):
        for i in range(segs):
            j = (i + 1) % segs
            bm.faces.new((a[i], a[j], b[j], b[i]))
    bm.faces.new(list(reversed(rings[0])))     # base disc
    bm.faces.new(rings[-1])                    # inner floor disc
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

    me = bpy.data.meshes.new(f"{kind}_mesh")
    bm.to_mesh(me)
    vol = abs(bm.calc_volume(signed=True))
    bm.free()

    ob = bpy.data.objects.new("INSERTED", me)
    bpy.context.collection.objects.link(ob)
    glaze = P.simple_material(f"Glaze_{kind}", colour, roughness=0.16)
    biscuit = P.simple_material(f"Biscuit_{kind}", inner_colour, roughness=0.88)
    ob.data.materials.append(glaze)
    return ob, glaze, biscuit, vol


def render_shard_mask(scn, mask_path):
    """Frame-1 mask covering every shard of the insertion.

    pairgen's helper keeps only the object literally named INSERTED, which after a fracture
    does not exist any more -- it has become thirty separate objects. Anything tagged as
    part of the insertion counts here. BLACK where inserted, WHITE elsewhere, matching the
    rest of the dataset.
    """
    vl = bpy.context.view_layer
    vl.use_pass_object_index = True
    members = []
    for ob in bpy.data.objects:
        if ob.get("shatter_part"):
            members.append(ob)
        else:
            ob.pass_index = 0
    if not members:
        return None
    for ob in members:
        ob.pass_index = SHARD_PASS_INDEX

    scn.use_nodes = True
    nt = scn.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    thr = nt.nodes.new("CompositorNodeMath")
    thr.operation = "LESS_THAN"
    thr.inputs[1].default_value = SHARD_PASS_INDEX * 0.5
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


def build(seed, with_object):
    """One scene. `with_object=False` is branch A and must draw NO randomness of its own."""
    import random
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_indoor(rng, lib)
    cam, cam_info = P.build_camera(rng, scn, env)
    # Tighter framing than the shared camera gives. Lengthening the lens rather than moving
    # the camera keeps build_camera's animated path intact -- the path is keyframed, and
    # rescaling every keyframe toward the target would be a far more invasive change for the
    # same result. The placement search reads the lens through project_ndc, so it adapts on
    # its own.
    cam_zoom = rng.uniform(1.30, 1.58)
    cam_base_lens = cam.data.lens
    cam.data.lens = cam_base_lens * cam_zoom
    cam_info["lens_zoom"] = round(cam_zoom, 3)
    dressing = P.place_dressing(rng, lib, env, rng.randint(4, 7), cam_info)
    dyn = P.place_interactables(rng, lib, env, rng.choice(["row", "cluster", "scatter"]))
    if not dyn:
        return None, "no props could be placed"
    # Props here must be able to TOPPLE. place_interactables is shared with the rolling-ball
    # scenarios and fits many props with a SPHERE collider, which is exactly wrong for this
    # one: a sphere has no preferred orientation, so once friction stops it rolling the visual
    # mesh rests at whatever angle it reached with no restoring torque. Measured on seed
    # 60003, a nudged prop settled leaning at 41.6 degrees -- decelerating smoothly, so not a
    # solver freeze, just a ball that cannot fall over -- with its mesh 5.4 cm through the
    # floor, because a sphere fitted to a tall object bounds it badly. Convert before the
    # pre-roll so they settle on their real hulls.
    for ob in dyn:
        if ob.rigid_body and ob.rigid_body.collision_shape == "SPHERE":
            ob.rigid_body.collision_shape = "CONVEX_HULL"
    clearance = P.min_camera_clearance(scn, cam, dressing) if dressing else 1e9
    if clearance < P.GATE_MIN_CAM_CLEARANCE:
        return None, f"camera grazes dressing ({clearance:.3f} m)"
    dyn = P.presettle(scn, dyn)
    if not dyn:
        return None, "no props survived the settle pre-roll"
    settled = P.snapshot_state(dyn)

    # ---- EVERY draw for the insertion happens HERE, on the shared stream ----------
    kind = rng.choice(["mug", "bowl", "plate", "vase"])
    # One draw either way, so the stream is unchanged; the band is per shape.
    scale = SHAPES[kind]["lo"] + rng.random() * (SHAPES[kind]["hi"] - SHAPES[kind]["lo"])
    colour = rng.choice(GLAZES)
    drop_h = rng.uniform(0.85, 1.55)
    # Four to eight pieces -- coarser again, for larger shards. A ceramic dropped once breaks
    # into a handful of large pieces --
    # thirty even fragments is what a hammer does, not a fall -- and heavier pieces are also
    # far kinder to the solver, since per-shard mass is what governs its stability.
    n_cells = rng.randint(4, 8)
    frac_seed = rng.randint(1, 999999)
    tilt = (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0, 6.283))
    bias_strength = rng.uniform(0.25, 0.45)
    # A ceramic that lands dead flat breaks less interestingly than one that catches a rim,
    # so nudge the drop point off the props rather than onto them and let the tilt decide.
    # The drop HEIGHT is searched alongside the position, not fixed first. Fixing it and
    # then hunting for a spot is what broke the first pilot: these cameras are aimed at
    # props on the floor, so a ceramic 1.3-1.5 m up is above the frame no matter where in
    # the room it is, every candidate failed, and the search fell back to an untested spot.
    # The object was then absent from frame 1 -- the one frame the mask is taken on -- and
    # the mask came back empty for half the batch.
    #
    # All the randomness is drawn here, before the branch, so both branches walk the same
    # stream regardless of which candidate wins.
    focus = Vector(cam_info.get("target", (0.0, 0.0, 0.4)))
    scn.frame_set(1)
    cam_pos = cam.matrix_world.translation.copy()
    prop_pts = [Vector(o.matrix_world.translation) for o in dyn]

    # Two kinds of candidate, because they buy different things.
    #
    # Near the camera: apparent size is what makes a shatter legible, and it is governed by
    # DISTANCE far more than by scale. The first pilot placed everything around the camera's
    # target, i.e. always at full scene depth, and a bowl came back covering 0.29% of the
    # frame -- a few dozen pixels, with the shards reading as slivers. Sitting the object
    # 55-80% of the way along the camera-to-target ray roughly doubles its linear size, which
    # quadruples the area, without needing an implausibly large piece of pottery.
    #
    # Over a prop: debris that strikes something is a stronger counterfactual than debris
    # landing on bare floor. Those spots are at scene depth and read smaller, so the search
    # tries them too rather than choosing one strategy for every seed.
    cand = []
    for _ in range(28):
        t = rng.uniform(0.28, 0.65)
        lat = rng.uniform(-0.28, 0.28)
        ang = rng.uniform(0, 2 * math.pi)
        hz = rng.uniform(0.60, 1.35)
        base = cam_pos.lerp(focus, t)
        side = Vector((-(focus - cam_pos).y, (focus - cam_pos).x, 0.0))
        side = side.normalized() if side.length > 1e-6 else Vector((1.0, 0.0, 0.0))
        p = Vector((base.x, base.y, 0.0)) + side * lat
        cand.append((p, hz))
    for _ in range(14):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.06, 0.22)
        hz = rng.uniform(0.60, 1.35)
        anchor = prop_pts[rng.randrange(len(prop_pts))] if prop_pts else focus
        cand.append((Vector((anchor.x + math.cos(ang) * rad,
                             anchor.y + math.sin(ang) * rad, 0.0)), hz))

    def fits(c, h):
        """Visible in the air on frame 1, and the debris field visible when it lands.

        Those are up to a metre apart vertically, so satisfying one says nothing about the
        other -- and frame 1 is non-negotiable, because the mask is taken there.
        """
        scn.frame_set(1)
        r = P.project_ndc(scn, cam, Vector((c.x, c.y, h)))
        if r is None:
            return False
        u, v, z = r
        if not (z > 0 and 0.08 <= u <= 0.92 and 0.08 <= v <= 0.92):
            return False
        # The impact point itself must be comfortably framed for the whole camera move.
        for f in (1, NFRAMES // 2, NFRAMES):
            scn.frame_set(f)
            rr = P.project_ndc(scn, cam, Vector((c.x, c.y, 0.05)))
            if rr is None:
                return False
            u, v, z = rr
            if not (z > 0 and 0.05 <= u <= 0.95 and 0.05 <= v <= 0.95):
                return False

        # The debris halo is judged far more loosely, and deliberately. Demanding that all
        # four lateral probes stay inside 5-95% of frame is an over-strict test that grows
        # stricter the CLOSER the object is -- a 0.28 m halo subtends a large angle at short
        # range -- so it rejected precisely the near-camera candidates added to make the
        # shatter legible, and fell back to distant ones every time. Measured result: the
        # object still covered only 0.30-0.59% of frame. Requiring most of the debris merely
        # to be ON screen keeps the framing honest without fighting the thing it is meant to
        # enable.
        for f in (1, NFRAMES):
            scn.frame_set(f)
            on = 0
            for probe in (Vector((c.x + 0.28, c.y, 0.05)),
                          Vector((c.x - 0.28, c.y, 0.05)),
                          Vector((c.x, c.y + 0.28, 0.05)),
                          Vector((c.x, c.y - 0.28, 0.05))):
                rr = P.project_ndc(scn, cam, probe)
                if rr is None:
                    continue
                u, v, z = rr
                if z > 0 and 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                    on += 1
            if on < 3:
                return False
        return True

    def apparent(c, h):
        """Rough on-screen width of the object at (c, h), in NDC units.

        The rim radius projected at frame 1. This is the quantity the mask gate actually
        measures, so it is the quantity the search should optimise.
        """
        scn.frame_set(1)
        a = P.project_ndc(scn, cam, Vector((c.x, c.y, h)))
        b = P.project_ndc(scn, cam, Vector((c.x + SHAPES[kind]["r_rim"] * scale, c.y, h)))
        if a is None or b is None:
            return 0.0
        return math.hypot(a[0] - b[0], a[1] - b[1])

    # Take the BEST fitting candidate, not the first. Thirty candidates were being generated
    # and then thrown away the moment one passed, which meant the winner was whatever the
    # stream happened to produce first -- typically at full scene depth. Two GPU batches were
    # rejected for objects covering 0.3-0.6% of frame while candidates three times larger sat
    # unexamined in the same list. Scoring costs two projections each and no randomness.
    # Back the zoom off rather than accept an untested placement. A longer lens is a narrower
    # field of view, so tightening the framing directly shrinks the set of positions that can
    # hold the object at frame 1 AND its debris field when it lands. At a fixed 1.30-1.58x,
    # five of the first nine production seeds exhausted all their candidates and fell back --
    # a failure the small pilots never surfaced. Try the drawn zoom first and widen only as
    # far as needed; a slightly wider shot is much better than an unframed one.
    ok, chosen_zoom = [], cam_zoom
    for z in (cam_zoom, cam_zoom * 0.88, cam_zoom * 0.76, 1.0):
        cam.data.lens = cam_base_lens * z
        ok = [(c, h) for c, h in cand if fits(c, h)]
        if ok:
            chosen_zoom = z
            break
    cam.data.lens = cam_base_lens * chosen_zoom
    cam_info["lens_zoom"] = round(chosen_zoom, 3)
    if ok:
        spot, drop_h = max(ok, key=lambda ch: apparent(*ch))
        placement = "projected"
        info_apparent = round(apparent(spot, drop_h), 4)
    else:
        spot, placement, info_apparent = cand[0][0], "fallback", 0.0
    scn.frame_set(1)

    info = {"object_kind": kind, "object_scale": round(scale, 3),
            "drop_height_m": round(drop_h, 3), "cells_requested": n_cells,
            "placement": placement, "apparent_rim_ndc": info_apparent,
            "env": env.get("kind"), "cam": cam_info}

    shards, bonds = [], []
    if with_object:
        # NO rng CALLS BELOW THIS LINE
        ob, glaze, biscuit, vol = make_ceramic(kind, scale, colour)
        ob.location = (spot.x, spot.y, drop_h)
        ob.rotation_euler = tilt
        mass = CERAMIC_DENSITY * vol
        info["object_volume_cm3"] = round(vol * 1e6, 2)
        info["object_mass_kg"] = round(mass, 4)

        # Cap the cell count by mass. Per-shard mass is what decides whether Bullet stays
        # stable: the calibration case that threw shards 101 m was the lightest object, and
        # a 0.14 kg plate cut into 32 cells gives 4.5 g fragments, well inside that regime.
        # This is arithmetic on values already drawn, not a new draw, so branch A is
        # unaffected -- it never builds the object at all.
        n_eff = max(MIN_CELLS, min(n_cells, int(mass / MIN_SHARD_MASS)))
        info["cells_effective"] = n_eff

        shards, vol0, vol1 = FR.fracture(
            ob, n_eff, seed=frac_seed,
            bias_to=(spot.x, spot.y, drop_h - 0.02), bias_strength=bias_strength,
            inner_material=biscuit, name_prefix="shard", tag="shatter_part")
        info["shards"] = len(shards)
        info["volume_kept"] = round(vol1 / max(vol0, 1e-12), 4)
        if not shards:
            return None, "fracture produced no shards"

        # Measured first, shrunk second: the conservation gate must see the cells as cut.
        for s in shards:
            FR.shrink_shard_clearance(s, SHARD_CLEARANCE)

        per = mass / len(shards)
        info["shard_mass_g"] = round(per * 1000.0, 2)
        for s in shards:
            # High friction because the shards ROLL. Cutting into 4-8 pieces makes each one a
            # large curved shell, and a curved shard resting on its convex side rocks and
            # creeps for a long time -- measured as 3 of 5 shards still moving through the
            # closing frames while the props were completely static (max 0.00002 m/frame), so
            # this is the shards' own rolling, not something pushing them. Bullet exposes no
            # rolling friction, so surface friction and angular damping have to do the work.
            P.add_rb(s, "ACTIVE", "CONVEX_HULL", mass=per, friction=0.94,
                     restitution=0.0)
            rb = s.rigid_body
            rb.collision_margin = SHARD_MARGIN
            rb.use_deactivation = True
            rb.deactivate_linear_velocity = DEACTIVATE_LINEAR
            rb.deactivate_angular_velocity = DEACTIVATE_ANGULAR
            # Free-fall time to the floor, so the ramp is scheduled without simulating.
            t_fall = math.sqrt(max(2.0 * drop_h / 9.81, 1e-6))
            f_impact = 1 + t_fall * FPS
            f_lo = min(NFRAMES - 1, int(f_impact + DAMP_RAMP_AFTER))
            f_hi = min(NFRAMES, f_lo + DAMP_RAMP_SPAN)
            for f, lin, ang in ((1, SHARD_LINEAR_DAMPING_FALL, SHARD_ANGULAR_DAMPING_FALL),
                                (f_lo, SHARD_LINEAR_DAMPING_FALL, SHARD_ANGULAR_DAMPING_FALL),
                                (f_hi, SHARD_LINEAR_DAMPING, SHARD_ANGULAR_DAMPING),
                                (NFRAMES, SHARD_LINEAR_DAMPING, SHARD_ANGULAR_DAMPING)):
                rb.linear_damping = lin
                rb.angular_damping = ang
                rb.keyframe_insert("linear_damping", frame=f)
                rb.keyframe_insert("angular_damping", frame=f)
            info["damp_ramp_frames"] = [f_lo, f_hi]

        v_impact = math.sqrt(2.0 * 9.81 * max(drop_h - 0.02, 0.05))
        threshold = max(BREAK_COEFF * mass * v_impact, BREAK_MIN)
        info["impact_speed_ms"] = round(v_impact, 3)
        info["breaking_threshold"] = round(threshold, 5)

        # Bond EVERY pair, not each shard's k nearest. That was necessary when a fracture
        # produced thirty cells -- bonding all of them gave nine constraints per body and the
        # solver threw pieces 27 metres. At 4-8 pieces the complete graph is 6-28 constraints
        # over 4-8 bodies, which is comfortable, and it means no pair of shards is in contact
        # at the start, so the visible clearance between them can go to almost nothing.
        bonds = FR.bond_pairs(shards, k=len(shards) - 1)
        for k, (i, j) in enumerate(bonds):
            mid = (FR.shard_centroid(shards[i]) + FR.shard_centroid(shards[j])) * 0.5
            e = new_constraint(f"bond_{k}", mid)
            rc = e.rigid_body_constraint
            rc.type = "FIXED"
            rc.object1 = shards[i]
            rc.object2 = shards[j]
            rc.disable_collisions = True
            rc.use_breaking = True
            rc.breaking_threshold = threshold
        info["bonds"] = len(bonds)

        rbw = scn.rigidbody_world
        if rbw is not None:
            # Denser than the balloon rope needed. Thirty-odd bonded bodies landing at
            # 4-5 m/s is a far stiffer problem than a hanging chain, and substeps are the
            # cheapest stability available.
            rbw.substeps_per_frame = max(P.SUBSTEPS, 60)
            rbw.solver_iterations = max(P.SOLVER_ITERS, 80)

    return {"scn": scn, "cam": cam, "cam_info": cam_info, "env": env,
            "dyn": dyn, "dressing": dressing, "settled": settled,
            "shards": shards, "bonds": bonds, "info": info,
            "spot": spot, "drop_h": drop_h}, None


def shatter_metrics(scn, shards, bonds):
    """Trajectory of the debris field: when it lands, when it breaks, how far it spreads."""
    scn.frame_set(1)
    start = [FR.shard_centroid(s) for s in shards]
    mid0 = sum(start, Vector()) / len(start)
    spread0 = sum((c - mid0).length for c in start) / len(start)
    d0 = [((start[i] - start[j]).length, i, j) for i, j in bonds]

    impact_f, break_f, series = None, None, []
    for f in range(1, NFRAMES + 1):
        scn.frame_set(f)
        cs = [FR.shard_centroid(s) for s in shards]
        mid = sum(cs, Vector()) / len(cs)
        spread = sum((c - mid).length for c in cs) / len(cs)
        minz = min(c.z for c in cs)
        series.append((f, spread, minz, mid.copy()))
        if impact_f is None and minz < 0.06:
            impact_f = f
        if break_f is None and spread > spread0 * 1.30:
            break_f = f

    # Does the debris actually come to REST? Bullet's sequential-impulse solver will happily
    # leave small bodies trembling on a surface forever, which reads as the pieces buzzing
    # after they land. Measure the mean per-frame movement of every shard over the closing
    # stretch of the clip: settled debris is near zero, jittering debris is not, and the
    # difference is invisible in any of the metrics above -- scatter and spread are both
    # end-state quantities and a shard vibrating in place does not move either of them.
    tail_start = max(2, NFRAMES - 24)
    prev, tail_steps = None, []
    for f in range(tail_start, NFRAMES + 1):
        scn.frame_set(f)
        cs = [FR.shard_centroid(s) for s in shards]
        if prev is not None:
            tail_steps.append(sum((cs[i] - prev[i]).length for i in range(len(cs)))
                              / len(cs))
        prev = cs
    settle = sum(tail_steps) / max(len(tail_steps), 1)
    settle_max = max(tail_steps) if tail_steps else 0.0

    scn.frame_set(NFRAMES)
    end = [FR.shard_centroid(s) for s in shards]
    broken = sum(1 for d, i, j in d0
                 if (end[i] - end[j]).length > d * 1.25 + 0.002)
    mid_end = sum(end, Vector()) / len(end)
    scatter = max((c - mid_end).length for c in end)
    return {"settle_mean_m_per_frame": round(settle, 6),
            "settle_max_m_per_frame": round(settle_max, 6),
            "spread_start": round(spread0, 4),
            "spread_end": round(series[-1][1], 4),
            "spread_ratio": round(series[-1][1] / max(spread0, 1e-9), 2),
            "impact_frame": impact_f, "break_frame": break_f,
            "bonds_broken": broken, "bonds_total": len(bonds),
            "broken_frac": round(broken / max(len(bonds), 1), 3),
            "scatter_m": round(scatter, 4),
            "centres": [s[3] for s in series]}


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=P.CYCLES_SAMPLES)
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--keep-frames", action="store_true")
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"shatter_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)
    meta = {"seed": a.seed, "frames": NFRAMES, "fps": FPS,
            "video_resolution": [P.RES_X, P.RES_Y], "cycles_samples": a.samples,
            "scenario": "ceramic_shatter_insertion", "object_label": "ceramic object"}

    def reject(reason, code, tag=None):
        meta.update({"status": "rejected", "reason": reason})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} {tag or reason}")
        return code

    built, err = build(a.seed, True)
    if built is None:
        return reject(err, 2)
    scn, cam = built["scn"], built["cam"]
    shards, bonds = built["shards"], built["bonds"]
    meta.update(built["info"])
    meta["object_name_raw"] = f"ceramic {built['info']['object_kind']}"

    # A fallback placement is an UNTESTED placement, and half the first pilot burned a full
    # render each on objects that were never in frame 1 at all. Fail here, before the GPU
    # is touched, rather than discovering it from an empty mask afterwards.
    if meta.get("placement") != "projected":
        return reject("no candidate placement kept the object in frame 1", 17,
                      "placement fallback")

    vk = meta.get("volume_kept", 0.0)
    if not (GATE_VOLUME_LO <= vk <= GATE_VOLUME_HI):
        return reject(f"shards do not tile the original (volume {vk:.3f})", 3,
                      f"volume {vk:.3f}")
    if len(shards) < GATE_MIN_SHARD_FRAC * meta["cells_requested"]:
        return reject(f"only {len(shards)} of {meta['cells_requested']} cells survived", 4,
                      f"shards {len(shards)}")

    P.bake(scn, built["dyn"], built["settled"])
    m = shatter_metrics(scn, shards, bonds)
    centres = m.pop("centres")
    meta.update(m)
    meta["inframe_frac"] = inframe_fraction(scn, cam, centres)
    traj_b = P.record(scn, built["dyn"])

    if m["scatter_m"] > GATE_MAX_SCATTER:
        return reject(f"shards exploded ({m['scatter_m']:.2f} m from the impact point) -- "
                      f"the solver went unstable, not a shatter", 5,
                      f"explosion {m['scatter_m']:.2f}m")
    if m["break_frame"] is None:
        return reject("the object never broke", 6, "never broke")
    if m["impact_frame"] is None:
        return reject("the object never reached the floor", 7, "never landed")
    if m["break_frame"] < m["impact_frame"] - GATE_BREAK_AIR_MARGIN:
        return reject(f"broke in mid-air (frame {m['break_frame']} vs impact "
                      f"{m['impact_frame']})", 8, "broke in air")
    if m["broken_frac"] < GATE_MIN_BROKEN_FRAC:
        return reject(f"barely came apart ({m['bonds_broken']}/{m['bonds_total']} bonds)", 9,
                      f"weak break {m['broken_frac']}")
    if m["scatter_m"] < GATE_MIN_SCATTER:
        return reject(f"debris did not move ({m['scatter_m']:.3f} m)", 10,
                      f"static {m['scatter_m']:.3f}")
    if m["settle_mean_m_per_frame"] > GATE_MAX_SETTLE:
        return reject(f"debris never settles ({m['settle_mean_m_per_frame']:.5f} m/frame "
                      f"through the closing frames)", 18,
                      f"jitter {m['settle_mean_m_per_frame']:.5f}")
    if meta["inframe_frac"] < GATE_MIN_INFRAME:
        return reject(f"the object leaves frame ({meta['inframe_frac']:.2f} on camera)", 11,
                      f"offscreen {meta['inframe_frac']:.2f}")

    if not a.sim_only:
        meta["gpu_devices"] = P.configure_render(scn, a.samples)
        mp = os.path.join(sd, "mask_first.png")
        if render_shard_mask(scn, mp) is None:
            return reject("no IndexOB pass", 12)
        frac = P.mask_coverage(mp)
        meta["mask_coverage"] = round(frac, 6)
        if not (GATE_MIN_MASK_FRAC <= frac <= GATE_MAX_MASK_FRAC):
            return reject(f"object covers {frac:.4f} of frame 1", 13, f"mask {frac:.4f}")
        db = os.path.join(sd, "_frames_b")
        P.render_frames(scn, db)
        P.encode(db, os.path.join(sd, "video_b.mp4"))
        shutil.copyfile(os.path.join(db, "f0001.png"),
                        os.path.join(sd, "frame_b_0001.png"))

    builtA, errA = build(a.seed, False)
    if builtA is None:
        return reject(f"branch A failed: {errA}", 14)
    scnA = builtA["scn"]
    P.bake(scnA, builtA["dyn"], builtA["settled"])
    traj_a = P.record(scnA, builtA["dyn"])
    base = P.traj_max_disp(traj_a)
    meta["baseline_motion_m"] = round(base, 4)
    if base > P.GATE_MAX_BASELINE_MOTION:
        return reject(f"props drift in branch A ({base:.4f} m)", 15,
                      f"baseline drift {base:.4f}")

    prop_worst, prop_first = P.traj_diff(traj_a, traj_b)
    meta["prop_divergence_m"] = round(prop_worst, 4)
    meta["prop_first_divergence_frame"] = prop_first
    meta["shards_hit_props"] = bool(prop_worst > 0.005)

    if a.sim_only:
        meta["status"] = "sim_ok"
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"SIM seed={a.seed} {meta['object_kind']} shards={len(shards)} "
            f"settle={meta['settle_mean_m_per_frame']:.5f}/{meta['settle_max_m_per_frame']:.5f} "
            f"vol={vk:.3f} impact={m['impact_frame']} break={m['break_frame']} "
            f"broken={m['broken_frac']} scatter={m['scatter_m']} "
            f"inframe={meta['inframe_frac']} baseline={base:.4f}")
        return 0

    P.configure_render(scnA, a.samples)
    da = os.path.join(sd, "_frames_a")
    P.render_frames(scnA, da)
    P.encode(da, os.path.join(sd, "video_a.mp4"))
    shutil.copyfile(os.path.join(da, "f0001.png"),
                    os.path.join(sd, "frame_a_0001.png"))

    fmean, ffrac = ab_far_field_diff(os.path.join(sd, "frame_a_0001.png"),
                                     os.path.join(sd, "frame_b_0001.png"),
                                     os.path.join(sd, "mask_first.png"))
    meta["ab_far_field_mean"] = round(fmean, 5)
    meta["ab_far_field_changed_frac"] = round(ffrac, 5)
    if fmean > GATE_MAX_AB_FAR_MEAN or ffrac > GATE_MAX_AB_FAR_FRAC:
        return reject(f"A and B differ outside the object (mean {fmean:.4f})", 16,
                      f"scene mismatch {fmean:.4f}")

    kind = built["info"]["object_kind"]
    meta.update({
        "status": "ok",
        "caption_before": "A furnished room with objects at rest, seen from a moving camera.",
        "caption_after": (f"A ceramic {kind} falls to the floor of a furnished room and "
                          f"shatters into pieces, seen from the same moving camera."),
        "files": {"video_a": "video_a.mp4", "video_b": "video_b.mp4",
                  "mask_first": "mask_first.png",
                  "frame_a_first": "frame_a_0001.png",
                  "frame_b_first": "frame_b_0001.png"},
    })
    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    if not a.keep_frames:
        shutil.rmtree(os.path.join(sd, "_frames_a"), ignore_errors=True)
        shutil.rmtree(os.path.join(sd, "_frames_b"), ignore_errors=True)
    log(f"OK seed={a.seed} {kind} shards={len(shards)} broken={m['broken_frac']} "
        f"scatter={m['scatter_m']} mask={meta['mask_coverage']:.6f} "
        f"far={fmean:.4f} baseline={base:.4f} propdiv={meta['prop_divergence_m']} "
        f"hit={meta['shards_hit_props']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
