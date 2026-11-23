"""liquid_pairgen.py -- counterfactual pair where the insertion is a MUG under a pour.

  video_a  a pot pours; the stream lands on the table and spreads
  video_b  identical scene and camera, but a mug is inserted where the stream lands,
           so the liquid is caught and fills it instead
  mask_first.png  black mug on white, frame 1 (the mug is a solid, so the mask is exact)

Verified beforehand: Mantaflow is deterministic (40/40 frames identical across two
bakes of the same scene) and the obstacle only perturbs the liquid AFTER contact
(identical until frame 5), so the pair is genuinely counterfactual.

Liquid is CPU-baked and refraction is slow to render, so this is deliberately a
small-batch generator, not a 500-pair pipeline.

  blender -b -noaudio --factory-startup --python liquid_pairgen.py -- \
      --seed 1 --out DIR [--res 96] [--samples 96] [--sim-only]
"""
import argparse
import atexit
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RES_X, RES_Y = 832, 480
NFRAMES = 81
FPS = 16
# Per-PROCESS cache root. It used to be keyed on seed+branch alone, so two tasks that
# landed on the same node with the same seed shared /scratch/.../p3100b and silently
# clobbered each other's bake: two sweep configs with different inflow and pour length
# returned bit-identical results, which read as "the parameter does nothing".
CACHE_ROOT = os.path.join("/scratch/sam_motamed/liqcache", f"run{os.getpid()}")
atexit.register(lambda: shutil.rmtree(CACHE_ROOT, ignore_errors=True))
MUG_PASS_INDEX = 199
# Pot assets that cannot pour correctly. 'Kettle' is a near-spherical body with the handle
# on top and a spout that barely protrudes (reach/body-radius 1.22, the lowest in the
# pool), so the spout finder lands on the body's equator, the tilt axis is arbitrary and it
# pours over the side. It also occludes the cup: mask coverage median 0.0064 against
# >=0.0112 for every other asset. Not tunable -- the geometry gives nothing to orient on.
POT_BLOCKLIST = {"kettle"}          # matched case-insensitively against the full name
# The table top stays at z=0 -- the fluid setup is all measured from it -- so the room
# floor drops instead, which turns the slab-on-the-ground into a table at normal height
# without touching the simulation. The span is what the camera has to fit inside.
TABLE_H = 0.72
# A Mantaflow domain with an EMPTY liquid mesh evaluates to its own cube, and a cube has
# eight vertices -- not zero. Testing `len(verts) == 0` therefore never fired and the box
# rendered on every frame (meta showed domain_empty_frames = 0 while the box was plainly
# visible at frame 1). Anything at or below this count has nothing worth showing.
DOMAIN_CUBE_VERTS = 8
ROOM_SPAN = 3.8
ROOM_MARGIN = 0.35              # keep the camera this far off the walls

GATE_MIN_DIVERGENCE = 0.01      # m, liquid centre-of-mass shift between A and B
GATE_MIN_MASK_FRAC = 0.004
GATE_MAX_MASK_FRAC = 0.35
# Retention and spread have to be gated TOGETHER. Retention alone read 1.07 ("full cup")
# on clips where the entire table was submerged under a sheet of water -- the cup was full
# because everything was. Spread is what separates the two: ~0.22 m was the whole table,
# a puddle around the cup is under ~0.15 m.
GATE_MAX_LIQUID_SPREAD = 0.16   # m, half-extent of the liquid at the last frame
GATE_MIN_RETAINED = 0.45        # cup at least ~half full at the end of the clip
# Fraction of the liquid surface allowed to touch the domain's side walls. Above this the
# puddle's outline is the domain box, not the fluid, and it renders as a hard rectangle.
GATE_MAX_CLIPPED = 0.02
# Frame 1 of A and of B must be the same picture outside the mug. The bug this catches
# measured 0.05-0.23 mean / 0.78-0.99 changed; the mug's own shadow leaks only a little
# past the dilated mask, so these thresholds sit in a wide empty gap between the two.
GATE_MAX_AB_FAR_MEAN = 0.02
GATE_MAX_AB_FAR_FRAC = 0.10


def log(m):
    print(f"[liquid] {m}", flush=True)


def water_material():
    mat = bpy.data.materials.new("Water")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    gl = nt.nodes.new("ShaderNodeBsdfGlass")
    gl.inputs["IOR"].default_value = 1.333          # water
    gl.inputs["Roughness"].default_value = 0.0
    gl.inputs["Color"].default_value = (0.82, 0.91, 0.95, 1.0)
    nt.links.new(gl.outputs[0], out.inputs["Surface"])
    return mat


def simple_mat(name, rgb, rough=0.5, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    return mat


ASSET_INDEXES = ("index_vetted.json", "index_stage2.json", "index_stage3.json",
                 "index_inserters_vetted.json")


BUILD_ROOT = "/scratch/sam_motamed/vidpairs"
SHARED_ROOT = os.path.expanduser("~/vidpairs")


def load_assets():
    """Load the asset indexes, remapping paths off node-local /scratch.

    Every one of the 579 entries was recorded as /scratch/... when the library was built
    on hala. /scratch is node-local, so on any other node those files do not exist and an
    existence filter silently discards the whole library -- which is why the pot fell back
    to a primitive cylinder. pairgen.py already remaps; this did not.
    """
    recs = []
    for f in ASSET_INDEXES:
        p = os.path.join(SHARED_ROOT, "assets", f)
        if os.path.exists(p):
            try:
                recs += json.load(open(p))
            except Exception:
                pass
    out = []
    for r in recs:
        pa = r.get("path") or ""
        if pa.startswith(BUILD_ROOT + "/"):
            pa = SHARED_ROOT + pa[len(BUILD_ROOT):]
        if pa and os.path.exists(pa):
            r = dict(r)
            r["path"] = pa
            out.append(r)
    return out


def solve_pour_point(ob, tilt_deg, sectors=36):
    """Pick a tilt, and the point the pot will actually pour from.

    Three topology heuristics failed in a row, each plausible on paper:
      furthest vertex from the axis  -> the HANDLE on most watering cans
      lowest vertex at full tilt     -> the body's rim, which on a can dips below the spout
      smallest boundary loop         -> a sprinkler-rose hole, or a rivet

    So stop inferring which feature is the spout. A tilted vessel pours from whichever
    point is physically LOWEST, whatever that point happens to be modelled as. Try candidate
    tilt axes, and for each ask where the pot's lowest point ends up; keep the tilt whose
    lowest point sticks out furthest horizontally, since that is pouring over a lip or spout
    rather than dribbling off the middle of the base.

    Returns (tilt_quaternion, pour_point_local_rotated, horizontal_direction).
    """
    from mathutils import Quaternion
    vs = [v.co for v in ob.data.vertices]
    if not vs:
        return None, None, None
    cx = sum(v.x for v in vs) / len(vs)
    cy = sum(v.y for v in vs) / len(vs)

    # Identify the SPOUT as a feature first. Scoring "whichever point ends up lowest" chose
    # the body's base rim, because on a kettle tilted 55 degrees the wide body's bottom
    # corner reaches further out than the short spout does -- the emitter marker showed it
    # sitting 3 mm off the base corner while the spout pointed up and away.
    #
    # On both kettles and watering cans the handle arcs ABOVE the body and the base rim sits
    # BELOW it, so the spout is the furthest-reaching point in the middle height band.
    z_lo = min(v.z for v in vs)
    z_hi = max(v.z for v in vs)
    h = max(z_hi - z_lo, 1e-6)
    band = [v for v in vs if z_lo + 0.20 * h <= v.z <= z_lo + 0.78 * h] or vs
    tip = max(band, key=lambda v: math.hypot(v.x - cx, v.y - cy))
    d = Vector((tip.x - cx, tip.y - cy, 0.0))
    if d.length < 1e-6:
        d = Vector((1.0, 0.0, 0.0))
    d.normalize()

    # Tilt about the horizontal axis perpendicular to the spout, in whichever of the two
    # signs actually LOWERS the spout rather than lifting it.
    axis = Vector((-d.y, d.x, 0.0)).normalized()
    best = None
    for sign in (1.0, -1.0):
        q = Quaternion(axis, sign * math.radians(tilt_deg))
        p = q.to_matrix() @ tip
        if best is None or p.z < best[1].z:
            best = (q, p.copy())
    q, pour = best
    return q, pour, d


def find_spout_opening(ob):
    """The spout's actual opening: the smallest boundary loop in the mesh.

    Water leaves a vessel through a HOLE, and these assets have their holes modelled: a
    watering can has a wide fill opening on top and a narrow one at the spout tip. Picking
    extreme vertices -- by distance from the axis, or by lowest point at tilt -- kept
    landing on the handle or on the body's rim, because on a can tilted 55 degrees the wide
    top rim dips lower than the spout does. Find the boundary loops instead and take the
    smallest: that is the spout by construction, not by heuristic.

    Returns (centre, direction, radius) in local space, or None if the mesh is closed.
    """
    me = ob.data
    if not me.polygons:
        return None
    # boundary edges belong to exactly one face
    from collections import defaultdict
    ecount = defaultdict(int)
    for p in me.polygons:
        for ek in p.edge_keys:
            ecount[ek] += 1
    bedges = [ek for ek, c in ecount.items() if c == 1]
    if not bedges:
        return None
    adj = defaultdict(list)
    for a, b in bedges:
        adj[a].append(b)
        adj[b].append(a)
    seen, loops = set(), []
    for start in adj:
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in adj[v]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        if len(comp) >= 4:
            loops.append(comp)
    if not loops:
        return None

    vs = me.vertices
    best = None
    for comp in loops:
        pts = [vs[i].co for i in comp]
        c = sum(pts, Vector()) / len(pts)
        rad = sum((p - c).length for p in pts) / len(pts)
        if best is None or rad < best[2]:
            best = (comp, c, rad)
    comp, c, rad = best
    cx = sum(v.co.x for v in vs) / len(vs)
    cy = sum(v.co.y for v in vs) / len(vs)
    d = Vector((c.x - cx, c.y - cy, 0.0))
    if d.length < 1e-6:
        d = Vector((1.0, 0.0, 0.0))
    return c.copy(), d.normalized(), rad


def find_spout(ob, tilt_deg=55.0, sectors=32):
    """Which way does this vessel actually pour?

    "Furthest vertex from the vertical axis" is wrong for most of this asset pool: on a
    watering can the HANDLE sticks out further than the spout, so the emitter was placed
    on the handle and the stream left from the back of the can. That is the "pouring from
    the wrong side of the pot" defect, and picking the horizontal extreme cannot avoid it.

    Water leaves a tilted vessel at the LOWEST point of its opening. So: sweep candidate
    directions, take each one's outermost vertex, tilt the pot about the axis that
    candidate implies, and keep whichever tip ends up lowest. That is where the water
    would actually run. Handles are also excluded outright by ignoring the top of the
    object, since a hoop handle sits above the body while a spout does not.
    """
    from mathutils import Quaternion
    vs = [v.co for v in ob.data.vertices]
    if not vs:
        return None, None
    cx = sum(v.x for v in vs) / len(vs)
    cy = sum(v.y for v in vs) / len(vs)
    z_lo = min(v.z for v in vs)
    z_hi = max(v.z for v in vs)
    # drop the top quarter: that is where hoop handles live
    cap = z_lo + 0.75 * (z_hi - z_lo)
    pool = [v for v in vs if v.z <= cap] or vs

    best = None
    for i in range(sectors):
        a = 2.0 * math.pi * i / sectors
        d = Vector((math.cos(a), math.sin(a), 0.0))
        tip = max(pool, key=lambda v: (v.x - cx) * d.x + (v.y - cy) * d.y)
        horiz = Vector((tip.x - cx, tip.y - cy, 0.0))
        if horiz.length < 1e-6:
            continue
        dirn = horiz.normalized()
        axis = Vector((-dirn.y, dirn.x, 0.0)).normalized()
        tilted_z = (Quaternion(axis, math.radians(tilt_deg)).to_matrix() @ tip).z
        # prefer the lowest tilted tip; break ties toward the longer protrusion
        score = (tilted_z, -horiz.length)
        if best is None or score < best[0]:
            best = (score, tip.copy(), dirn)
    if best is None:
        return None, Vector((1.0, 0.0, 0.0))
    return best[1], best[2]


def _pot_blocked(rec):
    """Exact-name match, so 'Green Kettle' and 'Tin Kettle v2' are unaffected."""
    return (rec.get("name") or "").strip().lower() in POT_BLOCKLIST


def instance_first_working(recs, terms, target, name, rng, max_tris=30000, tries=6,
                           max_objects=None):
    """Try several matching assets until one actually instantiates.

    A single random pick was fragile: some library entries yield no directly-linkable
    mesh objects, and that path returned None, so the scene silently fell back to a
    primitive cylinder -- which is exactly the "pot looks like a solid" problem.
    """
    cands = [r for r in pick_asset(recs, terms, max_tris) if not _pot_blocked(r)]
    if not cands:
        log(f"  no asset matched {terms}")
        return None, None
    order = list(range(len(cands)))
    rng.shuffle(order)
    for idx in order[:tries]:
        rec = cands[idx]
        ob = instance_asset(rec, target, name, max_objects=max_objects)
        if ob is not None and len(ob.data.vertices) > 50:
            log(f"  {name} asset: {rec.get('name')!r} ({rec.get('tris')} tris)")
            return ob, rec.get("name")
    log(f"  every candidate failed for {terms}")
    return None, None


def pick_asset(recs, terms, max_tris=30000):
    out = []
    for r in recs:
        n = (r.get("name") or "").lower()
        # skip assets that are collections of things rather than one vessel
        if any(w in n for w in (" set", "set of", " and ", "collection", "pack")):
            continue
        if any(t in n for t in terms) and (r.get("tris") or 0) <= max_tris:
            out.append(r)
    return out


def instance_asset(rec, target_max_dim, name, max_objects=None):
    """Append an asset's meshes, join them, normalise scale, origin at bbox centre."""
    try:
        with bpy.data.libraries.load(rec["path"], link=False) as (df, dt):
            dt.objects = list(df.objects)
    except Exception as e:
        log(f"  asset load failed {os.path.basename(rec['path'])}: {type(e).__name__}")
        return None
    loaded = [o for o in dt.objects if o is not None]
    meshes = [o for o in loaded if o.type == "MESH" and o.data and len(o.data.vertices)]
    # A pourer must be ONE vessel. "Copper Kettle and Glass Coffee Set" is a kettle plus
    # glasses on a tray; joining it produced a blob whose glass hung over the mug and
    # caught the water -- the "imaginary container" -- and whose joined origin made the
    # tilt pour from a random side instead of the spout.
    if max_objects is not None and len(meshes) > max_objects:
        log(f"  rejecting multi-object asset {rec.get('name')!r} ({len(meshes)} meshes)")
        for o in loaded:
            bpy.data.objects.remove(o, do_unlink=True)
        return None
    for o in loaded:
        if o not in meshes:
            bpy.data.objects.remove(o, do_unlink=True)
    if not meshes:
        log(f"  asset has no usable mesh: {rec.get('name')!r}")
        return None
    coll = bpy.context.scene.collection
    for o in meshes:
        coll.objects.link(o)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        try:
            bpy.ops.object.join()
        except Exception:
            pass
    ob = bpy.context.view_layer.objects.active
    ob.name = name
    ob.parent = None
    ob.animation_data_clear()
    try:
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    except Exception:
        pass
    d = max(ob.dimensions)
    if d <= 1e-6:
        bpy.data.objects.remove(ob, do_unlink=True)
        return None
    sc = target_max_dim / d
    ob.scale = (sc, sc, sc)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.select_set(False)
    ob.pass_index = 0
    return ob


def set_effector(es, O):
    """Give a collision effector real thickness in the collision grid.

    Blender creates effectors with `surface_distance = 0.0` -- a collision surface of
    ZERO thickness -- and FLIP particles tunnel straight through it. This was the whole
    reason the cup never filled: the diagnostic showed liquid sitting at z=-0.017, below
    both the cup's floor and the table's top, so the water was falling through the mug AND
    through the table and pooling out of sight inside the table slab. No wall thickness
    could have fixed it, which is why 2, 2.5 and 3 voxels all behaved the same.

    The unit is collision-grid cells, so this is voxel-relative already.
    """
    es.effector_type = "COLLISION"
    es.use_plane_init = False
    es.surface_distance = O.get("surface_distance", 1.5)
    if hasattr(es, "use_effector"):
        es.use_effector = True


def make_mug(r, h, at_xy, wall=0.005):
    """A watertight cup built as an explicit closed solid -- no Solidify modifier.

    History, because each version failed differently:
      1. A cylinder with its top cap deleted via bpy.ops.mesh.delete(type="FACE").
         Entering edit mode leaves every face selected, so that deleted the WHOLE mesh
         (verts=0, polys=0) and the "inserted" mug could not affect the liquid at all.
      2. An open tube plus a reversed-winding bottom cap, thickened with Solidify. The
         wall normals pointed outward but the bottom cap's pointed down, so the shell
         changed direction at the inner bottom corner -- exactly where a cup has to be
         sealed. Water drained at that seam no matter how thick the wall was set.

    So build the real shape instead: revolve a closed profile (outer wall, rim, inner
    wall, interior floor, exterior base) and recalculate normals outward. The interior is
    then exactly radius `r - wall` from z=`wall` to z=`h`, which is also what the fill
    metric needs to measure, so both are recorded on the object.

    Takes r and h rather than drawing them: every random draw has to happen on the shared
    stream, outside the `with_mug` branch, or branch A and branch B stop being the same
    scene. See build().
    """
    import bmesh

    seg = 48
    r_out = r
    r_in = max(r - wall, r * 0.45)
    t = min(wall, h * 0.25)                 # interior floor height
    rings = ((r_out, 0.0), (r_out, h), (r_in, h), (r_in, t))
    verts = []
    for rad, z in rings:
        for i in range(seg):
            a = 2 * math.pi * i / seg
            verts.append((math.cos(a) * rad, math.sin(a) * rad, z))
    c_top = len(verts)
    verts.append((0.0, 0.0, t))             # centre of the interior floor
    c_bot = len(verts)
    verts.append((0.0, 0.0, 0.0))           # centre of the exterior base

    faces = []
    for i in range(seg):
        j = (i + 1) % seg
        i0, i1, i2, i3 = i, seg + i, 2 * seg + i, 3 * seg + i
        j0, j1, j2, j3 = j, seg + j, 2 * seg + j, 3 * seg + j
        faces.append((i0, j0, j1, i1))      # outer wall
        faces.append((i1, j1, j2, i2))      # rim
        faces.append((i2, j2, j3, i3))      # inner wall
        faces.append((i3, j3, c_top))       # interior floor
        faces.append((j0, i0, c_bot))       # exterior base

    me = bpy.data.meshes.new("MugMesh")
    me.from_pydata(verts, [], faces)
    me.validate()
    me.update()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)   # consistent, outward
    bm.to_mesh(me)
    bm.free()

    ob = bpy.data.objects.new("INSERTED", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = (at_xy[0], at_xy[1], 0.0)
    # the fill metric must measure the INTERIOR, not the bounding box: using the outer
    # radius counted water pooled on the table around the base as "in the cup"
    ob["inner_r"] = r_in
    ob["inner_z0"] = t
    ob["inner_z1"] = h
    return ob


def load_pbr(recs, cls, rng):
    """Append one real PBR material from the library's mat_floor / mat_wall pools."""
    pool = [r for r in recs if r.get("cls") == cls]
    if not pool:
        return None
    rec = pool[rng.randrange(len(pool))]
    try:
        with bpy.data.libraries.load(rec["path"], link=False) as (df, dt):
            dt.materials = list(df.materials)
    except Exception:
        return None
    mats = [m for m in dt.materials if m is not None]
    if not mats:
        return None
    mats.sort(key=lambda m: len(m.node_tree.nodes) if (m.use_nodes and m.node_tree) else 0,
              reverse=True)
    return mats[0]


def tile_uvs(ob, ru, rv):
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    for loop in me.uv_layers.active.data:
        loop.uv[0] *= ru
        loop.uv[1] *= rv


def build_room(rng, recs, centre, span=ROOM_SPAN, height=2.6, floor_z=-TABLE_H,
               open_azimuth=0.0):
    """Floor + three walls with real materials, so the pour happens somewhere.

    The wall that gets left out is the one the camera is standing behind. With the
    opening hard-coded to -y, a pot whose spout happened to point the other way put the
    camera outside the far wall and the mug rendered as nothing at all: mask 0.0000,
    rejected after a full bake. Which side is open now follows the camera.
    """
    made = []
    bpy.ops.mesh.primitive_plane_add(size=span,
                                     location=(centre[0], centre[1], floor_z - 0.001))
    floor = bpy.context.object
    floor.name = "RoomFloor"
    fm = load_pbr(recs, "mat_floor", rng)
    if fm:
        floor.data.materials.append(fm)
        tile_uvs(floor, span / 1.2, span / 1.2)
    else:
        floor.data.materials.append(simple_mat("floor", (0.22, 0.17, 0.12), 0.6))
    made.append(floor)

    # camera direction from the room centre, per the same convention as the camera solve
    cam_dir = Vector((math.sin(open_azimuth), -math.cos(open_azimuth)))
    sides = {                       # name -> (outward normal, location, z-rotation)
        "+y": (Vector((0, 1)), (centre[0], centre[1] + span / 2), 0.0),
        "-y": (Vector((0, -1)), (centre[0], centre[1] - span / 2), 0.0),
        "+x": (Vector((1, 0)), (centre[0] + span / 2, centre[1]), math.pi / 2),
        "-x": (Vector((-1, 0)), (centre[0] - span / 2, centre[1]), math.pi / 2),
    }
    open_side = max(sides, key=lambda s: sides[s][0].dot(cam_dir))
    wm = load_pbr(recs, "mat_wall", rng) or simple_mat("wall", (0.5, 0.48, 0.45), 0.7)
    for i, (name, (_, loc, rz)) in enumerate(
            (n, sides[n]) for n in sides if n != open_side):
        bpy.ops.mesh.primitive_plane_add(
            size=1.0, location=(loc[0], loc[1], floor_z + height / 2),
            rotation=(math.pi / 2, 0, rz))
        w = bpy.context.object
        w.name = f"RoomWall{i}"
        w.scale = (span, height, 1)
        bpy.ops.object.transform_apply(scale=True)
        w.data.materials.append(wm)
        tile_uvs(w, span / 1.5, height / 1.5)
        made.append(w)
    return made, open_side
    return made


def build(seed, res, with_mug, tag, opt=None):
    rng = random.Random(seed)
    O = opt or {}
    dom_long = O.get("domain", 0.62)
    wall_vox = O.get("wall_voxels", 2.5)
    inflow_edge = O.get("inflow", 0.014)
    pour_frames = O.get("pour_frames", 0)
    voxel = dom_long / max(1, O.get("res", 96))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.frame_start, scn.frame_end = 1, NFRAMES
    scn.render.fps = FPS

    # ---- table ----------------------------------------------------------------
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.03))
    table = bpy.context.object
    table.name = "Table"
    # The slab used to span z -0.045..-0.015, so its TOP was at -0.015 while every other
    # measurement in this file (mug base, mug_top, pot_h) assumes the table surface is
    # z=0. The cup was therefore hovering 8 mm above the table it was standing on.
    # Thicken downward instead so the top lands exactly on z=0.
    table.scale = (0.5, 0.4, 0.06)
    bpy.ops.object.transform_apply(scale=True)
    wood = rng.choice([(0.24, 0.14, 0.07), (0.35, 0.24, 0.14), (0.16, 0.12, 0.10)])
    tm = load_pbr(load_assets(), "mat_floor", rng)
    table.data.materials.append(tm or simple_mat("table", wood, rng.uniform(0.25, 0.5)))
    # a pedestal from the floor up to the underside of the top, so this reads as a table
    # rather than a slab lying on the ground (which is what the old 0.22 m plinth gave:
    # it ended at z=-0.25 and the floor was at z=0, so the "table" WAS the floor)
    leg_top, leg_bot = -0.06, -TABLE_H
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, (leg_top + leg_bot) / 2))
    leg = bpy.context.object
    leg.name = "TableLeg"
    leg.scale = (0.22, 0.20, leg_top - leg_bot)
    bpy.ops.object.transform_apply(scale=True)
    leg.data.materials.append(table.data.materials[0])
    # hand active status back to the table: modifier_add() below targets the active object
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = table
    table.select_set(True)
    bpy.ops.object.modifier_add(type="FLUID")
    table.modifiers["Fluid"].fluid_type = "EFFECTOR"
    set_effector(table.modifiers["Fluid"].effector_settings, O)

    # ---- the pot: a REAL kettle, held ABOVE the mug ---------------------------
    # A closed cylinder primitive read as a solid lump sitting beside the mug rather
    # than a container pouring into it. Use an actual kettle asset, put it above the
    # mug's rim, and tip it so the spout empties downward into the cup.
    assets = load_assets()
    pour_xy = (rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01))

    # ---- EVERY mug draw happens HERE, on the shared stream --------------------
    # The mug used to be built inside `if with_mug:`, where it consumed a variable
    # number of rng draws before the lights, the floor material, the lens and the camera
    # were chosen. Branch A therefore got a DIFFERENT ROOM AND CAMERA -- measured at
    # 78-99% of frame-1 pixels differing outside the mask, which is not a counterfactual
    # pair at all. mug_h also fed the camera target, so even the framing diverged.
    # Drawing the mug's parameters unconditionally, at a fixed point in the stream, is
    # what makes the two branches identical; `with_mug` now only decides whether the
    # object is created.
    # Tightened from r 42-55 / h 85-110 mm, which spanned 0.47-1.05 L of capacity -- a
    # 2.2x range. With a fixed pour that filled a small cup to 0.89 and a large one to
    # 0.31 on the same settings, which is exactly the spread that made a one-seed result
    # look like a solved config.
    mug_r = rng.uniform(0.038, 0.044)
    mug_h = rng.uniform(0.080, 0.092)
    # No near-white in this palette: the table takes a random PBR material from the same
    # pool as the floor, and a white mug on a white tile table was invisible in frame 1
    # even though the mask said it covered 2.2% of it. Saturated mid-tones read against
    # every table material in the library.
    mug_col = rng.choice([(0.15, 0.20, 0.38), (0.62, 0.16, 0.12), (0.10, 0.32, 0.28),
                          (0.72, 0.45, 0.10), (0.28, 0.14, 0.36)])
    mug_rough = rng.uniform(0.15, 0.4)
    mug_top = mug_h
    # EDGE POUR. A thin spill on open tabletop cannot be represented at any voxel size we
    # can afford -- measured 72 -> 2.9 -> 0 mL at 2.34 mm and still foam-like at 1.56 mm,
    # with the puddle's outline set by the domain rather than the fluid. Pouring at the
    # table's lip sidesteps it: without the cup the stream runs off the edge and falls as a
    # coherent column, which is several voxels thick and renders cleanly, so there is no
    # film to bead up or vanish. Draw the placement unconditionally -- see the with_mug
    # note below on why nothing here may depend on the branch.
    # Sit the cup AT the lip, not 4-6 cm inland. Overflow that pools around the base
    # spreads until it meets the domain wall and is cut off square -- "the water spills in
    # a perfect square shape around the mug". With the cup at the edge it runs off instead.
    edge_inset = rng.uniform(0.014, 0.026)
    edge_jitter_x = rng.uniform(-0.05, 0.05)
    edge_pour = bool(O.get("edge_pour", False))
    edge_side = rng.choice([1.0, -1.0])
    # NOTE: in edge mode pour_xy is finalised AFTER the spout offset is known, because
    # which table edge works depends on where the pot's body ends up -- see below.

    pot, meta_pot = instance_first_working(
        assets, ("watering can", "kettle", "teapot", "jug", "pitcher"),
        rng.uniform(0.20, 0.26), "Pot", rng, max_objects=2)
    if pot is None:                       # fallback so a missing library cannot break the run
        bpy.ops.mesh.primitive_cylinder_add(radius=0.075, depth=0.11, location=(0, 0, 0))
        pot = bpy.context.object
        pot.name = "Pot"
        pot.data.materials.append(simple_mat("pot", (0.55, 0.56, 0.58), 0.3, 0.6))
        meta_pot = "primitive cylinder (fallback)"

    pot_dz = max(pot.dimensions.z, 0.05)
    pot.rotation_mode = "QUATERNION"
    tilt_start = O.get("tilt_start", 8)
    tilt_end = O.get("tilt_end", 26)
    tilt_deg = O.get("tilt_deg", 42.0)
    from mathutils import Quaternion
    upright = Quaternion((1.0, 0.0, 0.0, 0.0))

    # Solve the tilt and the pouring point together: whichever point ends up LOWEST is
    # where the water leaves, by physics rather than by guessing which modelled feature is
    # the spout. Choosing the tilt axis from a guessed spout direction is what produced
    # cans tilted with the spout pointing UP and the cup under the body.
    tipped, pour_pt, spout_dir = solve_pour_point(pot, tilt_deg)
    if tipped is None:
        tipped = Quaternion(Vector((0.0, 1.0, 0.0)), math.radians(tilt_deg))
        pour_pt = Vector((pot.dimensions.x * 0.4, 0.0, 0.0))
        spout_dir = Vector((1.0, 0.0, 0.0))
        spout_src = "fallback"
    else:
        spout_src = "lowest-at-tilt"
    # pour_pt is already in tilted space, so it IS the offset from the pot's origin
    off = pour_pt.copy()
    # the inflow is parented to the pot in UNTILTED local space, so undo the rotation
    spout_local = tipped.inverted().to_matrix() @ pour_pt
    spout_radius = None
    log(f"  pour point via {spout_src} reach={math.hypot(off.x, off.y) * 1000:.0f}mm")
    # Fall height drives splash-out. At 5-8 cm above the rim the stream hit the cup floor
    # hard enough that most of it bounced back out over the lip: the cup stabilised at
    # ~15% full and stayed there, which is a splash problem, not a leak.
    gap_lo, gap_hi = O.get("pot_gap", (0.002, 0.008))
    # The camera has to see INTO the cup, and the pot's body sits opposite the spout, at
    # (cup - off). So the camera belongs on the +off side, which is what `away` is below.
    # Put the cup on whichever table edge is roughly PERPENDICULAR to that view, so the
    # water falls away in profile instead of straight toward or behind the lens. Choosing
    # the edge before knowing `off` is what left the pot squarely in front of the cup and
    # gave mask coverage 0.0000 on 3 of 5 test seeds.
    if edge_pour:
        aw = Vector((off.x, off.y))
        if aw.length < 1e-6:
            aw = Vector((0.0, -1.0))
        aw.normalize()
        if abs(aw.y) >= abs(aw.x):          # viewing along y -> use an x edge
            pour_xy = (edge_side * (0.25 - edge_inset), edge_jitter_x * 0.5)
        else:                               # viewing along x -> use a y edge
            pour_xy = (edge_jitter_x * 0.5, edge_side * (0.20 - edge_inset))
    pot_h = mug_top + rng.uniform(gap_lo, gap_hi) + max(0.0, -off.z)
    pot.location = (pour_xy[0] - off.x, pour_xy[1] - off.y, pot_h)
    pot.rotation_quaternion = upright
    pot.keyframe_insert("rotation_quaternion", frame=1)
    pot.keyframe_insert("rotation_quaternion", frame=tilt_start)
    pot.rotation_quaternion = tipped
    pot.keyframe_insert("rotation_quaternion", frame=tilt_end)
    pot.keyframe_insert("rotation_quaternion", frame=NFRAMES)
    if pot.animation_data and pot.animation_data.action:
        for fc in pot.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"

    # ---- fluid domain: only the pour column and the landing zone ---------------
    # primitive_cube_add(size=1.0) spans +-0.5, so a scale of s gives a FULL extent of
    # s, not 2s. Scaling as if it were +-1.0 put the domain floor at z=0.12, above the
    # table (-0.045) and the mug (0.044) -- the liquid fell out of the bottom of the
    # domain and could never touch either. Span from below the table to above the lip.
    # A small domain is the whole trick: voxel = domain/res, so shrinking the box
    # buys resolution at the SAME particle count. At 0.62 m an 8 mm stream is under
    # one voxel wide and can only move as a chain of blobs.
    # Sit the closed domain floor just under the table surface (z=0) rather than 3 cm
    # down inside the slab: anything that does reach the floor then pools ON the table,
    # visibly, instead of vanishing inside it.
    # In edge mode the domain has to reach BELOW the table lip so the fall is simulated
    # where the camera can see it, and its floor must be OPEN so the water leaves instead
    # of pooling on an invisible shelf in mid-air.
    z_lo = -O.get("fall_depth", 0.26) if edge_pour else -0.006
    # Height is set by the spout, NOT by the footprint. The old `z_lo + dom_long` floor
    # was harmless while the footprint was 0.12 m, but at table size it would make the
    # domain a 0.46 m cube -- 755k cells, most of them empty air above the scene, and it
    # would drag the voxel coarser for no benefit.
    z_hi = max(pot_h + 0.06, mug_top + 0.08)
    bpy.ops.mesh.primitive_cube_add(
        size=1.0, location=(pour_xy[0], pour_xy[1], (z_lo + z_hi) / 2))
    dom = bpy.context.object
    dom.name = "Domain"
    dom.scale = (dom_long, dom_long * 0.85, z_hi - z_lo)
    bpy.ops.object.transform_apply(scale=True)
    # capture the extent NOW, before any bake makes bound_box report the liquid instead
    dom_bounds = (pour_xy[0] - dom_long / 2, pour_xy[0] + dom_long / 2,
                  pour_xy[1] - dom_long * 0.425, pour_xy[1] + dom_long * 0.425)
    bpy.ops.object.modifier_add(type="FLUID")
    dom.modifiers["Fluid"].fluid_type = "DOMAIN"
    ds = dom.modifiers["Fluid"].domain_settings
    ds.domain_type = "LIQUID"
    ds.resolution_max = res
    # Mantaflow sizes its voxel from the LONGEST domain axis, not from the one named by
    # --domain. The z extent has to reach up to the spout, so it is ~0.29 m against 0.12 m
    # in x: the real voxel was 3.0 mm, not the 1.25 mm this code assumed, and the mug wall
    # it sized at "3 voxels" was actually 1.25. Below ~2 voxels a voxelised effector is
    # porous -- which is why the water poured in and drained straight back out, leaving the
    # cup rendering empty while mug_fill_fraction still read 0.65.
    voxel = max(dom.dimensions) / max(1, res)
    ds.use_mesh = True
    # THE SURFACE, not the simulation. The liquid was rendering as discrete beads -- "it
    # looks like sand grains and not a continuous fluid" -- and a thin sheet was vanishing
    # outright. Both are a meshing problem as much as a grid problem: mesh_particle_radius
    # is how far each FLIP particle's influence reaches when the surface is built, so too
    # small a radius leaves separate blobs instead of one connected sheet, and a layer one
    # cell deep produces nothing at all. This is far cheaper than raising sim resolution.
    ds.mesh_scale = O.get("mesh_scale", 2)          # upsample the surface above the sim grid
    if hasattr(ds, "mesh_particle_radius"):
        ds.mesh_particle_radius = O.get("mesh_particle_radius", 2.0)
    for attr, key in (("mesh_smoothen_pos", "mesh_smooth_pos"),
                      ("mesh_smoothen_neg", "mesh_smooth_neg")):
        if hasattr(ds, attr) and key in O:
            setattr(ds, attr, O[key])
    ds.use_flip_particles = True
    ds.simulation_method = "FLIP"
    # KEEP FRACTIONAL OBSTACLES OFF. I turned them on as a speculative fix for the cup
    # leaking and they destroyed ~98% of the water instead: measured on the same seed,
    # mesh volume at the last frame was 7.5 mL with fractions on versus 449 mL with them
    # off, and during the pour 89 mL versus 690 mL. With them off the volume accumulates
    # through the pour and then declines gently as the cup overflows, which is correct.
    #
    # The sweep that compared them earlier reported "no difference" (retained 0.151 vs
    # 0.157) because it compared the LEVEL metric, which was dominated by the falling
    # stream and blind to a 50x difference in volume. That is why liquid_volume_ml exists.
    if hasattr(ds, "use_fractions"):
        ds.use_fractions = O.get("use_fractions", False)
        if hasattr(ds, "fractions_distance"):
            ds.fractions_distance = O.get("fractions_distance", 0.5)
    # An INFLOW re-fills its own volume every SUBSTEP, so substep count multiplies the
    # pour rate. This is a rate lever, not just an accuracy setting.
    ds.timesteps_max = O.get("timesteps", 8)
    ds.use_adaptive_timesteps = True
    # Blender's liquid domain defaults to ZERO surface tension, so spilled water creeps
    # out as a ~1 mm film instead of beading into a puddle: only 256 mL still measured a
    # 0.19 m spread, i.e. a sheet across the whole table. Surface tension is what makes
    # water hold together, and it also keeps the falling stream reading as a stream.
    #
    # `surface_tension` lives in the domain's DIFFUSION panel and is inert unless
    # use_diffusion is on. Setting the value alone gave bit-identical sims at 0.0, 0.3,
    # 0.6 and 1.0 -- 678.33 mL and spread 0.1352 in every one, to the last decimal, which
    # is what proved the setting was being ignored.
    # Surface tension turned out to be INERT here even with use_diffusion enabled:
    # 0.6 and 1.5 gave bit-identical sims (retained 1.0289, 209.12 mL, identical spill).
    # Viscosity is the setting that actually governs how far a spill runs and how thick it
    # stays, which is what decides whether a puddle survives at all -- a sub-voxel film is
    # deleted outright (branch A went 74 mL -> 3 mL -> 0 mL between frames 40 and 66).
    st = O.get("surface_tension", 0.0)
    visc_base = O.get("viscosity_base", 0.0)
    visc_exp = O.get("viscosity_exponent", 6)
    if hasattr(ds, "use_diffusion"):
        ds.use_diffusion = (st > 0.0 or visc_base > 0.0)
    if hasattr(ds, "surface_tension"):
        ds.surface_tension = st
    if visc_base > 0.0 and hasattr(ds, "viscosity_base"):
        ds.viscosity_base = visc_base
        ds.viscosity_exponent = visc_exp
    # open walls: excess water leaves the domain instead of accumulating into a block
    for attr in ("use_collision_border_left", "use_collision_border_right",
                 "use_collision_border_front", "use_collision_border_back",
                 "use_collision_border_top"):
        if hasattr(ds, attr):
            setattr(ds, attr, False)
    if hasattr(ds, "use_collision_border_bottom"):
        # closed on the tabletop scenario so water rests; open in edge mode so what runs
        # off the lip keeps falling instead of collecting on the domain floor
        ds.use_collision_border_bottom = not edge_pour
    cdir = os.path.join(CACHE_ROOT, tag)
    shutil.rmtree(cdir, ignore_errors=True)
    os.makedirs(cdir, exist_ok=True)
    ds.cache_directory = cdir
    ds.cache_type = "ALL"
    dom.data.materials.append(water_material())

    # ---- inflow at the pot's lip ----------------------------------------------
    # Parent the inflow to the kettle so the stream leaves the spout as it tips,
    # instead of appearing at a fixed point in mid-air.
    bpy.ops.mesh.primitive_cube_add(size=inflow_edge, location=(0.0, 0.0, 0.0))
    inflow = bpy.context.object
    inflow.name = "Pour"
    # child of the pot, positioned at the spout tip in the pot's own coordinates, nudged
    # just outside the lip so particles are not born inside the kettle wall
    if spout_local:
        tip = spout_local.copy()
        if spout_dir:
            tip += Vector((spout_dir.x, spout_dir.y, 0.0)) * (inflow_edge * 0.8)
        inflow.location = tip
    else:
        inflow.location = (pot.dimensions.x * 0.42, 0.0, 0.0)
    inflow.parent = pot
    inflow.parent = pot
    inflow.hide_render = True
    bpy.ops.object.modifier_add(type="FLUID")
    inflow.modifiers["Fluid"].fluid_type = "FLOW"
    fs = inflow.modifiers["Fluid"].flow_settings
    fs.flow_type = "LIQUID"
    fs.flow_behavior = "INFLOW"
    # Two things that do NOT control the pour rate, both measured rather than assumed:
    #   - the inflow cube's size: 28 mm -> 16 mm is 5.4x less volume and took the water
    #     only from 1158 mL to 854 mL
    #   - surface_distance: 1.5 -> 0.5 changed nothing (1306 mL vs 1271 mL)
    # An INFLOW re-fills its own volume every solver substep, so the practical lever left
    # is how LONG it runs (--pour-frames). Leave the emission settings at Blender's
    # defaults rather than pretending they are dials.
    fs.surface_distance = O.get("flow_surface", 1.5)
    if hasattr(fs, "volume_density"):
        fs.volume_density = 0.0        # surface emission only; volume emission floods
    fs.use_initial_velocity = True
    sp_lo, sp_hi = O.get("inflow_speed", (0.35, 0.65))
    sp = rng.uniform(sp_lo, sp_hi)
    # Lateral velocity must stay SMALL RELATIVE TO the downward speed. It was pinned at
    # 0.25 m/s from when the downward speed was 0.8-1.3; after that was cut to ~0.12 the
    # stream left the spout sideways twice as fast as it fell, landing ~12 mm off-centre
    # -- a third of the way to the cup wall, where the splash crown clears the rim. That
    # is the second source of the droplets around the cup, alongside the fall height.
    lateral = 0.15 * sp
    if spout_dir:
        fs.velocity_coord[0] = spout_dir.x * lateral
        fs.velocity_coord[1] = spout_dir.y * lateral
    else:
        fs.velocity_coord[0] = 0.0
    fs.velocity_coord[2] = -sp
    # SIZE THE POUR TO THE CUP. A fixed duration gave retained 0.89 on a small cup and
    # 0.31 on a large one from identical settings, because capacity varies with the drawn
    # radius and height. Duration is linear in delivered volume, so scale it directly --
    # no reliance on the inflow-edge exponent, which measured anywhere from 1.0 to 2.9.
    mug_wall = max(wall_vox * voxel, 0.004)          # same value make_mug() is given
    cap_ml = (math.pi * max(mug_r - mug_wall, mug_r * 0.45) ** 2
              * (mug_h - min(mug_wall, mug_h * 0.25)) * 1e6)
    if pour_frames <= 0:
        # >1 deliberately OVERFILLS. A cup that stops at 0.88 never spills; and a spill
        # that only just clears the rim is a 1-2 mm sheet, which is sub-voxel and breaks
        # into the beads the user saw instead of running over the lip. Extra volume makes
        # the overflow a thick enough stream to read as one.
        target = O.get("fill_target", 1.25) * cap_ml
        pour_frames = int(round(target / max(O.get("ml_per_frame", 7.0), 0.1)))
        pour_frames = max(20, min(pour_frames, 54))
    # leave room for the pour to finish and the surface to settle before the clip ends
    pour_frames = min(pour_frames, NFRAMES - (tilt_end + 1) - 6)
    # NO edge-mode floor on the pour length. One used to force the pour to run almost to
    # the end of the clip, to avoid a dry tail -- but it overrode the capacity sizing
    # completely: every seed poured 44 frames regardless of cup size, delivering 660-900 mL
    # into a ~230 mL cup. That 3x overfill is what spread far enough to reach the domain
    # wall and render as a hard rectangle. In branch B the cup stays full anyway, so there
    # is no dry tail to prevent; in branch A the water running off IS the correct result.
    # Start pouring only once the tilt has FINISHED. The pot's position is solved so the
    # spout sits over the cup at FULL tilt, so pouring at 65% of the tilt (frame 21 of a
    # tilt ending at 28) emitted seven frames of water while the spout was still swinging
    # into place -- which is the stray droplets landing on the table beside the cup.
    pour_start = tilt_end + 1
    fs.use_inflow = False
    fs.keyframe_insert("use_inflow", frame=1)
    fs.keyframe_insert("use_inflow", frame=pour_start - 1)
    fs.use_inflow = True
    fs.keyframe_insert("use_inflow", frame=pour_start)
    # A mug holds ~0.3-0.6 L. Pouring for the entire clip is many litres, which is what
    # filled the domain. Default to a short pour sized to the cup.
    stop_f = pour_start + (pour_frames if pour_frames > 0 else 22)
    if stop_f < NFRAMES:
        fs.keyframe_insert("use_inflow", frame=stop_f - 1)
        fs.use_inflow = False
        fs.keyframe_insert("use_inflow", frame=stop_f)

    # The domain's render visibility is NOT set here. It is keyframed from the baked
    # cache by keyframe_domain_visibility() -- guessing the empty frames from pour_start
    # was wrong at the tail of the clip. See that function.
    dom.hide_render = True

    mug = None
    if with_mug:
        # NO rng CALLS BELOW THIS LINE -- every value comes from the draws made above on
        # the shared stream. The BlenderKit mug assets are gone on purpose: they measured
        # fill 0.10-0.27 and DECLINING (versus 0.60-0.64 for this procedural cup) because
        # they have no usable interior cavity, and the code path that picked them drew a
        # variable number of rng values, which is precisely what desynchronised A from B.
        mug = make_mug(mug_r, mug_h, pour_xy, wall=max(wall_vox * voxel, 0.004))
        mug.data.materials.append(simple_mat("mug", mug_col, mug_rough))
        for ob in bpy.context.selected_objects:
            ob.select_set(False)
        bpy.context.view_layer.objects.active = mug
        mug.select_set(True)
        # No Solidify: make_mug() already returns a closed solid of the requested wall
        # thickness. Solidify was the leak -- it reversed direction at the cup's inner
        # bottom corner, where the winding of the old bottom cap disagreed with the wall.
        fl = mug.modifiers.new("Fluid", "FLUID")
        fl.fluid_type = "EFFECTOR"
        set_effector(fl.effector_settings, O)
        mug.pass_index = MUG_PASS_INDEX

    # ---- lighting and camera ---------------------------------------------------
    bpy.ops.object.light_add(type="AREA", location=(0.4, -0.5, 0.9))
    k = bpy.context.object
    k.data.energy = rng.uniform(55, 110)   # 140-260 blew the tabletop to white
    k.data.size = 0.8
    bpy.ops.object.light_add(type="AREA", location=(-0.5, 0.4, 0.7))
    f = bpy.context.object
    f.data.energy = rng.uniform(12, 30)
    f.data.size = 1.0
    # The camera is solved BEFORE the room is built, because the room needs to know which
    # wall to leave out -- see build_room().
    cd = bpy.data.cameras.new("Cam")
    cd.lens = rng.uniform(42, 58)
    # Solve the camera distance so the mug covers a usable slice of frame, then look
    # DOWN into it. A shallow eye-level camera let the pot -- which sits just above the
    # cup -- occlude it, and because the mask is occlusion-aware that gave coverage ~0
    # and the sample was discarded after a full bake.
    focal_px = RES_X * (cd.lens / 36.0)
    # the shot must contain the table, the cup and the vessel above it
    scene_h = (pot_h + pot_dz * 0.6) - 0.0
    # At 0.42-0.58 of frame height the shot was wall-to-wall tabletop with no room in it.
    # Pull back so the table edge and the floor behind it are visible; the mug still
    # covers ~1-2% of frame, comfortably above GATE_MIN_MASK_FRAC.
    fit_frac = rng.uniform(0.30, 0.42)          # of frame height, leaves headroom
    r0 = focal_px * scene_h / (fit_frac * RES_Y)
    r0 = min(max(r0, 0.35), 1.60)
    elev = math.radians(rng.uniform(26.0, 40.0))
    # camera azimuth: loc direction from target is (sin a, -cos a), so solve for the
    # direction that points AWAY from the pot
    if 'off' in dir() or True:
        try:
            away = Vector((off.x, off.y)).normalized()
        except Exception:
            away = Vector((0.0, -1.0))
    a0 = math.atan2(away.x, -away.y) + rng.uniform(-0.35, 0.35)
    tgt = Vector((pour_xy[0], pour_xy[1], (mug_h + pot_h) * 0.45))
    # Look DOWN INTO the cup: the water level rising is the thing the clip is about, and
    # at 28-38 degrees the rim still hid most of the interior. 44-56 degrees shows the
    # surface climbing. The fall past the lip stays visible because the cup is on a side
    # edge, seen in profile.
    edge_elev = math.radians(rng.uniform(44.0, 56.0))
    # Fitting the pot AND 20 cm below the lip drove r0 straight into its 1.60 m clamp, so
    # the table sat tiny in frame and the cup covered 0.0098 -- barely over the mask gate.
    # Frame less of the fall and let the span fill most of the frame height instead.
    edge_fit = rng.uniform(O.get("edge_fit_lo", 0.72), O.get("edge_fit_hi", 0.88))
    if edge_pour:
        # Frame the lip and the drop, not the tabletop: a steep look-down would put the
        # falling water behind the table. Shoot from the open -y side, low, and aim at the
        # lip so the cup, the stream and the fall are all in frame.
        elev = edge_elev
        # Keep the non-edge azimuth rule: stand on the side the spout points toward, so
        # the pot's body is behind the cup rather than in front of it. Hard-coding the
        # azimuth here is what re-introduced the occlusion.
        a0 = math.atan2(away.x, -away.y) + rng.uniform(-0.22, 0.22)
        # The pot has to be IN FRAME -- it was cropped to a sliver of spout at the top
        # edge, so the pour had no visible source. Frame from above the pot down to a
        # little below the lip, and aim between the two rather than at the cup alone.
        top = pot_h + pot_dz * 0.75
        bottom = -O.get("fall_depth", 0.26) * 0.35
        span = top - bottom
        r0 = min(max(focal_px * span / (edge_fit * RES_Y), 0.40), 1.60)
        tgt = Vector((pour_xy[0] - edge_side * 0.02, pour_xy[1], (top + bottom) * 0.45))
    drift = rng.uniform(0.05, 0.16) * rng.choice([1, -1])
    # Keep the camera INSIDE the room. Raising the r0 clamp to pull back far enough to
    # show the room put the lens past the 2.4 m walls, and the mug rendered as nothing:
    # mask 0.0000 on both test seeds, after a 160 s bake each.
    r_max = (ROOM_SPAN / 2 - ROOM_MARGIN) / max(math.cos(elev), 1e-3)
    r0 = min(r0, r_max)

    cam = bpy.data.objects.new("Camera", cd)
    scn.collection.objects.link(cam)
    scn.camera = cam
    cam.rotation_mode = "QUATERNION"
    _, open_side = build_room(rng, assets, (0.0, 0.0), open_azimuth=a0)
    w = bpy.data.worlds.new("W")
    scn.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.05, 0.055, 0.06, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.25

    for fr in range(1, NFRAMES + 1):
        t = (fr - 1) / (NFRAMES - 1)
        te = t * t * (3 - 2 * t)
        a = a0 + drift * te
        rr = r0 * math.cos(elev)
        loc = Vector((math.sin(a) * rr + pour_xy[0],
                      -math.cos(a) * rr + pour_xy[1],
                      tgt.z + r0 * math.sin(elev) + 0.02 * te))
        cam.location = loc
        cam.rotation_quaternion = (tgt - loc).to_track_quat("-Z", "Y")
        cam.keyframe_insert("location", frame=fr)
        cam.keyframe_insert("rotation_quaternion", frame=fr)
    if cam.animation_data and cam.animation_data.action:
        for fc in cam.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    return scn, dom, mug, {"pot_asset": meta_pot,
                           "pour_xy": pour_xy, "pot_height_m": round(pot_h, 3),
                           "cup_capacity_ml": round(cap_ml, 1),
                           "spout_source": spout_src,
                           "pour_frames_used": pour_frames,
                           "inflow_start_frame": pour_start,
                           "inflow_stop_frame": stop_f, "resolution": res,
                           "tilt_start": tilt_start, "tilt_end": tilt_end,
                           "tilt_deg": tilt_deg, "lens_mm": round(cd.lens, 1),
                           "cam_r0": round(r0, 3),
                           "cam_elev_deg": round(math.degrees(elev), 1),
                           "cam_fit_frac": round(fit_frac, 3),
                           "voxel_mm": round(voxel * 1000, 3),
                           "mug_wall_mm": round(max(wall_vox * voxel, 0.004) * 1000, 2),
                           "cam_horizontal_m": round(r0 * math.cos(elev), 3),
                           "edge_pour": edge_pour,
                           "domain_bounds": [round(v, 4) for v in dom_bounds],
                           "room_span_m": ROOM_SPAN, "room_open_side": open_side,
                           "table_height_m": TABLE_H}


def bake(dom):
    for ob in bpy.context.selected_objects:
        ob.select_set(False)
    bpy.context.view_layer.objects.active = dom
    dom.select_set(True)
    t0 = time.time()
    with bpy.context.temp_override(object=dom, active_object=dom,
                                   selected_objects=[dom]):
        bpy.ops.fluid.bake_all()
    return time.time() - t0


def keyframe_domain_visibility(scn, dom):
    """Hide the domain on exactly those frames whose liquid mesh is empty.

    With use_mesh on, the domain object evaluates to the liquid surface -- but on a frame
    with NO liquid it falls back to rendering its own cube, which is the translucent box
    the user saw "filling instead of the mug". Deriving the empty frames from the inflow
    keyframes was wrong in both directions: the box is also back at the tail of the clip,
    once the water has drained off the open-walled domain, which is why it was still
    visible at frame 78 after the first fix. Read the baked cache instead of guessing.

    Must run AFTER the bake and after the measurements that evaluate the domain mesh.
    """
    dom.animation_data_clear()
    empty = []
    for f in range(1, NFRAMES + 1):
        scn.frame_set(f)
        ev = dom.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
        empty.append(len(me.vertices) <= DOMAIN_CUBE_VERTS)
        ev.to_mesh_clear()
    for f, e in enumerate(empty, 1):
        dom.hide_render = e
        dom.keyframe_insert("hide_render", frame=f)
    if dom.animation_data and dom.animation_data.action:
        for fc in dom.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"      # boolean: never interpolate
    return sum(empty)


def _load_gray(path):
    """PNG -> (h, w) float array, plus (h, w, 3) colour, via Blender's own loader."""
    import numpy as np
    img = bpy.data.images.load(path)
    try:
        w, h = img.size
        a = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(a)
        rgb = a.reshape(h, w, img.channels)[:, :, :3].copy()
        return rgb
    finally:
        bpy.data.images.remove(img)


def _dilate(m, radius):
    """Grow a boolean mask by `radius` -- 4-neighbour dilation, no scipy needed."""
    out = m.copy()
    for _ in range(radius):
        out[1:, :] |= out[:-1, :]
        out[:-1, :] |= out[1:, :]
        out[:, 1:] |= out[:, :-1]
        out[:, :-1] |= out[:, 1:]
    return out


def ab_far_field_diff(frame_a, frame_b, mask, radius=28):
    """How much frames A and B differ AWAY from the inserted mug.

    Nothing checked this before, and that is how seven pairs shipped as "OK" with a
    different floor, different lighting and a different camera in each branch: the
    divergence gate only looked at the liquid's centre of mass, which is blind to the
    scene around it. A and B share a seed, a camera and a Cycles sample pattern, so
    outside the mug's neighbourhood they should be near-identical; the mug's own shadow
    and refraction are what the dilation is for.
    """
    import numpy as np
    A, B = _load_gray(frame_a), _load_gray(frame_b)
    if A.shape != B.shape:
        return 1.0, 1.0
    M = _load_gray(mask)[:, :, 0]
    far = ~_dilate(M < 0.5, radius)             # the inserted object is BLACK in the mask
    if not far.any():
        return 0.0, 0.0
    d = np.abs(A - B).mean(axis=2)[far]
    return float(d.mean()), float((d > 0.03).mean())


def mug_fill(scn, dom, mug, frame):
    """Fraction of liquid surface vertices inside the mug's cylinder at `frame`.

    This is the measurement that matches the actual complaint -- "it doesn't show the mug
    filling". Spread alone could not distinguish a mug that fills from one the water
    tunnels straight through, and indeed spread was identical for 1-voxel and 4-voxel
    walls, which is what showed the wall was not the mechanism.
    """
    if mug is None:
        return None
    scn.frame_set(frame)
    cs = [mug.matrix_world @ Vector(c) for c in mug.bound_box]
    cx = sum(c.x for c in cs) / 8.0
    cy = sum(c.y for c in cs) / 8.0
    r = (max(c.x for c in cs) - min(c.x for c in cs)) / 2.0
    z0, z1 = min(c.z for c in cs), max(c.z for c in cs)

    dg = bpy.context.evaluated_depsgraph_get()
    ev = dom.evaluated_get(dg)
    me = ev.to_mesh()
    n = len(me.vertices)
    if not n:
        ev.to_mesh_clear()
        return 0.0
    inside = 0
    for v in me.vertices:
        p = v.co
        if z0 - 0.002 <= p.z <= z1 + 0.02 and ((p.x - cx) ** 2 + (p.y - cy) ** 2) <= r * r:
            inside += 1
    ev.to_mesh_clear()
    return inside / n


def mug_water_level(scn, dom, mug, frame):
    """Height of the water surface inside the mug, as a fraction of the mug's height.

    `mug_fill_fraction` answers the wrong question: it is the share of liquid VERTICES
    that happen to sit inside the cup, so once most of the water has drained away the
    handful of particles still in there score 0.65 while the cup renders visibly empty.
    That number is what made a leaking mug look like a filling one for several rounds.
    What the eye actually reads is the water LINE, so measure that instead.

    Returns 0.0 for no water, ~1.0 for a full cup, >1.0 while overflowing.
    """
    if mug is None:
        return None
    scn.frame_set(frame)
    org = mug.matrix_world.translation
    cx, cy = org.x, org.y
    # Measure the cup's INTERIOR, recorded by make_mug(). Deriving it from the bounding
    # box used the OUTER radius and started below the base, so water pooled on the table
    # around the cup counted as water in it -- the metric read 0.22 on a cup that renders
    # visibly empty. Fall back to the bbox only for meshes that predate the custom props.
    if "inner_r" in mug:
        r = float(mug["inner_r"])
        z0 = org.z + float(mug["inner_z0"])
        z1 = org.z + float(mug["inner_z1"])
    else:
        cs = [mug.matrix_world @ Vector(c) for c in mug.bound_box]
        cx = sum(c.x for c in cs) / 8.0
        cy = sum(c.y for c in cs) / 8.0
        r = (max(c.x for c in cs) - min(c.x for c in cs)) / 2.0
        z0, z1 = min(c.z for c in cs), max(c.z for c in cs)

    ev = dom.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    if len(me.vertices) <= DOMAIN_CUBE_VERTS:
        ev.to_mesh_clear()
        return 0.0
    # strictly inside the interior wall, strictly above the interior floor
    zs = sorted(v.co.z for v in me.vertices
                if z0 <= v.co.z <= z1 + 0.06
                and (v.co.x - cx) ** 2 + (v.co.y - cy) ** 2 <= (r * 0.9) ** 2)
    ev.to_mesh_clear()
    if not zs:
        return 0.0
    # 90th percentile rather than the max: one airborne droplet is not a water line.
    # NOTE this still reads high WHILE the inflow is running, because the falling stream
    # occupies the same column as the pool -- it read 1.18 on a cup that held 22%. Only
    # frames after the pour has stopped report the pool honestly; see level_after_pour().
    top = zs[int(0.9 * (len(zs) - 1))]
    return round(max(0.0, min(2.0, (top - z0) / max(z1 - z0, 1e-6))), 4)


def liquid_volume_ml(scn, dom, frame):
    """Volume of the rendered liquid surface, in mL.

    This is what the camera sees: if Mantaflow's mesher will not surface a shallow pool
    then the water may exist in the solver and still render as an empty cup, so the mesh
    is the honest thing to measure for a video dataset. A level fraction alone hid a cup
    holding 7 mL.
    """
    import bmesh
    scn.frame_set(frame)
    ev = dom.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    if len(me.vertices) <= DOMAIN_CUBE_VERTS:
        ev.to_mesh_clear()
        return 0.0
    bm = bmesh.new()
    bm.from_mesh(me)
    v = abs(bm.calc_volume())
    bm.free()
    ev.to_mesh_clear()
    return round(v * 1e6, 2)


def stray_outside_cup(scn, dom, mug, frame):
    """Liquid sitting on the table OUTSIDE the cup, as a fraction of the surface.

    "Some droplets show outside and around the cup when pour begins" -- splash thrown over
    the rim on the first impact. Counting it makes the difference between pour settings
    measurable instead of a judgement call about a handful of specks. Only geometry BELOW
    the rim counts, so the falling stream above the cup is not mistaken for spillage.
    """
    if mug is None:
        return None
    scn.frame_set(frame)
    org = mug.matrix_world.translation
    r_out = max(abs((mug.matrix_world @ Vector(c)).x - org.x) for c in mug.bound_box)
    rim = org.z + float(mug["inner_z1"]) if "inner_z1" in mug else org.z + 0.09
    ev = dom.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    n = len(me.vertices)
    if n <= DOMAIN_CUBE_VERTS:
        ev.to_mesh_clear()
        return 0.0
    stray = sum(1 for v in me.vertices
                if v.co.z < rim
                and ((v.co.x - org.x) ** 2 + (v.co.y - org.y) ** 2) > (r_out * 1.15) ** 2)
    ev.to_mesh_clear()
    return round(stray / n, 4)


def liquid_clipped_frac(scn, dom, frame, voxel, bounds=None):
    """Fraction of liquid surface sitting on the domain's x/y boundary.

    A spill that reaches the open side walls is deleted there, and the straight cut leaves
    a rectangular puddle with unnaturally sharp edges -- "it collects as a perfect square".
    Anything above ~0.02 means the puddle's outline is the domain, not the fluid.

    `bounds` MUST be the domain's build-time extent. Reading dom.bound_box here is wrong:
    once the cache is baked the domain object evaluates to the liquid mesh, so its bounding
    box is the WATER's, and every vertex trivially sits on its own boundary -- that read
    0.443 on a puddle 3 cm across inside a 34 cm domain.
    """
    scn.frame_set(frame)
    if bounds is None:
        return None
    x0, x1, y0, y1 = bounds
    ev = dom.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    n = len(me.vertices)
    if n <= DOMAIN_CUBE_VERTS:
        ev.to_mesh_clear()
        return 0.0
    m = 1.5 * voxel
    hit = sum(1 for v in me.vertices
              if v.co.x < x0 + m or v.co.x > x1 - m
              or v.co.y < y0 + m or v.co.y > y1 - m)
    ev.to_mesh_clear()
    return round(hit / n, 4)


def liquid_spread(scn, dom, frame):
    """Half-extent of the liquid in x/y at a given frame -- large means it flooded."""
    scn.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = dom.evaluated_get(dg)
    me = ev.to_mesh()
    if not len(me.vertices):
        ev.to_mesh_clear()
        return 0.0
    xs = [v.co.x for v in me.vertices]
    ys = [v.co.y for v in me.vertices]
    out = max((max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2)
    ev.to_mesh_clear()
    return out


def liquid_track(scn, dom):
    """Per-frame (vertex count, centre of mass) of the liquid surface."""
    out = []
    for f in range(1, NFRAMES + 1):
        scn.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = dom.evaluated_get(dg)
        me = ev.to_mesh()
        n = len(me.vertices)
        c = (sum((v.co for v in me.vertices), Vector()) / n) if n else Vector()
        out.append((n, tuple(round(x, 6) for x in c)))
        ev.to_mesh_clear()
    return out


def configure_render(scn, samples):
    scn.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    ngpu = 0
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
        ngpu += int(d.use)
    scn.cycles.device = "GPU" if ngpu else "CPU"
    scn.cycles.samples = samples
    scn.cycles.use_adaptive_sampling = True
    scn.cycles.adaptive_threshold = 0.01
    scn.cycles.use_denoising = True
    # OPTIX is not in the denoiser enum at all without a GPU, so setting it raises rather
    # than degrading -- which killed the CPU-only framing checks. Ask what is available.
    avail = scn.cycles.bl_rna.properties["denoiser"].enum_items.keys()
    scn.cycles.denoiser = ("OPTIX" if (ngpu and "OPTIX" in avail)
                           else "OPENIMAGEDENOISE")
    # refraction needs the transmission depth or the water renders black
    scn.cycles.max_bounces = 24
    scn.cycles.transmission_bounces = 16
    scn.cycles.transparent_max_bounces = 16
    scn.cycles.glossy_bounces = 6
    scn.cycles.diffuse_bounces = 4
    scn.cycles.blur_glossy = 0.5
    scn.render.resolution_x, scn.render.resolution_y = RES_X, RES_Y
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES
    try:
        scn.view_settings.view_transform = "AgX"
        scn.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scn.render.image_settings.file_format = "PNG"
    scn.render.image_settings.color_mode = "RGB"
    return ngpu


def render_anim(scn, outdir):
    os.makedirs(outdir, exist_ok=True)
    scn.render.filepath = os.path.join(outdir, "f")
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    return time.time() - t0


def encode(frames, mp4):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS),
                    "-i", os.path.join(frames, "f%04d.png"), "-c:v", "libx264",
                    "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    mp4], check=True)


def render_mask(scn, path):
    """Binary mask of the inserted mug at frame 1: BLACK mug, WHITE elsewhere."""
    vl = bpy.context.view_layer
    vl.use_pass_object_index = True
    target = None
    for ob in bpy.data.objects:
        if ob.name == "INSERTED":
            target = ob
        else:
            ob.pass_index = 0
    if target is None:
        return None
    target.pass_index = MUG_PASS_INDEX

    scn.use_nodes = True
    nt = scn.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    thr = nt.nodes.new("CompositorNodeMath")
    thr.operation = "LESS_THAN"
    thr.inputs[1].default_value = MUG_PASS_INDEX * 0.5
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


def mask_frac(path):
    img = bpy.data.images.load(path)
    try:
        px = img.pixels[:]
        ch = img.channels
        total = img.size[0] * img.size[1]
        dark = sum(1 for i in range(0, len(px), ch) if px[i] < 0.5)
        return dark / max(1, total)
    finally:
        bpy.data.images.remove(img)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=96)
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--domain", type=float, default=0.46,
                    help="domain FOOTPRINT in m (x; y is 0.85x). Height is set by the "
                         "spout, not by this. Sized to cover the 0.5x0.4 m table: at "
                         "0.20 m the water hit an invisible boundary 10 cm out and was "
                         "deleted there, so a spill read as a pool with straight edges "
                         "that then vanished, and it could not flow along the table.")
    ap.add_argument("--wall-voxels", type=float, default=2.5,
                    help="mug wall thickness in VOXELS; below ~1 the wall leaks")
    ap.add_argument("--inflow", type=float, default=0.014, help="inflow cube edge, m")
    ap.add_argument("--timesteps", type=int, default=8,
                    help="solver substeps per frame; the inflow refills its volume each "
                         "substep, so this multiplies the pour rate")
    ap.add_argument("--edge-pour", action="store_true",
                    help="place the cup at the table lip so branch A's water runs off the "
                         "edge and falls, instead of spreading into an unrenderable film")
    ap.add_argument("--edge-fit", type=float, default=0.80,
                    help="how much of frame height the shot fills in edge mode; higher "
                         "brings the camera in closer")
    ap.add_argument("--fall-depth", type=float, default=0.26,
                    help="how far below the table lip to simulate the fall, m")
    ap.add_argument("--mesh-scale", type=int, default=2,
                    help="surface upres factor above the sim grid")
    ap.add_argument("--mesh-particle-radius", type=float, default=2.0,
                    help="how far each particle reaches when the surface is built; too "
                         "small leaves disconnected beads instead of a continuous fluid")
    ap.add_argument("--viscosity-base", type=float, default=0.0,
                    help="viscosity mantissa (0 = off). Controls how far a spill runs and "
                         "how thick it stays; a sub-voxel film gets deleted entirely")
    ap.add_argument("--viscosity-exponent", type=int, default=6,
                    help="viscosity is base x 10^-exponent; water is 1.0 with exponent 6")
    ap.add_argument("--surface-tension", type=float, default=0.0,
                    help="liquid surface tension; Blender defaults to 0, which makes a "
                         "spill creep out as a ~1mm film instead of beading into a puddle")
    ap.add_argument("--flow-surface", type=float, default=1.5,
                    help="pour rate: emission shell in cells at a 4.8mm voxel, scaled to "
                         "the actual voxel. Blender's default 1.5 flooded the table")
    ap.add_argument("--pot-gap", type=float, default=0.008,
                    help="spout height above the rim, m. May be NEGATIVE to tuck the "
                         "spout just inside the cup, which is how a careful pour avoids "
                         "throwing droplets onto the table")
    ap.add_argument("--inflow-speed", type=float, default=0.10,
                    help="nominal downward inflow speed, m/s; drives splash-out")
    ap.add_argument("--fractions", type=int, default=0,
                    help="1 = fractional obstacles on. LEAVE AT 0: it deleted ~98%% of "
                         "the water (7.5 mL vs 449 mL retained on the same seed)")
    ap.add_argument("--fractions-distance", type=float, default=0.5)
    ap.add_argument("--surface-distance", type=float, default=1.5,
                    help="effector collision thickness in grid cells; Blender's default "
                         "of 0 lets FLIP particles tunnel through the cup and the table")
    ap.add_argument("--pour-frames", type=int, default=0,
                    help="frames of pouring; 0 = AUTO, sized to the cup's capacity")
    ap.add_argument("--fill-target", type=float, default=1.25,
                    help="fraction of the cup to aim for when --pour-frames is 0")
    ap.add_argument("--ml-per-frame", type=float, default=17.0,
                    help="measured delivery rate for the chosen inflow/timesteps combo; "
                         "measured: ~17 mL/frame at inflow 0.006 with 5 substeps")
    ap.add_argument("--b-only", action="store_true",
                    help="render only branch B -- halves cost while judging the water")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tilt-start", type=int, default=8)
    ap.add_argument("--tilt-end", type=int, default=26)
    ap.add_argument("--tilt-deg", type=float, default=42.0)
    ap.add_argument("--spill-stills", action="store_true",
                    help="build branch A (no cup), bake, and render a few stills of the "
                         "spill. Whether the fluid looks continuous or granular cannot be "
                         "read off any metric, and this costs one bake plus 4 stills "
                         "instead of a full pair")
    ap.add_argument("--debug-emitter", action="store_true",
                    help="mark the inflow position with a bright sphere and render a "
                         "still. Four spout heuristics have looked right on preview stills "
                         "and still poured from the side, because a still shows the pot's "
                         "ORIENTATION and never where the emitter actually is")
    ap.add_argument("--preview", action="store_true",
                    help="render frames 1/30/78 as stills, no simulation: checks framing "
                         "and that the domain box is not visible")
    ap.add_argument("--mask-only", action="store_true",
                    help="build the scene and render only the frame-1 mask; no simulation")
    ap.add_argument("--keep-frames", action="store_true")
    a = ap.parse_args(argv)

    t_start = time.time()
    sd = os.path.join(a.out, f"liquid_{a.seed:04d}")
    os.makedirs(sd, exist_ok=True)
    meta = {"seed": a.seed, "resolution": a.res, "frames": NFRAMES, "fps": FPS,
            "video_resolution": [RES_X, RES_Y], "cycles_samples": a.samples,
            "object_label": "mug", "object_name_raw": "procedural mug",
            "scenario": "pour_into_inserted_mug"}

    # ---- branch B first: mug present ----------------------------------------
    opt = {"domain": a.domain, "wall_voxels": a.wall_voxels, "inflow": a.inflow,
           "pour_frames": a.pour_frames, "res": a.res,
           "surface_distance": a.surface_distance,
           "use_fractions": bool(a.fractions),
           "fractions_distance": a.fractions_distance,
           "flow_surface": a.flow_surface,
           "surface_tension": a.surface_tension,
           "edge_pour": bool(a.edge_pour),
           "fall_depth": a.fall_depth,
           "edge_fit_lo": max(0.30, a.edge_fit - 0.07),
           "edge_fit_hi": min(0.95, a.edge_fit + 0.07),
           "mesh_scale": a.mesh_scale,
           "mesh_particle_radius": a.mesh_particle_radius,
           "viscosity_base": a.viscosity_base,
           "viscosity_exponent": a.viscosity_exponent,
           "timesteps": a.timesteps,
           "fill_target": a.fill_target,
           "ml_per_frame": a.ml_per_frame,
           "pot_gap": tuple(sorted((a.pot_gap - 0.004, a.pot_gap + 0.004))),
           "inflow_speed": (a.inflow_speed * 0.7, a.inflow_speed * 1.3),
           "tilt_start": a.tilt_start, "tilt_end": a.tilt_end, "tilt_deg": a.tilt_deg}
    meta.update({"sweep": opt, "tag": a.tag})
    if a.spill_stills:
        # branch A only: does the spill stay a continuous puddle, or bead up and vanish?
        scn, dom, _, info = build(a.seed, a.res, False, f"sp{a.seed}", opt)
        meta.update(info)
        tb = bake(dom)
        vox = (info.get("voxel_mm") or 2.4) / 1000.0
        frames = (info["inflow_stop_frame"], 55, 66, NFRAMES)
        meta["spill_volume_ml"] = {f"f{f}": liquid_volume_ml(scn, dom, f)
                                   for f in frames if 1 <= f <= NFRAMES}
        meta["spill_clipped_frac"] = {f"f{f}": liquid_clipped_frac(scn, dom, f, vox,
                                                                  meta.get("domain_bounds"))
                                      for f in frames if 1 <= f <= NFRAMES}
        keyframe_domain_visibility(scn, dom)
        configure_render(scn, a.samples)
        for f in frames:
            if not (1 <= f <= NFRAMES):
                continue
            scn.frame_set(f)
            scn.render.filepath = os.path.join(sd, f"spill_{f:04d}")
            bpy.ops.render.render(write_still=True)
        meta["status"] = "spill_stills"
        meta["bake_seconds"] = round(tb, 1)
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"SPILL seed={a.seed} tag={a.tag} mesh_r={a.mesh_particle_radius} "
            f"mesh_scale={a.mesh_scale} res={a.res} vol={meta['spill_volume_ml']} "
            f"clipped={meta['spill_clipped_frac']}")
        return 0

    scn, dom, mug, info = build(a.seed, a.res, True, f"p{a.seed}b", opt)
    meta.update(info)

    if a.debug_emitter:
        inflow = bpy.data.objects.get("Pour")
        scn.frame_set(a.tilt_end)
        bpy.context.view_layer.update()
        wp = inflow.matrix_world.translation if inflow else None
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.006, location=tuple(wp or (0, 0, 0)))
        mk = bpy.context.object
        mk.name = "EMITTER_MARKER"
        mm = bpy.data.materials.new("MarkerMat")
        mm.use_nodes = True
        nt = mm.node_tree
        for n in list(nt.nodes):
            nt.nodes.remove(n)
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs[0].default_value = (1.0, 0.0, 0.05, 1.0)
        em.inputs[1].default_value = 40.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        mk.data.materials.append(mm)
        configure_render(scn, 40)
        scn.render.filepath = os.path.join(sd, "emitter")
        bpy.ops.render.render(write_still=True)
        pot = bpy.data.objects.get("Pot")
        lo = min((pot.matrix_world @ v.co).z for v in pot.data.vertices) if pot else 0.0
        meta.update({"status": "debug_emitter",
                     "emitter_world": [round(v, 4) for v in (wp or (0, 0, 0))],
                     "pot_lowest_z": round(lo, 4),
                     "emitter_above_lowest_mm": round(((wp.z if wp else 0) - lo) * 1000, 1)})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"EMITTER seed={a.seed} at={meta['emitter_world']} "
            f"above_pot_lowest={meta['emitter_above_lowest_mm']}mm "
            f"pot={info.get('pot_asset')!r}")
        return 0

    if a.preview:
        configure_render(scn, 24)
        for f in (1, 30, 78):
            scn.frame_set(f)
            scn.render.filepath = os.path.join(sd, f"prev_{f:04d}")
            bpy.ops.render.render(write_still=True)
        meta["status"] = "preview"
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"PREVIEW seed={a.seed} r0={info.get('cam_r0')} "
            f"elev={info.get('cam_elev_deg')} pot={info.get('pot_asset')!r}")
        return 0

    if a.mask_only:
        # Validate FRAMING in seconds instead of after a five-minute bake. The mask is
        # occlusion-aware, so a pot sitting above the cup can hide it entirely and give
        # coverage ~0 -- which is what invalidated 5 of the last 8 runs.
        configure_render(scn, 8)
        mp = os.path.join(sd, "mask_first.png")
        if render_mask(scn, mp) is None:
            meta.update({"status": "rejected", "reason": "no IndexOB pass"})
        else:
            frac = mask_frac(mp)
            meta["mask_coverage"] = round(frac, 6)
            meta["status"] = "mask_only"
            log(f"MASKONLY seed={a.seed} coverage={frac:.5f} r0={info.get('cam_r0')} "
                f"elev={info.get('cam_elev_deg')} pot={info.get('pot_asset')!r}")
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        return 0

    # ---- FRAMING GATE FIRST ---------------------------------------------------
    # The mask costs ~1 s and the bake costs 35-160 s, so gate on framing before
    # simulating anything. Seed 3000 was rejected at mask 0.0027 *after* its bake.
    # Frame 1 is always pre-pour, so the liquid mesh is empty and the domain hidden
    # either way -- rendering the mask now gives the same image it gave afterwards.
    if not a.sim_only:
        ngpu = configure_render(scn, a.samples)
        meta["gpu_devices"] = ngpu
        mp = os.path.join(sd, "mask_first.png")
        if render_mask(scn, mp) is None:
            meta.update({"status": "rejected", "reason": "no IndexOB pass"})
            json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
            return 4
        frac = mask_frac(mp)
        meta["mask_coverage"] = round(frac, 6)
        if not (GATE_MIN_MASK_FRAC <= frac <= GATE_MAX_MASK_FRAC):
            meta.update({"status": "rejected",
                         "reason": f"mug covers {frac:.4f} of frame 1"})
            json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
            log(f"REJECT seed={a.seed} mask {frac:.4f} (before bake)")
            return 5

    tb = bake(dom)
    trk_b = liquid_track(scn, dom)
    spread = liquid_spread(scn, dom, NFRAMES)
    meta["bake_b_seconds"] = round(tb, 1)
    meta["liquid_spread_m"] = round(spread, 4)
    fills = {}
    for f in (NFRAMES // 2, int(NFRAMES * 0.75), NFRAMES):
        v = mug_fill(scn, dom, mug, f)
        fills[f"f{f}"] = None if v is None else round(v, 4)
    meta["mug_fill_fraction"] = fills
    peak = max([v for v in fills.values() if v is not None] or [0.0])
    meta["mug_fill_peak"] = round(peak, 4)
    # Sample RELATIVE TO THE END OF THE POUR. While the inflow runs, the falling stream
    # sits in the same column as the pool and the level reads ~1.2 on a cup holding 22%;
    # only after the stream stops does the number mean "how full is the cup".
    stop = meta.get("inflow_stop_frame") or 43
    levels = {}
    for f in (30, 40, 50, 60, 70, NFRAMES):
        levels[f"f{f}"] = mug_water_level(scn, dom, mug, f)
    meta["mug_water_level"] = levels
    after = {}
    for label, f in (("pour_end", stop), ("plus4", stop + 4),
                     ("plus10", stop + 10), ("last", NFRAMES)):
        if 1 <= f <= NFRAMES:
            after[label] = mug_water_level(scn, dom, mug, f)
    meta["mug_level_after_pour"] = after
    meta["mug_level_peak"] = max([v for v in levels.values() if v is not None] or [0.0])
    # the honest headline: what is still in the cup at the end of the clip
    meta["mug_level_end"] = levels.get(f"f{NFRAMES}") or 0.0
    meta["mug_level_retained"] = after.get("last", 0.0)
    # splash thrown out of the cup, sampled from first impact through the pour
    p0 = meta.get("inflow_start_frame") or 29
    stray = {f"f{f}": stray_outside_cup(scn, dom, mug, f)
             for f in (p0 + 2, p0 + 6, p0 + 14, NFRAMES) if 1 <= f <= NFRAMES}
    meta["stray_outside_cup"] = stray
    # A puddle that reaches the domain wall is cut off straight, which is what reads as
    # "spills in a perfect square around the mug". Measure the contact directly instead of
    # trying to predict how far a given volume will spread.
    vox_b = (meta.get("voxel_mm") or 2.7) / 1000.0
    dbounds = meta.get("domain_bounds")
    meta["clipped_frac"] = {f"f{f}": liquid_clipped_frac(scn, dom, f, vox_b, dbounds)
                            for f in (NFRAMES - 20, NFRAMES)}
    meta["clipped_peak"] = max([v for v in meta["clipped_frac"].values()
                                if v is not None] or [0.0])
    meta["stray_peak"] = max([v for v in stray.values() if v is not None] or [0.0])
    # NB: read the voxel from build()'s info, not from dom.dimensions here -- after a bake
    # the domain object's dimensions are the LIQUID mesh's bounding box, not the cube's.
    meta["liquid_volume_ml"] = {f"f{f}": liquid_volume_ml(scn, dom, f)
                                for f in (min(stop, NFRAMES), NFRAMES)}
    log(f"RETAIN seed={a.seed} tag={a.tag} retained={meta['mug_level_retained']} "
        f"vol_mL={meta['liquid_volume_ml']} "
        f"after_pour={after} peak={meta['mug_level_peak']} spread={spread:.4f} "
        f"voxel={meta.get('voxel_mm')}mm wall={meta.get('mug_wall_mm')}mm "
        f"fractions={a.fractions}")
    if (not a.b_only) and spread > GATE_MAX_LIQUID_SPREAD:
        meta.update({"status": "rejected",
                     "reason": f"liquid flooded the table (spread {spread:.3f} m) "
                               f"instead of pouring into the mug"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} flood spread={spread:.3f}")
        return 6
    # The point of the clip is a cup that fills and stays filled. Reject before rendering
    # rather than shipping another batch that empties itself in the last second.
    if (not a.b_only) and meta["clipped_peak"] > GATE_MAX_CLIPPED:
        meta.update({"status": "rejected",
                     "reason": f"spill reaches the domain wall and is cut square "
                               f"(clipped {meta['clipped_peak']:.3f})"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} square spill clipped={meta['clipped_peak']:.3f}")
        return 9
    if (not a.b_only) and meta["mug_level_retained"] < GATE_MIN_RETAINED:
        meta.update({"status": "rejected",
                     "reason": f"cup only {meta['mug_level_retained']:.2f} full at the "
                               f"end of the clip"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} retained={meta['mug_level_retained']:.2f}")
        return 8
    log(f"seed={a.seed} bake B {tb:.0f}s")

    if not a.sim_only:
        # after the measurements above, which need the domain mesh evaluable
        meta["domain_empty_frames_b"] = keyframe_domain_visibility(scn, dom)
        db = os.path.join(sd, "_frames_b")
        rb = render_anim(scn, db)
        encode(db, os.path.join(sd, "video_b.mp4"))
        shutil.copyfile(os.path.join(db, "f0001.png"),
                        os.path.join(sd, "frame_b_0001.png"))
        meta["render_b_seconds"] = round(rb, 1)
        log(f"seed={a.seed} render B {rb:.0f}s")

    if a.b_only:
        meta["status"] = "b_only"
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"B-ONLY seed={a.seed} tag={a.tag} done")
        return 0

    # ---- branch A: rebuild WITHOUT the mug -----------------------------------
    scn, dom, _, _ = build(a.seed, a.res, False, f"p{a.seed}a", opt)
    ta = bake(dom)
    trk_a = liquid_track(scn, dom)
    meta["bake_a_seconds"] = round(ta, 1)
    # Branch A had no volume logging at all, which is how a table that goes bone dry by
    # frame 66 shipped unnoticed: a spill spread ~2-3 mm thin is about one voxel deep and
    # Mantaflow drops it. The A side is half the pair, so measure it.
    vox_a = (meta.get("voxel_mm") or 2.4) / 1000.0
    meta["spill_volume_ml"] = {f"f{f}": liquid_volume_ml(scn, dom, f)
                               for f in (40, 55, 66, NFRAMES)}
    meta["spill_clipped_frac"] = {f"f{f}": liquid_clipped_frac(scn, dom, f, vox_a,
                                                              meta.get("domain_bounds"))
                                  for f in (55, NFRAMES)}
    meta["spill_persists"] = (meta["spill_volume_ml"][f"f{NFRAMES}"] > 20.0)
    log(f"seed={a.seed} bake A {ta:.0f}s spill_mL={meta['spill_volume_ml']} "
        f"clipped={meta['spill_clipped_frac']}")

    first = next((i for i, (x, y) in enumerate(zip(trk_a, trk_b), 1) if x != y), None)
    div = 0.0
    for (na, ca), (nb, cb) in zip(trk_a, trk_b):
        if na and nb:
            div = max(div, max(abs(ca[k] - cb[k]) for k in range(3)))
    meta["first_divergence_frame"] = first
    meta["liquid_divergence_m"] = round(div, 5)
    if div < GATE_MIN_DIVERGENCE:
        meta.update({"status": "rejected",
                     "reason": f"mug barely changed the liquid ({div:.4f} m)"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} divergence {div:.4f}")
        return 3

    if a.sim_only:
        meta["status"] = "sim_ok"
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        return 0

    meta["domain_empty_frames_a"] = keyframe_domain_visibility(scn, dom)
    configure_render(scn, a.samples)
    da = os.path.join(sd, "_frames_a")
    ra = render_anim(scn, da)
    encode(da, os.path.join(sd, "video_a.mp4"))
    shutil.copyfile(os.path.join(da, "f0001.png"),
                    os.path.join(sd, "frame_a_0001.png"))
    meta["render_a_seconds"] = round(ra, 1)

    # A and B must be the same scene. Check the pixels, not the intent.
    fmean, ffrac = ab_far_field_diff(os.path.join(sd, "frame_a_0001.png"),
                                     os.path.join(sd, "frame_b_0001.png"),
                                     os.path.join(sd, "mask_first.png"))
    meta["ab_far_field_mean"] = round(fmean, 5)
    meta["ab_far_field_changed_frac"] = round(ffrac, 5)
    if fmean > GATE_MAX_AB_FAR_MEAN or ffrac > GATE_MAX_AB_FAR_FRAC:
        meta.update({"status": "rejected",
                     "reason": f"A and B are not the same scene outside the mug "
                               f"(far-field mean {fmean:.4f}, {ffrac:.1%} of pixels "
                               f"changed)"})
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={a.seed} scene mismatch mean={fmean:.4f} frac={ffrac:.3f}")
        return 7

    meta.update({
        "status": "ok",
        "caption_a": "A pot pours a stream of water onto a table, where it spreads "
                     "across the surface.",
        "caption_b": "A pot pours a stream of water into a mug placed beneath it, "
                     "filling the mug instead of spilling on the table.",
        "total_seconds": round(time.time() - t_start, 1),
        "files": {"video_a": "video_a.mp4", "video_b": "video_b.mp4",
                  "mask_first": "mask_first.png",
                  "frame_a_first": "frame_a_0001.png",
                  "frame_b_first": "frame_b_0001.png"},
    })
    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    if not a.keep_frames:
        shutil.rmtree(da, ignore_errors=True)
        shutil.rmtree(os.path.join(sd, "_frames_b"), ignore_errors=True)
    for t in ("a", "b"):
        shutil.rmtree(os.path.join(CACHE_ROOT, f"p{a.seed}{t}"), ignore_errors=True)
    log(f"OK seed={a.seed} total={meta['total_seconds']:.0f}s "
        f"div={div:.3f} first_diff=f{first} mask={meta.get('mask_coverage')} "
        f"far={fmean:.4f}/{ffrac:.3f} fill={meta.get('mug_fill_peak')} "
        f"boxframes={meta.get('domain_empty_frames_a')}/"
        f"{meta.get('domain_empty_frames_b')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
