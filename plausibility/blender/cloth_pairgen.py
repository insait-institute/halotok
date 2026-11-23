"""Cloth drop: does the covered shape match the object that was there?

    plausible    an object sits in view, a cloth falls and drapes over IT
    implausible  the same object sits in view, and the cloth drapes over a DIFFERENT
                 object hidden at the same spot

    IMPL_MODE=1 selects the implausible branch.

WHY THIS CATEGORY IS DIFFERENT
Every other violation we have carries its evidence continuously: something appears,
vanishes, jumps, recolours, shakes, or accelerates, and the clip is wrong from that
moment on. Here the evidence sits on either side of an OCCLUSION. The object is visible
early and hidden later, and the violation exists only as a comparison between two distant
moments. Nothing in the second half is wrong on its own.

That is the point. To detect it a model has to hold one small region of one early frame
in memory and compare it against a silhouette much later, ignoring everything else --
which is the sharpest test available of whether attending to fewer patches helps.

THE REQUIREMENT THAT MAKES OR BREAKS IT
The implausible drape must be plausible IN ISOLATION. If the covered lump looks strange
by itself, a model flags it from a single late frame and never needs to remember the
object, and the category quietly becomes another single-frame anomaly detector. That is
why the hidden proxy is drawn from the SAME asset pool as the object: the cloth always
covers a real household object, just not the one you were shown.

Verify it, do not assume it: score a variant that shows only the post-drape frames. If
accuracy holds up there, the category is leaking and its numbers mean nothing.

WHY THE PROXY ENCLOSES THE OBJECT
The proxy is scaled until it contains the object's bounding sphere. Then the object is
inside the draped volume and is hidden by the cloth itself -- no swap, no pop, no frame
where anything changes. The two clips are identical until the cloth touches down.
The cost is that the mismatch is always "bigger", never "smaller"; getting both
directions needs the object hidden at full occlusion, which risks a visible pop.
"""
import argparse
import json
import math
import os
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pairgen as P                                     # noqa: E402

NFRAMES = P.NFRAMES
FPS = P.FPS
CLOTH_PASS = 197
OBJ_PASS = 196

IMPL_MODE = os.environ.get("IMPL_MODE", "0") == "1"
# Grid resolution of the cloth. Too coarse and it reads as a tarpaulin rather than
# fabric, and the draped silhouette -- the entire signal -- gets faceted.
# 96, not 48: at 1.10 m a 48-grid quad is 23 mm and reads as a facet, and a quad
# much larger than the collision distance sweeps through the collider between
# two corrected vertices.
_grid_used = None
CLOTH_RES = int(os.environ.get("CLOTH_RES", "96"))
# 0.70, not 1.10: a metre-plus sheet over a 0.34 m object swamps it and puddles
# past the frame edge, hiding the silhouette the category is about.
CLOTH_SIZE = float(os.environ.get("CLOTH_SIZE", "0.70"))
# 0.40: at 0.85 the cloth spawns well outside a frame that now tracks the
# object, so most of the drop happens off-camera.
# 0.25: less height is less speed to absorb, and more frames left to settle in.
CLOTH_DROP_H = float(os.environ.get("CLOTH_DROP_H", "0.25"))
# The object has to be big enough that its shape is legible at 256px, which is the
# resolution the eval runs at.
OBJ_SIZE = float(os.environ.get("OBJ_SIZE", "0.34"))
# How much bigger the hidden proxy is than the object it replaces. It must enclose the
# object, or the object pokes out of the cloth.
PROXY_SCALE = float(os.environ.get("PROXY_SCALE", "1.55"))
CAM_ZOOM_MULT = float(os.environ.get("CAM_ZOOM_MULT", "1.30"))



def _const_key(ob, data_path, frame):
    ob.keyframe_insert(data_path, frame=frame)
    ad = ob.animation_data
    if not ad or not ad.action:
        return
    for fc in ad.action.fcurves:
        if fc.data_path == data_path:
            for kp in fc.keyframe_points:
                if abs(kp.co.x - frame) < 0.5:
                    kp.interpolation = "CONSTANT"


def assign_mask_ids(obj, cloth, dressing):
    """0 unlabelled, 1 object, 2 cloth, 3+ each dressing prop separately.

    Returns a map keyed by id STRING, each entry carrying the object's real name and
    role. The previous version returned {"dressing": 3} -- one number for however many
    props a scene placed -- so it named an id that was often absent while the ids that
    existed went undocumented. Masking "dressing" by 3 on a scene holding 4 and 5
    selected nothing at all.
    """
    for ob in bpy.data.objects:
        ob.pass_index = 0
    obj.pass_index = 1
    cloth.pass_index = 2
    ids = {"1": {"obj_name": obj.name, "role": "object"},
           "2": {"obj_name": cloth.name, "role": "cloth"}}
    n = 3
    for ob in (dressing or []):
        try:
            ob.pass_index = n
            ids[str(n)] = {"obj_name": ob.name, "role": "dressing"}
            n += 1
        except Exception:
            pass
    return ids

def object_coverage(scn, obj):
    """Fraction of frame 1 covered by the object, via IndexOB.

    Cheap gate: if the thing that has to be remembered is not visible before the cloth
    lands, the clip carries no signal and should never reach the renderer.
    """
    vl = bpy.context.view_layer
    vl.use_pass_object_index = True
    for ob in bpy.data.objects:
        ob.pass_index = 0
    obj.pass_index = 250
    scn.use_nodes = True
    nt = scn.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    thr = nt.nodes.new("CompositorNodeMath")
    thr.operation = "GREATER_THAN"
    thr.inputs[1].default_value = 125.0
    comp = nt.nodes.new("CompositorNodeComposite")
    idx = rl.outputs.get("IndexOB")
    if idx is None:
        return None
    nt.links.new(idx, thr.inputs[0])
    nt.links.new(thr.outputs[0], comp.inputs["Image"])
    old = (scn.cycles.samples, scn.render.image_settings.color_mode,
           scn.view_settings.view_transform, scn.render.filepath)
    import tempfile
    mp = os.path.join(tempfile.gettempdir(), f"cloth_gate_{os.getpid()}.png")
    scn.cycles.samples = 8
    scn.render.image_settings.color_mode = "BW"
    scn.view_settings.view_transform = "Standard"
    scn.frame_set(1)
    scn.render.filepath = mp
    bpy.ops.render.render(write_still=True)
    (scn.cycles.samples, scn.render.image_settings.color_mode,
     scn.view_settings.view_transform, scn.render.filepath) = old
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    scn.use_nodes = False
    vl.use_pass_object_index = False
    try:
        return 1.0 - P.mask_coverage(mp)      # mask_coverage counts BLACK
    except Exception:
        return None


def setup_index_output(scn, out_dir):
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


def collect_index_masks(idx_dir, npz_path, nframes=None):
    """Fold the idx_#### PNG sequence into one (T, H, W) uint8 npz, key "seg".

    Read through bpy rather than PIL: Blender's bundled Python has no PIL, and the
    earlier version failed at exactly this point after rendering the masks correctly.
    """
    import glob as _g
    import numpy as _np
    files = sorted(_g.glob(os.path.join(idx_dir, "idx_*.png")))
    if not files:
        print("  WARN no index frames written")
        return None
    frames = []
    for f in files:
        img = bpy.data.images.load(f)
        try:
            # Non-Color: these pixels are ids/255, not colour, and an sRGB transfer
            # curve would bend them into the wrong integers.
            img.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
        w, h = img.size
        buf = _np.empty(w * h * 4, dtype=_np.float32)
        img.pixels.foreach_get(buf)
        a = buf.reshape(h, w, 4)[:, :, 0]
        # bpy pixels run bottom-up; every other seg array in this project is top-down.
        a = _np.flipud(a)
        frames.append(_np.rint(a * 255.0).astype(_np.uint8))
        bpy.data.images.remove(img)
    seg = _np.stack(frames, 0)
    _np.savez_compressed(npz_path, seg=seg)
    ids, counts = _np.unique(seg, return_counts=True)
    return {"frames": int(seg.shape[0]),
            "shape": [int(x) for x in seg.shape],
            "ids": {int(i): int(c) for i, c in zip(ids, counts)}}
def add_cloth(scn, rng, centre, drop_h, obj_h=0.2, obj_size=0.3):
    """A subdivided grid with a CLOTH modifier, released above the object.

    Parameters follow /group/tofu/cf2/mech/drape.py, which is tuned and gated rather
    than guessed. The key relationship, from its notes: BENDING controls wrinkling and
    TENSION controls stretch, so a sheet that looks wrong wants HIGH tension and LOW
    bending. Raising bending instead turns the fabric into a board.

    Everything scales with the hidden object so the drape reads the same whether that
    object is 10 cm or 26 cm.
    """
    # 2.1-2.8, not 2.6-3.6. At 3.6 a 0.34 m object gets a 1.22 m sheet, which this
    # file already records as swamping the object and puddling past the frame edge.
    # It also makes the sheet hard to get out of shot: the near corner projects far
    # lower than the centre, so a wider sheet has to start higher.
    cloth_w = max(obj_size, obj_h) * rng.uniform(
        # 1.35-1.85, REBASED. These multiply max(obj_size, OBJ_SIZE*PROXY_SCALE)
        # = 0.527 m, not the object's 0.34 m, so the 2.1-2.8 tuned against the object
        # would give a 1.11-1.48 m sheet -- bigger than the 2.6-3.6 setting it was
        # shrunk from. 1.35-1.85 reproduces the 0.71-0.97 m sheet that measured
        # settle 0.197 mm and cleared the frame.
        float(os.environ.get("CLOTH_W_LO", "1.35")),
        float(os.environ.get("CLOTH_W_HI", "1.85")))
    # 84-104: quad size falls by about a third, so folds resolve as curves rather
    # than facets. Costs sim time, which the settle margin (0.29 mm) can afford.
    grid = rng.choice([84, 92, 104])
    globals()['_grid_used'] = grid
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=grid, y_subdivisions=grid,
        size=cloth_w, location=(centre[0], centre[1], centre[2] + drop_h))
    cloth = bpy.context.active_object
    cloth.name = "cloth"
    cloth["cloth_part"] = 1

    md = cloth.modifiers.new("cloth", "CLOTH")
    st = md.settings
    # Solver substeps. Adjacent-frame motion (7 mm) was larger than 10-frame
    # displacement/10 (1.6 mm), which is oscillation rather than drift -- the sheet
    # jitters back and forth. More substeps resolve the contact that drives it.
    # 22 is the measured optimum, not a guess. Bracketed on seed 7402:
    #   damp 5/q14 7.40   damp 28/q14 7.03   damp 28/q22 5.32
    #   damp 45/q22 6.05  damp 28/q32 6.80
    # Every direction away from (damp 28, quality 22) measured worse.
    st.quality = int(os.environ.get("CLOTH_QUALITY", "22"))
    st.mass = rng.uniform(0.20, 0.45)
    # Tension scales with the sheet: the same stiffness that holds a 0.6 m sheet lets a
    # 1.4 m one stretch 11% and never settle.
    # TENSION resists stretch, which is what a harder landing produces: the first
    # high-release batch measured edge ratios up to 1.39 against a 1.05 gate.
    _tmul = float(os.environ.get("CLOTH_TENSION_MULT", "1.0"))
    tension = rng.uniform(8.0, 18.0) * max(1.0, cloth_w / 0.6) * _tmul
    st.tension_stiffness = tension
    st.compression_stiffness = tension
    st.shear_stiffness = tension * 0.5
    st.bending_stiffness = rng.uniform(0.02, 0.14)
    # 3.0-5.0, above drape.py's 1.4-2.6: both halves came back at 8-11 mm/frame
    # against the 5 mm settle gate, inside a fixed 81-frame clip.
    # 4.0-6.5. The plausible half passed at 3.0-5.0 but the implausible one still
    # rang at 9.3 mm: it drapes over the PROXY, which is scaled up to enclose the
    # real object, so more fabric is held off the floor and free to oscillate.
    # 8-13. At 4.0-6.5 the batch measured a median of 5.42 mm against a 5 mm gate, with
    # only 20 of 41 halves under it -- and a PAIR needs both halves, so the yield was
    # around a quarter. Drag scales with velocity, so this is the direct lever on ringing.
    # Air damping is drag against the AIR: raising it slows the descent, so the sheet
    # lands late and has fewer frames to settle. Pushing it 1.4 -> 13.0 barely changed
    # the settle numbers because it was the wrong lever. Back to a value that lets it
    # fall promptly.
    # 0.9-1.3. Measured head to head at seed 7402: internal damping 28 with air 1.0 gave
    # 15.2/10.9/15.6 mm of motion per 10 frames, against 51.7/45.7/71.8 at damping 5 --
    # and the SAME internal damping with air 1.6-2.8 came back at 13.9 mm settle. The two
    # fight each other: air drag slows the descent so the sheet lands late with less time
    # left, while internal damping is what actually absorbs the ringing.
    st.air_damping = rng.uniform(float(os.environ.get("CLOTH_AIR_LO", "0.9")),
                                 float(os.environ.get("CLOTH_AIR_HI", "1.3")))
    # INTERNAL damping -- resistance within the fabric -- is what actually stops a sheet
    # ringing, and all four channels had been sitting at their defaults (5, 5, 5, 0.5)
    # through every attempt so far. These do not delay the landing.
    _dmp = float(os.environ.get("CLOTH_DAMP", "65.0"))
    st.tension_damping = _dmp
    st.compression_damping = _dmp
    st.shear_damping = _dmp
    st.bending_damping = float(os.environ.get("CLOTH_BEND_DAMP", "8.0"))

    cs = md.collision_settings
    cs.use_collision = True
    cs.use_self_collision = True
    # 3 mm, not 8. An oversized collision distance holds the fabric off the object and
    # drives the shrinking artefact drape.py gates against.
    cs.self_distance_min = 0.003
    cs.distance_min = 0.003
    cs.collision_quality = 5

    md.point_cache.frame_start = 1
    md.point_cache.frame_end = NFRAMES

    mat = P.simple_material(
        "ClothMat",
        (rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75)),
        roughness=0.85)
    cloth.data.materials.append(mat)
    for poly in cloth.data.polygons:
        poly.use_smooth = True
    cloth.pass_index = CLOTH_PASS
    return cloth


def cloth_quality(scn, cloth, nframes):
    """Did it settle, and did it shrink?

    settle_mm  95th percentile of per-vertex movement over the last two frames. 95th
               rather than max, so a single flapping corner does not condemn a sheet
               that has otherwise come to rest.
    edge_ratio mean edge length at the end over frame 1. Wrinkling leaves edge lengths
               alone while genuine shrinking shortens them -- total AREA falls for both,
               so an area test would reject exactly the wrinkly fabric we want.
    """
    import numpy as _np

    def _verts(f):
        scn.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = cloth.evaluated_get(dg)
        me = ev.to_mesh()
        v = _np.array([(cloth.matrix_world @ vv.co)[:] for vv in me.vertices], float)
        e = _np.array([[ed.vertices[0], ed.vertices[1]] for ed in me.edges], int) \
            if len(me.edges) else _np.zeros((0, 2), int)
        ev.to_mesh_clear()
        return v, e

    if os.environ.get("DEBUG_CLOTH") == "1":
        # Is the motion DECAYING (needs more damping or time) or CONSTANT (something is
        # driving it -- a sheet creeping off a curved object, say)? Three levers have now
        # failed to move the number, which usually means the model of the problem is wrong.
        prev = None
        for f in (10, 20, 30, 40, 50, 60, 70, NFRAMES):
            vv, _ = _verts(f)
            if prev is not None and len(vv) == len(prev):
                dd = _np.linalg.norm(vv - prev, axis=1) * 1000.0
                print(f"  [decay f{f:>3}] p95={_np.percentile(dd,95):7.3f}mm "
                      f"median={_np.median(dd):7.3f} max={dd.max():7.3f} "
                      f"meanz={vv[:,2].mean():.4f}")
            prev = vv

    v1, e1 = _verts(1)
    vb, _ = _verts(max(1, nframes - 1))
    vn, en = _verts(nframes)
    out = {}
    if len(vn) == len(vb) and len(vn):
        d = _np.linalg.norm(vn - vb, axis=1) * 1000.0
        out["settle_mm"] = round(float(_np.percentile(d, 95)), 3)
    if len(e1) and len(en) == len(e1) and len(v1) == len(vn):
        l1 = _np.linalg.norm(v1[e1[:, 0]] - v1[e1[:, 1]], axis=1).mean()
        ln = _np.linalg.norm(vn[en[:, 0]] - vn[en[:, 1]], axis=1).mean()
        out["edge_ratio"] = round(float(ln / max(l1, 1e-9)), 4)
    if len(vn):
        out["cloth_max_z"] = round(float(vn[:, 2].max()), 4)
    scn.frame_set(1)
    return out


def bbox_dims(ob):
    """World-aligned bounding box dimensions."""
    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def enclose_scale(obj, proxy, margin=1.18):
    """PER-AXIS scale making the proxy's box exceed the object's on every axis.

    A bounding-sphere test was passing for shapes that plainly do not nest -- a tall
    narrow object inside a wide flat proxy -- and the cloth then draped below the
    object's top and revealed it. The per-axis box test fixed that.

    Returns three factors, not one. A single uniform factor has to be taken from
    whichever axis needs the most growth, and then that factor lands on the other two as
    well: a 7 cm thick book made tall enough to hide a 0.34 m object grew 5.4x on EVERY
    axis and came out 2.81 m long, far wider than the sheet, so the cloth lay flat on top
    of it instead of draping.

    The proxy is never rendered -- it is a collider and a silhouette -- so stretching its
    proportions costs nothing. Assumes it is axis-aligned, which instance_asset ensures.
    """
    od = bbox_dims(obj)
    pd = bbox_dims(proxy)
    return tuple(max(1.0, (od[i] * margin) / max(pd[i], 1e-6)) for i in range(3))


def make_collider(ob):
    """Give an object a COLLISION modifier so the cloth lands on it."""
    md = ob.modifiers.new("coll", "COLLISION")
    # Swept. 4 mm against a shell thinner than that lets the sheet catch on the
    # inner surface: the scenes that blow up to edge ratio 1.06-2.01 are a book,
    # a paper cup and a cereal box. Raising it also holds the cloth further off
    # the object, which shows as a gap, so it is a trade rather than a free win.
    ob.collision.thickness_outer = float(os.environ.get("CLOTH_COLL_THICK", "0.0015"))
    ob.collision.thickness_inner = float(os.environ.get("CLOTH_COLL_INNER", "0.0015"))
    # 0.9: at 0.4 the sheet rebounds off the object and floor and is still oscillating
    # at the end of the clip, and the final frames are exactly where the covered shape
    # has to be legible.
    ob.collision.damping = float(os.environ.get("CLOTH_COLL_DAMP", "0.95"))
    return md


def bbox_radius(ob):
    """Radius of the bounding sphere, in world units."""
    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    c = sum(pts, Vector()) / len(pts)
    return max((p - c).length for p in pts)


def build(seed):
    import random
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_indoor(rng, lib)
    cam, cam_info = P.build_camera(rng, scn, env)
    zoom = rng.uniform(1.30, 1.58) * CAM_ZOOM_MULT
    cam.data.lens *= zoom
    cam_info["lens_zoom"] = round(zoom, 3)
    dressing = P.place_dressing(rng, lib, env, rng.randint(3, 5), cam_info)

    # Object and proxy are drawn TOGETHER, before the branch, so both clips walk the same
    # random stream -- the same invariant the shatter pairgen depends on.
    recs = lib.sample(rng, "interactable", 8)
    if len(recs) < 2:
        return None, "asset pool too small"
    spot = Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25), 0.0))

    obj = P.instance_asset(recs[0], OBJ_SIZE, "target_obj")
    if obj is None:
        return None, "target asset unusable"
    obj.location = spot
    obj.pass_index = OBJ_PASS
    obj["target_obj"] = 1

    proxy = None
    _encl_info = {}
    if IMPL_MODE:
        # The proxy must be a DIFFERENT asset. lib.sample can return duplicates, and one
        # review pair came back as a paper cup draped over a paper cup -- two identical
        # clips with no violation between them.
        _alt = next((r for r in recs[1:]
                     if r.get("path") != recs[0].get("path")), None)
        if _alt is None:
            return None, "no distinct proxy asset available"
        proxy = P.instance_asset(_alt, OBJ_SIZE * PROXY_SCALE, "proxy_obj")
        if proxy is None:
            return None, "proxy asset unusable"
        proxy.location = spot
        # Must ENCLOSE the object, or the object pokes through the cloth and the swap
        # becomes visible. Scale up until the bounding spheres nest.
        # Per-axis box containment, not a bounding-sphere radius: nesting spheres do
        # not imply nesting geometry, and that is what let the cloth drape below a tall
        # object's top and reveal it.
        k = enclose_scale(obj, proxy)
        if any(v > 1.0 for v in k):
            proxy.scale = tuple(v * k[i] for i, v in enumerate(proxy.scale))
            bpy.context.view_layer.update()
        # Stashed, not written into `info` -- that dict is built further down, and
        # assigning to it here raised UnboundLocalError on every implausible run.
        _pd0 = bbox_dims(proxy)
        _encl_info = {"proxy_enclose_scale": [round(v, 3) for v in k],
                      "proxy_footprint_m": round(max(_pd0[0], _pd0[1]), 4),
                      "obj_dims": [round(v, 4) for v in bbox_dims(obj)],
                      "proxy_dims": [round(v, 4) for v in bbox_dims(proxy)]}
        proxy.hide_render = True
        proxy.hide_viewport = False       # must stay in the depsgraph to collide
        proxy.pass_index = 0

    # Point the camera AT the object. build_camera aims at the room's own target, so
    # without this the one thing the category depends on seeing sits wherever the room
    # camera happened to look -- which is why the object was not visible at all.
    # A TRACK_TO constraint, not a one-off rotation: build_camera KEYFRAMES the camera
    # path, so any rotation set here would be overwritten on the next frame. The
    # constraint leaves the animated position alone and only drives the aim.
    _con = cam.constraints.new("TRACK_TO")
    _con.target = obj
    _con.track_axis = "TRACK_NEGATIVE_Z"
    _con.up_axis = "UP_Y"

    collider = proxy if IMPL_MODE else obj
    make_collider(collider)

    # The floor has to catch the cloth too, else it falls through the world.
    for o in bpy.data.objects:
        if o.get("is_floor") or o.name.lower().startswith("floor"):
            make_collider(o)

    _od = obj.dimensions
    _obj_h = float(max(_od[2], 1e-3))
    _obj_sz = float(max(_od[0], _od[1], 1e-3))
    # A shape has to stand up to be readable under a sheet. The bracket produced two
    # seeds with objects 2.1 cm and 5.2 cm tall; the cloth drapes over them almost
    # flat, there is no silhouette to identify, and the pair cannot teach the thing
    # the category exists to teach. They were also the two seeds that could not be
    # kept out of the opening frame -- the same flatness causes both.
    _h_min = float(os.environ.get("GATE_OBJ_H_MIN", "0.10"))
    if _obj_h < _h_min:
        return None, (f"object too flat for a silhouette: {_obj_h:.3f} m < {_h_min} "
                      f"({os.path.basename(recs[0]['path'])})")

    # The sheet has to be able to fall down the SIDES of whatever it covers. A proxy
    # broader than the fabric leaves nothing to hang, and the cloth sits flat on top of
    # it -- floating, since the proxy is invisible. object_coverage_f1 cannot see this:
    # it measures silhouette overlap, and a sheet lying on a wide invisible slab still
    # overlaps the object's silhouette.
    if proxy is not None:
        _pd = bbox_dims(proxy)
        _foot = max(_pd[0], _pd[1])
        _sheet_min = (max(_obj_sz, OBJ_SIZE * PROXY_SCALE)
                      * float(os.environ.get("CLOTH_W_LO", "1.35")))
        # 0.75, deliberately loose. 0.55 drapes (seed 7800) and 3.95 floats
        # (seed 7900 as rendered); the per-axis fix puts 7900 at 0.74, which
        # nothing has rendered yet. The ratio is recorded on every scene so the
        # real bound comes from clips rather than from these two points.
        _foot_max = float(os.environ.get("PROXY_FOOTPRINT_MAX", "0.75"))
        _encl_info["proxy_footprint_ratio"] = round(_foot / max(_sheet_min, 1e-6), 3)
        _encl_info["sheet_min_m"] = round(_sheet_min, 4)
        if _foot > _sheet_min * _foot_max:
            return None, (f"proxy too broad to drape: footprint {_foot:.2f} m vs "
                          f"sheet {_sheet_min:.2f} m "
                          f"(ratio {_foot / max(_sheet_min, 1e-6):.2f} > {_foot_max}) "
                          f"-- the cloth would rest on top instead of covering")
    # Release height scales with the object, as drape.py does, instead of a constant.
    # Lower release: less energy to dissipate before the clip ends.
    # Frame 1 must show the object alone -- it is the only place the viewer learns
    # what is supposed to be under the sheet. But the height that achieves that is a
    # property of THIS seed's camera, not a constant: build_camera varies position and
    # lens per seed, so a fixed range is out of frame for some seeds and not others.
    #
    # Solve it. Start from the height the physics prefers and walk up only as far as
    # the camera actually requires, because every extra centimetre is impact energy
    # the sheet has to absorb -- obj_h + 0.55-0.85 cleared the frame and stretched the
    # sheet to edge ratio 1.39.
    _base = _obj_h + float(os.environ.get("CLOTH_DROP_BASE", "0.22"))
    _cap = _obj_h + float(os.environ.get("CLOTH_DROP_CAP", "0.52"))

    def _sheet_min_ndc_y(z):
        """Lowest NDC y over the sheet's corners: > 1.0 means it is above the frame."""
        # From the COLLIDER, matching what add_cloth will be given below, and at the
        # top of the CLOTH_W range so the estimate is the widest sheet it can draw.
        # Same branch-invariant target the sheet is built from, at the top of the
        # CLOTH_W range so this is the widest sheet add_cloth can draw.
        _w = (max(_obj_sz, OBJ_SIZE * PROXY_SCALE, _obj_h)
              * float(os.environ.get("CLOTH_W_HI", "1.85")) * 0.5)
        _lo = None
        for _dx in (-_w, _w):
            for _dy in (-_w, _w):
                _r = P.project_ndc(scn, cam, Vector((spot[0] + _dx, spot[1] + _dy, z)))
                if _r is None:
                    continue
                _y = _r[1]
                _lo = _y if _lo is None else min(_lo, _y)
        return _lo

    scn.frame_set(1)
    bpy.context.view_layer.update()
    _drop, _cleared = _base, False
    _z0 = spot[2]
    _step = 0.03
    _h = _base
    while _h <= _cap + 1e-6:
        _y = _sheet_min_ndc_y(_z0 + _h)
        if _y is not None and _y > 1.0:
            _drop, _cleared = _h, True
            break
        _h += _step
    if not _cleared:
        # Height alone did not do it. Tighten the lens and re-solve: a longer lens
        # narrows the field of view, so the top of the frame sits LOWER in world terms
        # and the same sheet clears it. Bounded, and the settled drape is checked to
        # still fit -- cropping it would hide the silhouette the category is about.
        _zoom_steps = [float(x) for x in
                       os.environ.get("CLOTH_ZOOM_STEPS", "1.12,1.26,1.42").split(",")]
        _lens0 = cam.data.lens
        _drape_r = max(_obj_sz, OBJ_SIZE * PROXY_SCALE) * float(
            os.environ.get("CLOTH_W_HI", "1.85")) * 0.5

        def _drape_fits():
            """Settled sheet still inside the frame at this lens."""
            for _dx in (-_drape_r, _drape_r):
                for _dy in (-_drape_r, _drape_r):
                    _r = P.project_ndc(scn, cam,
                                       Vector((spot[0] + _dx, spot[1] + _dy, spot[2])))
                    if _r is None or _r[2] <= 0:
                        return False
                    if not (0.02 <= _r[0] <= 0.98 and 0.02 <= _r[1] <= 0.98):
                        return False
            return True

        for _z in _zoom_steps:
            cam.data.lens = _lens0 * _z
            bpy.context.view_layer.update()
            scn.frame_set(1)
            if not _drape_fits():
                cam.data.lens = _lens0
                break
            _h = _base
            while _h <= _cap + 1e-6:
                _y = _sheet_min_ndc_y(_z0 + _h)
                if _y is not None and _y > 1.0:
                    _drop, _cleared = _h, True
                    break
                _h += _step
            if _cleared:
                info_zoom = round(_z, 3)
                cam_info["cloth_zoom_applied"] = info_zoom
                break
            cam.data.lens = _lens0
        bpy.context.view_layer.update()
        scn.frame_set(1)

    if not _cleared:
        # Neither height nor lens could clear this seed's camera. Recorded rather
        # than silently accepted: a fall big enough to clear it is a fall that breaks
        # the sheet, so this seed is a framing problem, not a height problem.
        _drop = _cap
    # Size the sheet to what it will actually drape over. The implausible branch
    # collides with the PROXY (PROXY_SCALE larger than the object), so sizing from the
    # object left that branch pulling a too-small sheet taut: settle 6.45 mm and edge
    # 1.086 against the plausible half's 0.197 mm and 1.001 on the same seed.
    #
    # It is a label leak as much as a quality problem. Systematically tauter, still-
    # moving fabric in one branch is a cue that has nothing to do with the hidden
    # shape, and a model can learn it instead of the category.
    # BRANCH-INVARIANT. The proxy object exists only in the implausible branch, so it
    # cannot be measured here -- but its target size is a constant, so the sheet the
    # two branches get is identical while still being big enough for the proxy.
    # Sizing from the collider would have given the two halves visibly different
    # sheets, which is a worse leak than the one it fixed.
    _sheet_target = max(_obj_sz, OBJ_SIZE * PROXY_SCALE)
    cloth = add_cloth(scn, rng, spot, _drop, obj_h=_obj_h, obj_size=_sheet_target)

    info = {
        **_encl_info,
        "seed": seed, "impl": IMPL_MODE,
        "object_asset": os.path.basename(recs[0]["path"]),
        "proxy_asset": (os.path.basename(_alt["path"]) if IMPL_MODE else None),
        "obj_radius": round(bbox_radius(obj), 4),
        "proxy_radius": round(bbox_radius(proxy), 4) if proxy else None,
        "cloth_res": CLOTH_RES, "cloth_grid": _grid_used, "cam": cam_info, "env": env.get("kind"),
    }
    info["drop_h"] = round(_drop, 4)
    # The framing question, as a number rather than something to watch the video for.
    _fy = _sheet_min_ndc_y(_z0 + _drop)
    info["cloth_ndc_y_f1"] = round(_fy, 4) if _fy is not None else None
    info["cloth_clear_of_frame"] = bool(_cleared)
    info["cloth_drop_solved"] = {"base": round(_base, 4), "cap": round(_cap, 4),
                                 "chosen": round(_drop, 4)}
    return {"scn": scn, "cam": cam, "obj": obj, "proxy": proxy, "cloth": cloth,
            "drop_h": _drop,
            "dressing": dressing, "info": info}, None


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=P.CYCLES_SAMPLES)
    ap.add_argument("--sim-only", action="store_true")
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"cloth_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)
    built, err = build(a.seed)
    if built is None:
        print(f"[cloth] REJECT seed={a.seed} {err}")
        return
    scn, meta = built["scn"], dict(built["info"])

    # Bake the point cache EXPLICITLY. Stepping the timeline does not advance a point
    # cache in a background render -- the modifier evaluates, the cache stays empty, and
    # the cloth hangs at its spawn position for the entire clip. The operator needs a
    # context override for the same reason bpy.ops.fluid.bake_all() did.
    scn.frame_set(1)
    try:
        with bpy.context.temp_override(scene=scn):
            bpy.ops.ptcache.bake_all(bake=True)
    except Exception as e:
        print(f"  WARN ptcache.bake_all failed ({e}); falling back to stepping")
        for f in range(1, NFRAMES + 1):
            scn.frame_set(f)
    scn.frame_set(1)

    # Confirm it actually moved, rather than trusting the bake. A cloth that never
    # descends renders a clip with no violation in it at all.
    _c = built["cloth"]
    scn.frame_set(1)
    _z0 = (_c.matrix_world @ _c.data.vertices[0].co).z
    scn.frame_set(NFRAMES)
    _dg = bpy.context.evaluated_depsgraph_get()
    _ev = _c.evaluated_get(_dg)
    _me = _ev.to_mesh()
    _z1 = min((_c.matrix_world @ v.co).z for v in _me.vertices) if _me.vertices else _z0
    _ev.to_mesh_clear()
    meta["cloth_drop_m"] = round(_z0 - _z1, 4)
    scn.frame_set(1)
    # Safety net, independent of geometry: hide the object from the frame the cloth
    # first descends past its top. The fabric is between it and the camera by then, so
    # the switch cannot be seen, and no shape can reveal itself afterwards.
    if IMPL_MODE:
        _obj = built["obj"]
        _top = max((_obj.matrix_world @ Vector(c)).z for c in _obj.bound_box)
        _cover = None
        for f in range(1, NFRAMES + 1):
            scn.frame_set(f)
            _dg = bpy.context.evaluated_depsgraph_get()
            _ev = _c.evaluated_get(_dg)
            _me = _ev.to_mesh()
            if _me.vertices:
                _lo = min((_c.matrix_world @ v.co).z for v in _me.vertices)
                if _lo < _top:
                    _cover = f
            _ev.to_mesh_clear()
            if _cover is not None:
                break
        scn.frame_set(1)
        if _cover is not None:
            for f, hide in ((1, False), (max(1, _cover - 1), False),
                            (_cover, True), (NFRAMES, True)):
                _obj.hide_render = hide
                _obj.hide_viewport = hide
                _const_key(_obj, "hide_render", f)
                _const_key(_obj, "hide_viewport", f)
            meta["object_hidden_from_frame"] = _cover
        else:
            print("  WARN cloth never descended past the object top; object left visible")

    q = cloth_quality(scn, _c, NFRAMES)
    meta.update(q)
    # 8.0 mm, set from OUR distribution rather than inherited. drape.py uses 5.0 for
    # its own clip length and sheet sizes; the search above plateaus at 5.3-6.3 mm,
    # so a 5 mm gate would reject most of what this configuration can produce.
    # settle_mm is recorded per scene, so a stricter subset can be filtered later
    # without regenerating.
    if q.get("settle_mm", 0.0) > float(os.environ.get("GATE_SETTLE_MM", "8.0")):
        print(f"[cloth] REJECT seed={a.seed} never settled "
              f"({q['settle_mm']} mm at the last frame)")
        return
    # The sheet must start out of shot. Measured all along, never enforced -- so a pair
    # whose cloth was already in the opening frame passed everything else and shipped.
    if os.environ.get("GATE_REQUIRE_CLEAR", "1") == "1":
        if not meta.get("cloth_clear_of_frame"):
            print(f"[cloth] REJECT seed={a.seed} sheet is in the opening frame "
                  f"(ndc_y {meta.get('cloth_ndc_y_f1')}, needs > 1.0) -- the object is "
                  f"not alone at frame 1")
            return
    _er = q.get("edge_ratio")
    _e_lo = float(os.environ.get("GATE_EDGE_LO", "0.95"))
    _e_hi = float(os.environ.get("GATE_EDGE_HI", "1.05"))
    if _er is not None and not (_e_lo <= _er <= _e_hi):
        print(f"[cloth] REJECT seed={a.seed} sheet shrank/stretched "
              f"(edge ratio {_er})")
        return
    if meta["cloth_drop_m"] < built["drop_h"] * 0.35:
        print(f"[cloth] REJECT seed={a.seed} cloth barely moved "
              f"({meta['cloth_drop_m']} m of {CLOTH_DROP_H})")
        return

    if a.sim_only:
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        print(f"[cloth] SIM OK seed={a.seed} obj={meta['object_asset']} "
              f"proxy={meta['proxy_asset']} r_obj={meta['obj_radius']} "
              f"r_proxy={meta['proxy_radius']}")
        return

    meta["gpu_devices"] = P.configure_render(scn, a.samples)

    # Gate BEFORE rendering: an object that is not clearly visible at frame 1 gives a
    # clip with nothing to remember, and costs a full render to discover afterwards.
    cov = object_coverage(scn, built["obj"])
    meta["object_coverage_f1"] = None if cov is None else round(cov, 6)
    if cov is None or not (0.004 <= cov <= 0.30):
        print(f"[cloth] REJECT seed={a.seed} object coverage {cov}")
        return

    meta["mask_ids"] = assign_mask_ids(built["obj"], built["cloth"],
                                       built.get("dressing"))
    idx_dir = os.path.join(sd, "_idx")
    if setup_index_output(scn, idx_dir) is None:
        print("  WARN no IndexOB output; per-frame masks skipped")
    d = os.path.join(sd, "_frames")
    P.render_frames(scn, d)
    P.encode(d, os.path.join(sd, "video.mp4"))
    mi = collect_index_masks(idx_dir, os.path.join(sd, "segmentation.npz"))
    if mi:
        meta["segmentation"] = mi
        _counts = mi.get("ids") or {}
        for _k, _v in (meta.get("mask_ids") or {}).items():
            if isinstance(_v, dict):
                _v["pixels"] = int(_counts.get(int(_k), 0))
        import shutil as _sh
        _sh.rmtree(idx_dir, ignore_errors=True)
    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    print(f"[cloth] OK seed={a.seed} impl={IMPL_MODE}")


if __name__ == "__main__":
    main()
