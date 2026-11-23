"""pairgen.py -- generate one counterfactual video pair for insertion training.

For a given integer seed this produces, fully deterministically:

  video_a.mp4      81f @16fps, 832x480 -- the scene as it is, things already happening
  video_b.mp4      identical scene, identical camera, plus ONE inserted object that
                   rolls/drives in and physically rewrites what happens
  mask_first.png   binary mask of the inserted object in frame 1 of B (visible silhouette)
  frame_b_0001.png frame 1 of B (the conditioning image the mask goes with)
  meta.json        seed, captions, asset provenance, QA metrics

Physics pairing is exact: Blender's Bullet solver is bit-identical for the shared
objects when a non-contacting body is added, so A and B differ only by the insertion
and its causal consequences. Verified to 0.000000000 m.

Because simulation is ~1000x cheaper than rendering, we simulate BOTH branches and
run the quality gates FIRST, and only render samples whose insertion demonstrably
interacts with the scene.

Usage:
  blender -b -noaudio --factory-startup --python pairgen.py -- \
      --seed 1234 --out /scratch/.../out/pairs [--sim-only] [--samples 64]
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time

import bpy
from mathutils import Vector, Quaternion

# Blender does not reliably put the script's own directory on sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from objlabel import canonical_label, article          # noqa: E402

# ---------------------------------------------------------------- configuration

RES_X, RES_Y = 832, 480
NFRAMES = 81                 # 81 @ 16fps = 5.06 s, Wan2.1 native
FPS = 16
CYCLES_SAMPLES = 64
ADAPTIVE_THRESHOLD = 0.01
MAX_BOUNCES = 8
VIEW_TRANSFORM = "AgX"       # handles the Nishita sky's dynamic range without blowing out
VIEW_LOOK = "AgX - Medium High Contrast"
SUBSTEPS = 20                # dt = 1/16 s is coarse; a 8 m/s ball needs fine substeps
SOLVER_ITERS = 30

# /scratch is NODE-LOCAL on this cluster, so a job on any node other than hala cannot
# see the library. $HOME is shared CephFS, so the tree gets staged there and the root
# is overridable; every absolute path baked into the asset indices is remapped below.
BUILD_ROOT = "/scratch/sam_motamed/vidpairs"
ROOT_DIR = os.environ.get("VIDPAIRS_ROOT", BUILD_ROOT).rstrip("/")

ASSET_INDEX = f"{ROOT_DIR}/assets/index_vetted.json"
ASSET_INDEX_STAGE2 = f"{ROOT_DIR}/assets/index_stage2.json"
ASSET_INDEX_STAGE3 = f"{ROOT_DIR}/assets/index_stage3.json"
ASSET_INDEX_INSERTERS = f"{ROOT_DIR}/assets/index_inserters_vetted.json"


def remap(path):
    """Rewrite an index path that was recorded against the original build root."""
    if path and ROOT_DIR != BUILD_ROOT and path.startswith(BUILD_ROOT + "/"):
        return ROOT_DIR + path[len(BUILD_ROOT):]
    return path

# ---- batch control -------------------------------------------------------------
# The dataset is built in batches of increasing difficulty. BATCH 1 is deliberately
# narrow: only genuinely spherical objects, only rolling arrivals, so every sample is
# an unambiguous "a ball rolls in and hits things". Later batches widen this.
BATCH = int(os.environ.get("VIDPAIRS_BATCH", "1"))
BALLS_ONLY = BATCH in (1, 2)   # ramp scenarios also need genuine balls

# How the inserted object arrives. Batch 1 is rolling only; later batches vary it so
# the physics reads differently from sample to sample.
if BATCH == 1:
    INSERT_STYLES = ("roll",)
else:
    INSERT_STYLES = ("roll", "roll", "roll", "bounce", "heavy_slow", "fast_light")

PRESETTLE_FRAMES = 90             # ~5.6 s of pre-roll to bring the props to rest

# QA gates
# Video A must be SETTLED, not busy. Unmotivated drift and toppling in the opening
# frames is a distraction, and it muddies the counterfactual: we want every bit of
# motion in B attributable to the inserted object.
GATE_MAX_BASELINE_MOTION = 0.025  # m of residual creep tolerated over the whole clip
GATE_MIN_DIVERGENCE = 0.15        # B must VISIBLY rewrite the scene (m)
GATE_MIN_FIRST_DIVERGENCE_FRAME = 4    # leave a little shared context before they split
GATE_MAX_FIRST_DIVERGENCE_FRAME = 65
GATE_MIN_MASK_FRAC = 0.003        # inserted object must be properly visible in frame 1
GATE_MAX_MASK_FRAC = 0.28         # ...but must not dominate the frame
# The object must be on screen through the approach and the collision -- NOT for half
# the clip. Measured: 38 of 54 seeds failed only this gate while having 0.97 m median
# divergence and a settled scene; the ball hit at frame 9 and rolled out by ~23, which
# is a perfectly good "ball rolls through the shot" and was being thrown away.
GATE_MIN_INFRAME_WINDOW = 0.85    # of frames 1..first_divergence+12
GATE_INFRAME_WINDOW_PAD = 12      # frames of aftermath that must stay visible
GATE_MIN_INFRAME_FRAC = 0.22      # absolute floor: ~18 frames of visible object
GATE_MIN_CAM_CLEARANCE = 0.30     # camera must never graze set dressing (m)

# Keep the props grouped: spread over 1.3 m they each read as a speck at a ~3 m camera
# distance and the inserted object can sail between them without touching anything.
ACTION_RADIUS = 0.95
INSERTER_PASS_INDEX = 199

# A 5 s clip at these speeds travels 9-22 m, which is the whole room: the inserted
# object must move slowly enough to stay in shot and to still be interacting at the end.
INSERT_SPEED_RANGE = (2.6, 5.6)
INSERT_SIZE_RANGE = (0.26, 0.62)

CAMERA_MOVES = ("orbit", "orbit_wide", "dolly", "crane", "crane_orbit",
                "truck", "push_in_low", "static_handheld")

# A ball has to actually be round: the shortest bbox axis close to the longest.
BALL_MIN_AXIS_RATIO = 0.78
# Batch-1 balls keep their REAL size rather than being normalised into a fixed window:
# scaling a 4 cm golf ball up to 40 cm gives a giant golf ball with dimples the size of
# thumbprints. So only balls whose true diameter is usable at a ~3 m camera distance
# qualify -- anything smaller is invisible and would fail the mask gate anyway.
BALL_TRUE_SIZE_RANGE = (0.15, 0.55)

# ---- batch 2: ramps -------------------------------------------------------------
RAMP_MODES = ("ramp_insert", "ball_down_ramp")
# A rolling sphere carries rotational energy too, so it climbs to about 0.7*v^2/g
# rather than 0.5*v^2/g. The ramp is built taller than that or the ball crests it and
# sails off instead of rolling back, which is the whole point of the scenario.
RAMP_CLIMB_COEFF = 0.7
RAMP_HEIGHT_MARGIN = 1.9
GATE_MIN_RAMP_REVERSAL = 0.25     # m the ball must travel back the way it came


def ball_density(name):
    """kg/m^3, by what the object actually is. Drives momentum transfer on impact."""
    n = (name or "").lower()
    if "bowling" in n:
        return random.uniform(1150.0, 1500.0)       # solid, ~6-7 kg
    if any(t in n for t in ("beach", "balloon")):
        return random.uniform(12.0, 40.0)           # air with a skin
    if any(t in n for t in ("basketball", "volley", "soccer", "football", "playground")):
        return random.uniform(60.0, 160.0)          # inflated
    if any(t in n for t in ("melon", "pumpkin", "orange", "apple", "coconut")):
        return random.uniform(600.0, 1000.0)        # produce, near water
    if any(t in n for t in ("medicine", "shot", "steel", "bearing", "cannon")):
        return random.uniform(1800.0, 4000.0)
    return random.uniform(250.0, 800.0)
BALL_NAME_TERMS = (
    "ball", "sphere", "orb", "globe", "marble", "bowling", "soccer", "football",
    "tennis", "basketball", "volley", "baseball", "billiard", "snooker", "golf",
    "melon", "pumpkin", "coconut", "apple", "orange", "cannonball", "bead", "bearing",
)


# ---------------------------------------------------------------- small helpers

def log(msg):
    print(f"[pairgen] {msg}", flush=True)


def deselect_all():
    for ob in bpy.context.selected_objects:
        ob.select_set(False)


def add_rb(ob, kind, shape, mass=None, friction=0.6, restitution=0.15, margin=0.002):
    deselect_all()
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.rigidbody.object_add(type=kind)
    rb = ob.rigid_body
    rb.collision_shape = shape
    rb.friction = friction
    rb.restitution = restitution
    rb.use_margin = True
    rb.collision_margin = margin
    if kind == "ACTIVE":
        rb.mass = mass if mass else 1.0
        rb.linear_damping = 0.04
        rb.angular_damping = 0.1
    if shape == "MESH":
        rb.mesh_source = "FINAL"
    ob.select_set(False)
    return rb


def obj_dims(ob):
    return tuple(ob.dimensions)


def bbox_center_world(ob):
    cs = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    return sum(cs, Vector()) / 8.0


def look_at_quat(loc, target):
    """Blender cameras look down local -Z with +Y up."""
    return (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y")


# ---------------------------------------------------------------- asset library

# BlenderKit keyword search drags in unrelated assets: querying "rubber ball" or
# "marble sphere" returned a bob haircut and a photogrammetry body scan, both of which
# duly rolled into a scene. An inserted object has to be a plausible rolling/driving
# prop, so the inserter class is filtered by name and by shape compactness.
INSERTER_NAME_BLOCK = (
    "hair", "haircut", "scan", "person", "people", "woman", "man", "girl", "boy",
    "character", "head", "body", "face", "skin", "hand", "foot", "avatar", "figure",
    "statue", "plant", "tree", "flower", "curtain", "cloth", "fabric", "rug", "carpet",
    # containers read as round but are not balls -- "Blue Marble Ceramic Vase" matched
    # on "marble" and would have rolled through a scene as a sphere
    "vase", "bowl", "cup", "mug", "planter", "lamp", "shade", "lights",
)
INSERTER_NAME_ALLOW = (
    "ball", "sphere", "orb", "globe", "barrel", "drum", "keg", "can", "canister",
    "wheel", "tire", "tyre", "car", "truck", "van", "scooter", "tricycle", "cart",
    "toy", "skate", "board", "melon", "pumpkin", "coconut", "apple", "orange",
    "cabbage", "fruit", "cannon", "marble", "bowling", "soccer", "tennis", "basket",
    "volley", "baseball", "billiard", "golf", "bucket", "pail", "crate", "box",
    "block", "brick", "dice", "cube", "cylinder", "log", "pipe", "bottle", "flask",
    "thermos", "kettle", "pot", "bin", "helmet", "toolbox", "briefcase", "bearing",
)


def inserter_ok(rec):
    name = (rec.get("name") or "").lower()
    tags = " ".join(rec.get("tags") or []).lower()
    hay = f"{name} {tags}"
    # Whole-word matching on the blocklist: plain substring matching made "bowl" reject
    # every "bowling ball", and "man" would reject "manhole cover".
    if any(re.search(rf"\b{re.escape(b)}\b", hay) for b in INSERTER_NAME_BLOCK):
        return False
    dims = sorted(rec.get("dims") or [1, 1, 1], reverse=True)
    if dims[0] <= 1e-6:
        return False

    if BALLS_ONLY:
        # All three tests must pass. The name test alone let "Globe String Lights"
        # through on a match for "globe"; the shape test alone would admit any round
        # prop; the size test keeps us from inflating a golf ball to 40 cm.
        if not any(t in name for t in BALL_NAME_TERMS):
            return False
        if (dims[2] / dims[0]) < BALL_MIN_AXIS_RATIO:
            return False
        return BALL_TRUE_SIZE_RANGE[0] <= dims[0] <= BALL_TRUE_SIZE_RANGE[1]

    if not any(a in name for a in INSERTER_NAME_ALLOW):
        return False
    # must be roughly compact: nothing long and flat can roll convincingly
    return (dims[2] / dims[0]) > 0.25


class AssetLib:
    def __init__(self, path):
        with open(path) as f:
            self.records = json.load(f)
        # stage 2/3 add real PBR surfaces and HDRIs; missing files are not fatal
        for extra in (ASSET_INDEX_STAGE2, ASSET_INDEX_STAGE3, ASSET_INDEX_INSERTERS):
            if os.path.exists(extra):
                try:
                    with open(extra) as f:
                        self.records += json.load(f)
                except Exception as e:
                    log(f"could not merge {extra}: {type(e).__name__}")
        seen = set()
        uniq = []
        for r in self.records:
            k = remap(r.get("path"))
            if k and k not in seen and os.path.exists(k):
                r["path"] = k
                seen.add(k)
                uniq.append(r)
        self.records = uniq
        self.by_cls = {}
        for r in self.records:
            self.by_cls.setdefault(r["cls"], []).append(r)
        before = len(self.by_cls.get("inserter", []))
        self.by_cls["inserter"] = [r for r in self.by_cls.get("inserter", [])
                                   if inserter_ok(r)]
        log(f"asset library: { {k: len(v) for k, v in self.by_cls.items()} } "
            f"(inserter curated {before} -> {len(self.by_cls['inserter'])})")

    def sample(self, rng, cls, n):
        pool = self.by_cls.get(cls, [])
        if not pool:
            return []
        n = min(n, len(pool))
        return rng.sample(pool, n)


def instance_asset(rec, target_max_dim, name):
    """Append an asset's meshes, join them into one object, normalise its scale, and
    put the origin at the bbox centre so placement maths is simple.

    Returns the new object, or None if the asset is unusable.
    """
    path = rec["path"]
    try:
        with bpy.data.libraries.load(path, link=False) as (df, dt):
            dt.objects = list(df.objects)
    except Exception as e:
        log(f"  asset load failed {os.path.basename(path)}: {type(e).__name__}")
        return None

    loaded = [o for o in dt.objects if o is not None]
    meshes = [o for o in loaded if o.type == "MESH" and o.data and len(o.data.vertices)]
    junk = [o for o in loaded if o not in meshes]
    if not meshes:
        for o in loaded:
            bpy.data.objects.remove(o, do_unlink=True)
        return None

    coll = bpy.context.scene.collection
    for o in meshes:
        coll.objects.link(o)
    for o in junk:
        bpy.data.objects.remove(o, do_unlink=True)

    # flatten modifiers/parents into a single rigid mesh
    deselect_all()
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

    # clear parenting/animation that came with the asset, then bake transform in
    ob.parent = None
    ob.animation_data_clear()
    try:
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    except Exception:
        pass
    try:
        bpy.ops.object.origin_set(type="ORIGIN_GEOMETRY", center="BOUNDS")
    except Exception:
        pass

    d = max(ob.dimensions)
    if d <= 1e-6:
        bpy.data.objects.remove(ob, do_unlink=True)
        return None
    ob.pass_index = 0          # assets ship with their own; never inherit it
    s = target_max_dim / d
    ob.scale = (s, s, s)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.select_set(False)
    return ob


def is_ballish(ob):
    d = sorted(ob.dimensions)
    return d[0] > 1e-6 and (d[2] / d[0]) < 1.25


# ---------------------------------------------------------------- materials

def simple_material(name, base_color, roughness=0.6, metallic=0.0, noise_scale=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if noise_scale:
        tex = nt.nodes.new("ShaderNodeTexNoise")
        tex.inputs["Scale"].default_value = noise_scale
        tex.inputs["Detail"].default_value = 6.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (*[c * 0.72 for c in base_color], 1.0)
        ramp.color_ramp.elements[1].color = (*[min(1.0, c * 1.18) for c in base_color], 1.0)
        nt.links.new(tex.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def assign(ob, mat):
    ob.data.materials.clear()
    ob.data.materials.append(mat)


def load_bk_material(rec):
    """Append a real PBR material datablock out of a BlenderKit material .blend."""
    try:
        with bpy.data.libraries.load(rec["path"], link=False) as (df, dt):
            dt.materials = list(df.materials)
    except Exception as e:
        log(f"  material load failed {os.path.basename(rec['path'])}: {type(e).__name__}")
        return None
    mats = [m for m in dt.materials if m is not None]
    if not mats:
        return None
    # a BlenderKit material file can carry leftovers; the real one has the most nodes
    mats.sort(key=lambda m: len(m.node_tree.nodes) if (m.use_nodes and m.node_tree) else 0,
              reverse=True)
    return mats[0]


def scale_uvs(ob, repeat_u, repeat_v):
    """Tile the material across the surface.

    Blender's primitive planes carry a 0..1 UV map regardless of how big we scale the
    geometry, so a floor texture would be stretched across the entire 12 m room and
    read as flat colour. Scaling the UVs is what turns it back into a real surface.
    """
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv = me.uv_layers.active.data
    for loop in uv:
        loop.uv[0] *= repeat_u
        loop.uv[1] *= repeat_v


def surface_material(rng, lib, cls, fallback_tone, fallback_rough, ob,
                     size_u, size_v, tile_m):
    """Real PBR material if we have one for this surface class, else procedural."""
    pool = lib.by_cls.get(cls, [])
    if pool:
        rec = pool[rng.randrange(len(pool))]
        mat = load_bk_material(rec)
        if mat is not None:
            assign(ob, mat)
            scale_uvs(ob, max(0.5, size_u / tile_m), max(0.5, size_v / tile_m))
            return {"material": rec.get("name"), "source": "blenderkit", "tile_m": tile_m}
    assign(ob, simple_material(f"{cls}_proc", fallback_tone, fallback_rough,
                               noise_scale=rng.uniform(8, 40)))
    return {"material": "procedural", "source": "fallback"}


# ---------------------------------------------------------------- environments

def build_indoor(rng, lib):
    """Box room with the floor and walls as static colliders."""
    # rooms must be big enough to hold a clear camera ring inside a ring of dressing
    rx, ry = rng.uniform(9.0, 14.0), rng.uniform(9.0, 14.0)
    h = rng.uniform(2.9, 3.8)

    # low/mid albedos: a white box with white walls interreflects into a washed-out grey
    floor_tone = rng.choice([(0.16, 0.11, 0.07), (0.34, 0.24, 0.15),
                             (0.22, 0.22, 0.24), (0.45, 0.38, 0.28),
                             (0.30, 0.32, 0.30), (0.13, 0.14, 0.17)])
    wall_tone = rng.choice([(0.55, 0.52, 0.47), (0.40, 0.43, 0.47),
                            (0.62, 0.56, 0.46), (0.33, 0.35, 0.36),
                            (0.48, 0.40, 0.36), (0.24, 0.27, 0.30)])

    fs = max(rx, ry)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
    floor = bpy.context.object
    floor.name = "Floor"
    floor.scale = (fs, fs, 1)
    bpy.ops.object.transform_apply(scale=True)
    surf = surface_material(rng, lib, "mat_floor", floor_tone, rng.uniform(0.35, 0.7),
                            floor, fs, fs, rng.uniform(1.6, 3.2))
    add_rb(floor, "PASSIVE", "MESH", friction=rng.uniform(0.5, 0.85))

    walls = []
    specs = [((0, ry / 2, h / 2), (math.pi / 2, 0, 0), rx, h),
             ((0, -ry / 2, h / 2), (math.pi / 2, 0, 0), rx, h),
             ((rx / 2, 0, h / 2), (math.pi / 2, 0, math.pi / 2), ry, h),
             ((-rx / 2, 0, h / 2), (math.pi / 2, 0, math.pi / 2), ry, h)]
    wall_tile = rng.uniform(1.8, 3.5)
    wall_rec_pool = lib.by_cls.get("mat_wall", [])
    shared_wall_mat = None
    if wall_rec_pool:
        shared_wall_mat = load_bk_material(wall_rec_pool[rng.randrange(len(wall_rec_pool))])
    if shared_wall_mat is None:
        shared_wall_mat = simple_material("wall", wall_tone, rng.uniform(0.5, 0.85))

    for i, (loc, rot, w, hh) in enumerate(specs):
        bpy.ops.mesh.primitive_plane_add(size=1, location=loc, rotation=rot)
        o = bpy.context.object
        o.name = f"Wall{i}"
        o.scale = (w, hh, 1)
        bpy.ops.object.transform_apply(scale=True)
        assign(o, shared_wall_mat)
        scale_uvs(o, max(0.5, w / wall_tile), max(0.5, hh / wall_tile))
        add_rb(o, "PASSIVE", "MESH", friction=0.5)
        walls.append(o)

    # architectural detail: a baseboard makes the wall/floor junction read as built
    # rather than as two intersecting planes, which is most of what sells a room
    bb_h = rng.uniform(0.07, 0.14)
    bb_mat = simple_material("baseboard",
                             tuple(min(1.0, c * rng.uniform(1.1, 1.5)) for c in wall_tone),
                             rng.uniform(0.25, 0.55))
    for i, (cx, cy, lx, ly) in enumerate([(0, ry / 2, rx, 0.04), (0, -ry / 2, rx, 0.04),
                                          (rx / 2, 0, 0.04, ry), (-rx / 2, 0, 0.04, ry)]):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, cy, bb_h / 2))
        b = bpy.context.object
        b.name = f"Base{i}"
        b.scale = (max(lx, 0.04), max(ly, 0.04), bb_h)
        bpy.ops.object.transform_apply(scale=True)
        assign(b, bb_mat)

    # a doorway on one wall: dark recess plus frame, cheap but it breaks the box
    if rng.random() < 0.6:
        wi = rng.randint(0, 3)
        dw, dh = rng.uniform(0.85, 1.1), rng.uniform(2.0, 2.3)
        along = rng.uniform(-0.3, 0.3)
        if wi < 2:
            sgn = 1 if wi == 0 else -1
            dloc = (rx * along, sgn * (ry / 2 - 0.01), dh / 2)
            dsc, drot = (dw, dh, 1), (math.pi / 2, 0, 0)
        else:
            sgn = 1 if wi == 2 else -1
            dloc = (sgn * (rx / 2 - 0.01), ry * along, dh / 2)
            dsc, drot = (dw, dh, 1), (math.pi / 2, 0, math.pi / 2)
        bpy.ops.mesh.primitive_plane_add(size=1, location=dloc, rotation=drot)
        d = bpy.context.object
        d.name = "Doorway"
        d.scale = dsc
        bpy.ops.object.transform_apply(scale=True)
        assign(d, simple_material("doorway", (0.03, 0.032, 0.035), 0.6))

    # ceiling: visual + light blocker, no collider needed
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, h))
    ceil = bpy.context.object
    ceil.name = "Ceiling"
    ceil.scale = (rx, ry, 1)
    bpy.ops.object.transform_apply(scale=True)
    assign(ceil, simple_material("ceil", (0.85, 0.85, 0.85), 0.9))

    # lighting: one directional key off to a side (so objects cast readable shadows)
    # plus a weak fill. Energy scales with room area or big rooms come out muddy.
    area_scale = (rx * ry) / 100.0
    key_ang = rng.uniform(0, 2 * math.pi)
    key_r = min(rx, ry) * 0.3
    bpy.ops.object.light_add(type="AREA",
                             location=(math.cos(key_ang) * key_r,
                                       math.sin(key_ang) * key_r, h - 0.2))
    key = bpy.context.object
    key.data.energy = rng.uniform(150, 420) * area_scale
    key.data.size = rng.uniform(0.8, 2.0)
    kk = rng.uniform(0.82, 1.0)
    key.data.color = (1.0, kk, kk * rng.uniform(0.8, 1.0))

    bpy.ops.object.light_add(type="AREA",
                             location=(-math.cos(key_ang) * key_r * 0.7,
                                       -math.sin(key_ang) * key_r * 0.7, h - 0.25))
    fill = bpy.context.object
    fill.data.energy = rng.uniform(25, 85) * area_scale
    fill.data.size = rng.uniform(1.5, 3.0)
    fill.data.color = (rng.uniform(0.8, 1.0), rng.uniform(0.85, 1.0), 1.0)

    # sometimes a bright "window" on one wall for strong directional light
    if rng.random() < 0.45:
        wall_i = rng.randint(0, 3)
        wx, wy = [(0, ry / 2), (0, -ry / 2), (rx / 2, 0), (-rx / 2, 0)][wall_i]
        rot = (math.pi / 2, 0, 0) if wall_i < 2 else (math.pi / 2, 0, math.pi / 2)
        bpy.ops.object.light_add(type="AREA", location=(wx * 0.97, wy * 0.97,
                                                       rng.uniform(1.2, 2.0)),
                                 rotation=rot)
        win = bpy.context.object
        win.data.energy = rng.uniform(250, 800) * area_scale
        win.data.shape = "RECTANGLE"
        win.data.size = rng.uniform(1.2, 2.4)
        win.data.size_y = rng.uniform(1.0, 1.8)
        win.data.color = (0.88, 0.94, 1.0)

    world = bpy.data.worlds.new("W")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.05, 0.055, 0.065, 1.0)
    bg.inputs[1].default_value = rng.uniform(0.05, 0.3)

    return {"kind": "indoor", "rx": rx, "ry": ry, "h": h,
            "bound": min(rx, ry) / 2 - 0.6, "floor": floor, "surfaces": surf}


def build_outdoor(rng, lib):
    """Ground plane under a procedural Nishita sky -- no HDRI dependency."""
    ground_tone = rng.choice([(0.10, 0.16, 0.06), (0.22, 0.18, 0.12),
                              (0.26, 0.26, 0.25), (0.16, 0.13, 0.10),
                              (0.13, 0.20, 0.10), (0.30, 0.24, 0.15)])
    # a smaller ground plane keeps the texture at a believable scale; the HDRI supplies
    # the distant background so we do not need 120 m of flat colour
    gsize = 60.0
    bpy.ops.mesh.primitive_plane_add(size=gsize, location=(0, 0, 0))
    floor = bpy.context.object
    floor.name = "Floor"
    surf = surface_material(rng, lib, "mat_ground", ground_tone, rng.uniform(0.5, 0.95),
                            floor, gsize, gsize, rng.uniform(1.5, 3.0))
    add_rb(floor, "PASSIVE", "MESH", friction=rng.uniform(0.6, 0.95))

    world = bpy.data.worlds.new("W")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]

    # only outdoor-ish environments out here: a studio HDRI over a sand dune looks wrong
    all_hdris = lib.by_cls.get("hdri", [])
    outdoorish = [r for r in all_hdris
                  if any(c in " ".join(r.get("categories") or []).lower()
                         for c in ("outdoor", "nature", "urban", "skies", "sky"))]
    hdris = outdoorish or all_hdris
    if hdris and rng.random() < 0.8:
        # a real captured environment: correct sky, correct bounce light, and an
        # actual horizon behind the action instead of a flat colour field
        rec = hdris[rng.randrange(len(hdris))]
        try:
            img = bpy.data.images.load(rec["path"], check_existing=True)
            tex = nt.nodes.new("ShaderNodeTexEnvironment")
            tex.image = img
            mapping = nt.nodes.new("ShaderNodeMapping")
            texco = nt.nodes.new("ShaderNodeTexCoord")
            mapping.inputs["Rotation"].default_value[2] = rng.uniform(0, 2 * math.pi)
            nt.links.new(texco.outputs["Generated"], mapping.inputs["Vector"])
            nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            nt.links.new(tex.outputs["Color"], bg.inputs[0])
            bg.inputs[1].default_value = rng.uniform(0.55, 1.05)
            surf["environment"] = rec.get("name")
        except Exception as e:
            log(f"  hdri load failed {rec.get('name')}: {type(e).__name__}")
            hdris = []
    if not hdris or surf.get("environment") is None:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(rng.uniform(9.0, 40.0))
        sky.sun_rotation = rng.uniform(0, 2 * math.pi)
        sky.altitude = rng.uniform(0, 800)
        sky.air_density = rng.uniform(0.8, 2.0)
        sky.dust_density = rng.uniform(0.5, 3.5)
        sky.sun_intensity = rng.uniform(0.3, 0.75)
        nt.links.new(sky.outputs["Color"], bg.inputs[0])
        bg.inputs[1].default_value = rng.uniform(0.35, 0.7)
        surf["environment"] = "nishita_sky"

    # a sun gives crisp contact shadows that an HDRI alone often lacks at 2k
    bpy.ops.object.light_add(type="SUN", location=(0, 0, 12))
    sun = bpy.context.object
    sun.data.energy = rng.uniform(1.2, 3.5)
    sun.data.angle = math.radians(rng.uniform(0.5, 3.0))
    sun.rotation_euler = (math.radians(rng.uniform(28, 62)), 0,
                          rng.uniform(0, 2 * math.pi))

    return {"kind": "outdoor", "rx": 40, "ry": 40, "h": 20,
            "bound": 11.0, "floor": floor, "surfaces": surf}


# ---------------------------------------------------------------- scene content

def make_ramp(rng, base_xy, facing, height, width=None, name="RAMP",
              incline_range=(16.0, 30.0)):
    """A wedge ramp: incline rising from the near edge to a vertical back face.

    Built from explicit geometry rather than a downloaded asset so the height, angle
    and width are exactly what the physics needs. `facing` is the direction the ball
    travels, so the low edge always meets the ball first.
    """
    w = width or rng.uniform(0.9, 1.8)
    incline = math.radians(rng.uniform(*incline_range))
    length = height / math.tan(incline)

    verts = [
        (0.0, -w / 2, 0.0), (0.0, w / 2, 0.0),            # low edge, on the floor
        (length, -w / 2, 0.0), (length, w / 2, 0.0),      # back edge, on the floor
        (length, -w / 2, height), (length, w / 2, height),  # top of the vertical back
    ]
    faces = [
        (0, 2, 3, 1),        # bottom
        (0, 1, 5, 4),        # the incline itself
        (2, 4, 5, 3),        # vertical back
        (0, 4, 2),           # -y side
        (1, 3, 5),           # +y side
    ]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.validate()
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = (base_xy[0], base_xy[1], 0.0)
    ob.rotation_euler = (0.0, 0.0, facing)
    ob.pass_index = 0

    tone = rng.choice([(0.20, 0.20, 0.22), (0.32, 0.24, 0.15),
                       (0.15, 0.17, 0.20), (0.38, 0.36, 0.33)])
    assign(ob, simple_material("ramp", tone, rng.uniform(0.35, 0.7)))
    add_rb(ob, "PASSIVE", "MESH", friction=rng.uniform(0.12, 0.30))
    return ob, {"height_m": round(height, 3), "width_m": round(w, 3),
                "incline_deg": round(math.degrees(incline), 1),
                "length_m": round(length, 3)}


def launch_rolling(ob, direction, speed, start):
    """Give a body an initial velocity by driving it kinematically for 3 frames."""
    base = Vector(start)
    step = Vector(direction).normalized() * (speed / FPS)
    ob.rigid_body.kinematic = True
    ob.keyframe_insert("rigid_body.kinematic", frame=1)
    for k, f in enumerate((1, 2, 3)):
        ob.location = base + step * k
        ob.keyframe_insert("location", frame=f)
    ob.rigid_body.kinematic = False
    ob.keyframe_insert("rigid_body.kinematic", frame=4)
    ob.location = base


def place_dressing(rng, lib, env, n, cam_info):
    """Heavy set dressing: passive colliders that make it a real place.

    Separation from the camera is ANGULAR, not radial. Pushing everything outside the
    camera's swept radius does stop the camera orbiting through a cabinet, but it also
    exiles all the furniture to 5-12 m where it is out of frame, leaving the shot an
    empty white void. Instead most dressing goes in the arc *behind* the action, as
    seen from the camera: close enough to fill the background, but far enough around
    the circle that the camera never reaches it.
    """
    placed = []
    cls = "outdoor" if env["kind"] == "outdoor" else "dressing"
    recs = lib.sample(rng, cls, n * 3)
    outer = env["bound"] - 0.2
    cam_r = cam_info["radius_max"]
    # the camera lives around this azimuth; the far arc is the opposite side
    cam_mid = cam_info["azimuth_mid"]
    cam_half = cam_info["azimuth_half_span"]

    for rec in recs:
        if len(placed) >= n:
            break
        target = rng.uniform(0.55, 2.1) if cls == "dressing" else rng.uniform(0.4, 1.6)
        ob = instance_asset(rec, target, f"dress_{len(placed)}")
        if ob is None:
            continue
        br = max(ob.dimensions.x, ob.dimensions.y) / 2.0       # footprint radius

        pos = None
        if rng.random() < 0.78:
            # background arc: at least 75 deg clear of any camera azimuth
            off = math.radians(rng.uniform(75, 180)) * rng.choice([1, -1])
            ang = cam_mid + cam_half * rng.uniform(-1, 1) + off
            rad = rng.uniform(ACTION_RADIUS + 0.9, min(ACTION_RADIUS + 3.6, outer))
            if rad > ACTION_RADIUS + 0.5:
                pos = (ang, rad)
        if pos is None:
            # fallback: anywhere, but outside the camera ring with radial clearance
            inner = cam_r + br + 0.55
            if inner <= outer:
                pos = (rng.uniform(0, 2 * math.pi), rng.uniform(inner, outer))
        if pos is None:
            bpy.data.objects.remove(ob, do_unlink=True)
            continue

        ang, rad = pos
        ob.location = (math.cos(ang) * rad, math.sin(ang) * rad, ob.dimensions.z / 2)
        ob.rotation_euler = (0, 0, rng.uniform(0, 2 * math.pi))
        add_rb(ob, "PASSIVE", "MESH", friction=0.7)
        placed.append({"ob": ob, "rec": rec, "bound_radius": br})
    return placed


def min_camera_clearance(scn, cam, dressing):
    """Closest approach between the camera path and any dressing bounding sphere."""
    worst = 1e9
    for f in range(1, NFRAMES + 1):
        scn.frame_set(f)
        cl = cam.matrix_world.translation
        for d in dressing:
            ob = d["ob"]
            c = bbox_center_world(ob)
            r = max(ob.dimensions) / 2.0
            worst = min(worst, (Vector(cl) - c).length - r)
    return worst


def place_interactables(rng, lib, env, event):
    """Small loose props -- these are what the inserted object gets to disturb.

    `event` picks an ARRANGEMENT, not a motion. Everything is placed at rest and then
    pre-settled (see presettle), so nothing drifts or topples on its own before the
    insertion acts: every bit of movement in video B is caused by the inserted object.
    """
    dyn = []
    n = rng.randint(4, 7)
    recs = lib.sample(rng, "interactable", n * 2)
    idx = 0

    def make(rec, target, loc, rot=None):
        nonlocal idx
        ob = instance_asset(rec, target, f"prop_{idx}")
        if ob is None:
            return None
        idx += 1
        ob.location = loc
        ob.rotation_euler = rot or (0, 0, rng.uniform(0, 2 * math.pi))
        mass = max(0.15, min(3.0, 12.0 * (target ** 3) * rng.uniform(0.6, 1.6)))
        shape = "SPHERE" if is_ballish(ob) else "CONVEX_HULL"
        add_rb(ob, "ACTIVE", shape, mass=mass,
               friction=rng.uniform(0.5, 0.85), restitution=rng.uniform(0.05, 0.25))
        # props should settle near the action zone rather than skate off across the
        # floor -- otherwise there is nothing left for the inserted object to hit
        ob.rigid_body.linear_damping = rng.uniform(0.18, 0.34)
        ob.rigid_body.angular_damping = rng.uniform(0.30, 0.55)
        return ob

    ri = 0
    if event == "stack":
        # a neat, stable stack -- it stays up until something hits it
        cx, cy = rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)
        z = 0.0
        for i in range(min(len(recs), rng.randint(3, 5))):
            t = rng.uniform(0.18, 0.30)
            ob = make(recs[ri % len(recs)], t, (cx, cy, z + t / 2 + 0.002))
            ri += 1
            if ob:
                z += ob.dimensions.z
                dyn.append(ob)
        for _ in range(rng.randint(1, 3)):
            ob = make(recs[ri % len(recs)], rng.uniform(0.15, 0.28),
                      (rng.uniform(-ACTION_RADIUS, ACTION_RADIUS),
                       rng.uniform(-ACTION_RADIUS, ACTION_RADIUS), 0.12))
            ri += 1
            if ob:
                ob.location.z = ob.dimensions.z / 2 + 0.002
                dyn.append(ob)

    elif event == "row":
        # standing in a line: a ball through this reads as an unmistakable chain
        # reaction, and none of it happens unless something arrives
        n_d = rng.randint(5, 8)
        ang = rng.uniform(0, 2 * math.pi)
        step = rng.uniform(0.20, 0.28)
        for i in range(n_d):
            t = rng.uniform(0.24, 0.32)
            px = math.cos(ang) * (i - n_d / 2) * step
            py = math.sin(ang) * (i - n_d / 2) * step
            ob = make(recs[ri % len(recs)], t, (px, py, t / 2 + 0.002),
                      rot=(0, 0, ang + math.pi / 2))
            ri += 1
            if ob:
                dyn.append(ob)

    elif event == "cluster":
        # a tight group, touching, so one impact propagates through the lot
        cx, cy = rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25)
        for i in range(min(len(recs), rng.randint(4, 7))):
            t = rng.uniform(0.16, 0.30)
            a = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(0.0, 0.42)
            ob = make(recs[ri % len(recs)], t,
                      (cx + math.cos(a) * r, cy + math.sin(a) * r, 0.1))
            ri += 1
            if ob:
                ob.location.z = ob.dimensions.z / 2 + 0.002
                dyn.append(ob)

    else:  # "scatter": loosely spread across the action zone
        for i in range(min(len(recs), rng.randint(4, 6))):
            t = rng.uniform(0.16, 0.32)
            ob = make(recs[ri % len(recs)], t,
                      (rng.uniform(-ACTION_RADIUS, ACTION_RADIUS),
                       rng.uniform(-ACTION_RADIUS, ACTION_RADIUS), 0.1))
            ri += 1
            if ob:
                ob.location.z = ob.dimensions.z / 2 + 0.002
                dyn.append(ob)

    return dyn


def presettle(scn, dyn, floor_z=0.0):
    """Let the props come to rest, then make that resting state the frame-1 state.

    Placing props by hand always leaves them slightly intersecting or floating, so the
    first second of the clip is objects twitching and dropping for no visible reason.
    Here we run a pre-roll, read the settled transforms, discard the cache, and write
    those transforms back as the initial condition. Frame 1 is then a scene genuinely
    at rest, and anything that moves later moves because the inserted object made it.

    Returns the list of props that survived (anything that fell through the floor or
    was ejected across the room is dropped).
    """
    rbw = scn.rigidbody_world
    old_end = scn.frame_end
    rbw.point_cache.frame_start = 1
    rbw.point_cache.frame_end = PRESETTLE_FRAMES
    scn.frame_end = PRESETTLE_FRAMES
    bake(scn)

    scn.frame_set(PRESETTLE_FRAMES)
    settled = {}
    for o in dyn:
        settled[o.name] = (o.matrix_world.translation.copy(),
                           o.matrix_world.to_quaternion())

    try:
        bpy.ops.ptcache.free_bake_all()
    except Exception:
        pass

    keep = []
    for o in dyn:
        loc, quat = settled[o.name]
        if loc.z < floor_z - 0.35 or Vector((loc.x, loc.y, 0)).length > 6.0:
            bpy.data.objects.remove(o, do_unlink=True)     # fell through or flew off
            continue
        o.animation_data_clear()          # nothing keyframed may fight the new state
        o.rotation_mode = "QUATERNION"
        o.location = loc
        o.rotation_quaternion = quat
        keep.append(o)

    scn.frame_end = old_end
    rbw.point_cache.frame_start = 1
    rbw.point_cache.frame_end = NFRAMES
    scn.frame_set(1)
    return keep


# ---------------------------------------------------------------- camera

def build_camera(rng, scn, env):
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = rng.uniform(28, 52)
    cam = bpy.data.objects.new("Camera", cam_data)
    scn.collection.objects.link(cam)
    scn.camera = cam
    cam.rotation_mode = "QUATERNION"

    move = rng.choice(CAMERA_MOVES)
    bound = env["bound"]
    # keep the camera close enough that the ~2.6 m action zone fills the frame
    r_hi = max(2.6, min(3.9, bound - 1.6))
    r0 = rng.uniform(2.5, r_hi)
    a0 = rng.uniform(0, 2 * math.pi)
    z0 = rng.uniform(1.0, 2.1)
    target = Vector((rng.uniform(-0.25, 0.25), rng.uniform(-0.25, 0.25),
                     rng.uniform(0.25, 0.6)))

    if move == "orbit":
        sweep = math.radians(rng.uniform(18, 55)) * rng.choice([1, -1])
        r1, z1, a1 = r0, z0 + rng.uniform(-0.2, 0.2), a0 + sweep
    elif move == "orbit_wide":
        # a long lateral sweep: the scene rotates noticeably behind the action
        sweep = math.radians(rng.uniform(60, 105)) * rng.choice([1, -1])
        r1, z1, a1 = r0, z0 + rng.uniform(-0.3, 0.3), a0 + sweep
    elif move == "dolly":
        r1 = max(2.2, r0 - rng.uniform(0.5, 1.1)) if rng.random() < 0.5 \
            else min(r0 + rng.uniform(0.5, 1.1), r_hi + 0.4)
        z1, a1 = z0 + rng.uniform(-0.15, 0.15), a0 + math.radians(rng.uniform(-6, 6))
    elif move == "crane":
        r1, a1 = r0, a0 + math.radians(rng.uniform(-8, 8))
        z1 = max(0.7, min(2.8, z0 + rng.uniform(-0.8, 1.0)))
    elif move == "crane_orbit":
        # rise or fall while swinging round: the most cinematic of the set
        r1 = max(2.3, min(r0 + rng.uniform(-0.6, 0.6), r_hi + 0.3))
        a1 = a0 + math.radians(rng.uniform(25, 50)) * rng.choice([1, -1])
        z1 = max(0.7, min(2.9, z0 + rng.uniform(-0.9, 1.1)))
    elif move == "truck":
        r1, z1 = r0, z0
        a1 = a0 + math.radians(rng.uniform(10, 26)) * rng.choice([1, -1])
    elif move == "push_in_low":
        # low, close push toward the action -- the insertion reads large in frame
        z0 = rng.uniform(0.35, 0.8)
        r0 = min(r0, r_hi)
        r1 = max(1.9, r0 - rng.uniform(0.7, 1.4))
        z1, a1 = z0 + rng.uniform(-0.1, 0.15), a0 + math.radians(rng.uniform(-8, 8))
    else:   # static_handheld
        r1, z1, a1 = r0, z0, a0

    # Handheld motion is LOW frequency -- a slow drift, roughly 0.2-1 Hz. Independent
    # per-frame Gaussian noise is white noise: it reverses direction every frame, which
    # reads as a vibrating camera rather than a held one. Measured at 5.3 px of image
    # shift per frame on a crane shot before this was fixed.
    def drift_axes(rand, amp):
        """Three smooth 1-D oscillators, one per axis."""
        axes = []
        for _ in range(3):
            comps = [(rand.uniform(0.15, 0.45), rand.uniform(0, 2 * math.pi), 1.00),
                     (rand.uniform(0.45, 0.9), rand.uniform(0, 2 * math.pi), 0.45),
                     (rand.uniform(0.9, 1.6), rand.uniform(0, 2 * math.pi), 0.18)]
            norm = sum(w for _, _, w in comps)
            axes.append((comps, amp / norm))
        return axes

    def drift_at(axes, t):
        out = []
        for comps, scale in axes:
            v = sum(w * math.sin(2 * math.pi * fr * t + ph) for fr, ph, w in comps)
            out.append(v * scale)
        return Vector(out)

    rand = random.Random(rng.random())
    if move == "static_handheld":
        pos_amp = rng.uniform(0.012, 0.030)     # a held camera breathes a little
        aim_amp = rng.uniform(0.010, 0.028)
    else:
        pos_amp = rng.uniform(0.0, 0.004)       # dolly/crane/orbit ride on hardware
        aim_amp = 0.0
    pos_axes = drift_axes(rand, pos_amp)
    aim_axes = drift_axes(rand, aim_amp) if aim_amp else None

    for f in range(1, NFRAMES + 1):
        t = (f - 1) / (NFRAMES - 1)
        secs = (f - 1) / FPS
        # ease in/out so the move reads as a real camera operator
        te = t * t * (3 - 2 * t)
        r = r0 + (r1 - r0) * te
        a = a0 + (a1 - a0) * te
        z = z0 + (z1 - z0) * te
        base = Vector((math.cos(a) * r, math.sin(a) * r, z))
        loc = base + drift_at(pos_axes, secs)
        # Aim from the SMOOTH path, not the drifted position: feeding jitter through
        # look-at converts millimetres of translation into degrees of rotation, and
        # rotation noise swings the whole frame.
        aim_target = target + (drift_at(aim_axes, secs) if aim_axes else Vector((0, 0, 0)))
        cam.location = loc
        cam.rotation_quaternion = look_at_quat(base, aim_target)
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)

    if cam.animation_data and cam.animation_data.action:
        for fc in cam.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

    return cam, {"move": move, "lens": cam_data.lens, "target": tuple(target),
                 "radius_max": round(max(r0, r1), 4), "radius_min": round(min(r0, r1), 4),
                 "height_max": round(max(z0, z1), 4),
                 "azimuth_mid": (a0 + a1) / 2.0,
                 "azimuth_half_span": abs(a1 - a0) / 2.0}


def ndc_ray(scn, cam, u, v):
    """World-space ray direction through normalised frame coords (u,v) in [0,1]."""
    tr, br, bl, tl = cam.data.view_frame(scene=scn)
    top = tl.lerp(tr, u)
    bot = bl.lerp(br, u)
    p = bot.lerp(top, v)
    return (cam.matrix_world.to_3x3() @ p).normalized()


def project_ndc(scn, cam, world_pt):
    """World point -> (u,v,depth). u,v in [0,1] means inside frame."""
    mat = cam.matrix_world.inverted()
    p = mat @ Vector(world_pt)
    if abs(p.z) < 1e-9 or p.z > 0:
        return None
    tr, br, bl, tl = cam.data.view_frame(scene=scn)
    # view_frame corners are at some local z; rescale to the point's depth
    zf = tr.z
    sx = p.x * (zf / p.z)
    sy = p.y * (zf / p.z)
    u = (sx - tl.x) / (tr.x - tl.x) if abs(tr.x - tl.x) > 1e-12 else 0.5
    v = (sy - br.y) / (tr.y - br.y) if abs(tr.y - br.y) > 1e-12 else 0.5
    return (u, v, -p.z)


# ---------------------------------------------------------------- the inserter

# Empirical: a rolling body loses ~30% of its ideal straight-line distance to friction
# over the first ~1.5 s, so aim a bit hot when solving for the launch speed.
ROLL_EFFICIENCY = 0.66


def place_inserter(rng, lib, scn, cam, env, dyn_props, dressing, traj_a):
    """Put the inserted object where it is *visible in frame 1* and aimed at where the
    scene's props will ACTUALLY be when it arrives.

    Aiming at the origin does not work: the baseline event scatters the props out of
    the action zone long before a ball launched at t=0 can cross it, so the ball sails
    through empty floor and the pair has zero divergence. Instead we use the branch-A
    trajectories (already simulated, and cheap) to pick an interception point in space
    AND time, then solve for the launch speed that gets there.

    Returns (object, info) or (None, reason).
    """
    scn.frame_set(1)
    style = rng.choice(INSERT_STYLES)
    recs = lib.sample(rng, "inserter", 8)
    for rec in recs:
        if BALLS_ONLY:
            # keep the ball's real diameter; a basketball should look like a basketball
            size = float(rec.get("max_dim") or (rec.get("dims") or [0.24])[0])
        else:
            size = rng.uniform(*INSERT_SIZE_RANGE)
        ob = instance_asset(rec, size, "INSERTED")
        if ob is None:
            continue
        radius = max(ob.dimensions) / 2.0

        # Sample the START POSITION IN WORLD SPACE, then require it to be visible in
        # frame 1. Doing it this way round (rather than casting a ray through a chosen
        # pixel) lets us control the thing that actually matters for the physics --
        # how far the object has to travel before it reaches the cluster -- instead of
        # leaving it to wherever the frustum happens to meet the floor.
        placed = False
        u = v = 0.5
        run_up_lo = ACTION_RADIUS + 0.8
        run_up_hi = min(ACTION_RADIUS + 2.8, env["bound"] - 0.35)
        if run_up_hi <= run_up_lo:
            run_up_hi = run_up_lo + 0.4

        # Silhouette size is decided by where we put the ball, so test it INSIDE the
        # search rather than accepting a spot and failing the gate afterwards. At true
        # scale a 21 cm volleyball at 4.5 m covers only 0.37% of frame, so placements
        # too far from the camera have to be rejected and retried, not merely noticed.
        dd = sorted(ob.dimensions, reverse=True)
        eff_r = math.sqrt(max(1e-9, dd[0] * dd[1])) / 2.0
        focal_px = RES_X * (cam.data.lens / max(1e-6, cam.data.sensor_width))

        def coverage_at(depth):
            pr = focal_px * (eff_r / max(1e-6, depth))
            return math.pi * pr * pr / (RES_X * RES_Y)

        for _ in range(240):
            ang = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(run_up_lo, run_up_hi)
            p = Vector((math.cos(ang) * rad, math.sin(ang) * rad, radius))

            proj = project_ndc(scn, cam, p)
            if proj is None:
                continue
            u, v, depth = proj
            if not (0.06 < u < 0.94 and 0.06 < v < 0.94):
                continue
            if depth < radius * 3.0:              # not jammed against the lens
                continue
            # must be big enough in frame 1 to be a usable insertion target
            cov = coverage_at(depth)
            if not (GATE_MIN_MASK_FRAC * 1.25 <= cov <= GATE_MAX_MASK_FRAC):
                continue

            too_close = False
            for other in list(dyn_props) + [d["ob"] for d in dressing]:
                clear = radius + max(other.dimensions) / 2 + 0.12
                if (bbox_center_world(other) - p).length < clear:
                    too_close = True
                    break
            if too_close:
                continue
            lift = rng.uniform(0.25, 0.7) if style == "bounce" else 0.0
            ob.location = (p.x, p.y, radius + lift)
            placed = True
            break

        if not placed:
            bpy.data.objects.remove(ob, do_unlink=True)
            continue

        # --- solve for an interception, in space and time ---
        # pick a contact frame, then a prop that is still somewhere sane at that frame
        start_xy = Vector((ob.location.x, ob.location.y, 0.0))
        intercept = None
        for _ in range(160):
            f_star = rng.randint(10, 38)
            cands = []
            for name, pts in traj_a.items():
                q = Vector(pts[f_star - 1])
                q.z = 0.0
                if q.length < 2.2:                  # ignore props already flung away
                    cands.append((name, q))
            if not cands:
                continue
            name, tgt = cands[rng.randrange(len(cands))]
            aim_v = tgt - start_xy
            dist = aim_v.length
            if dist < 0.45:
                continue
            # The collision itself must happen well inside the frame at the moment it
            # happens, otherwise the object rolls in and does its work off the edge --
            # the single largest source of rejected samples.
            scn.frame_set(f_star)
            hit = project_ndc(scn, cam, (tgt.x, tgt.y, radius))
            scn.frame_set(1)
            if hit is None or not (0.15 < hit[0] < 0.85 and 0.15 < hit[1] < 0.85):
                continue
            t_star = (f_star - 1) / FPS
            speed = dist / max(1e-6, ROLL_EFFICIENCY * t_star)
            if not (INSERT_SPEED_RANGE[0] <= speed <= INSERT_SPEED_RANGE[1]):
                continue
            # Will the ball still be ON SCREEN through the impact and just after?
            # Solve it here from the straight-line roll instead of discovering it two
            # simulation bakes later: the ball travels speed*efficiency*t along `aim`,
            # so sample that line at several frames and require every point in frame.
            aim_u = aim_v.normalized()
            win_end = min(NFRAMES, f_star + GATE_INFRAME_WINDOW_PAD)
            path_ok = True
            for wf in (1, f_star // 2 or 1, f_star, (f_star + win_end) // 2, win_end):
                travelled = speed * ROLL_EFFICIENCY * ((wf - 1) / FPS)
                pt = start_xy + aim_u * travelled
                scn.frame_set(wf)
                pr = project_ndc(scn, cam, (pt.x, pt.y, radius))
                if pr is None or not (0.02 < pr[0] < 0.98 and 0.02 < pr[1] < 0.98):
                    path_ok = False
                    break
            scn.frame_set(1)
            if not path_ok:
                continue

            intercept = (name, tgt, aim_u, dist, f_star, speed)
            break

        if intercept is None:
            bpy.data.objects.remove(ob, do_unlink=True)
            continue
        tgt_name, tgt_xy, aim, dist_to_target, f_star, speed = intercept
        shape = "SPHERE" if is_ballish(ob) else "CONVEX_HULL"
        if BALLS_ONLY:
            # real volume x a density appropriate to what it is: a bowling ball must
            # plough through the props, a beach ball must be deflected by them
            vol = (4.0 / 3.0) * math.pi * (radius ** 3)
            mass = max(0.05, min(20.0, vol * ball_density(rec.get("name"))))
        else:
            mass = max(0.6, min(14.0, 110.0 * (size ** 3) * rng.uniform(0.9, 2.0)))
        fric, rest = rng.uniform(0.30, 0.55), rng.uniform(0.1, 0.4)
        # Enough rolling resistance to come to rest after the impact. With near-zero
        # damping the ball sailed on for up to 38 m and left frame, which was the single
        # biggest cause of rejected samples once the scene stopped scattering itself.
        lin_d, ang_d = rng.uniform(0.025, 0.06), rng.uniform(0.05, 0.14)

        if style == "bounce":
            rest = rng.uniform(0.55, 0.8)          # arrives hopping
            fric = rng.uniform(0.2, 0.4)
            lin_d = rng.uniform(0.015, 0.04)
        elif style == "heavy_slow":
            mass *= rng.uniform(3.0, 7.0)          # ploughs through instead of deflecting
            rest = rng.uniform(0.02, 0.15)
            lin_d = rng.uniform(0.04, 0.09)
        elif style == "fast_light":
            mass *= rng.uniform(0.25, 0.5)         # scatters off what it hits
            rest = rng.uniform(0.35, 0.6)
            lin_d = rng.uniform(0.04, 0.09)

        add_rb(ob, "ACTIVE", shape, mass=mass, friction=fric, restitution=rest)
        ob.rigid_body.linear_damping = lin_d
        ob.rigid_body.angular_damping = ang_d
        ob.pass_index = INSERTER_PASS_INDEX

        base = ob.location.copy()
        step = aim * (speed / FPS)
        ob.rigid_body.kinematic = True
        ob.keyframe_insert("rigid_body.kinematic", frame=1)
        for k, f in enumerate((1, 2, 3)):
            ob.location = base + step * k
            ob.keyframe_insert("location", frame=f)
        ob.rigid_body.kinematic = False
        ob.keyframe_insert("rigid_body.kinematic", frame=4)
        ob.location = base

        # predict how much of frame 1 this object will cover, so we can reject a
        # too-small or too-huge insertion BEFORE spending 6 GPU-minutes on it
        # Effective silhouette radius from the two LARGEST bbox extents, not from
        # max_dim/2: a wheel or a toy car projects a fraction of the disc that its
        # longest axis would imply, and overestimating here wastes a whole B render.
        dist = (Vector(base) - cam.matrix_world.translation).length
        pred_cov = coverage_at(dist)

        return ob, {"asset": rec.get("name"),
                    # what the object IS, for captioning and VLM conditioning; the raw
                    # BlenderKit name is kept above for provenance
                    "object_label": canonical_label(rec.get("name"), rec.get("tags")),
                    "object_tags": (rec.get("tags") or [])[:12],
                    "asset_id": rec.get("asset_base_id"),
                    "size_m": round(size, 4), "mass_kg": round(mass, 3),
                    "style": style,
                    "speed_mps": round(speed, 3), "shape": shape,
                    "start": tuple(round(c, 4) for c in base),
                    "aim": tuple(round(c, 4) for c in aim),
                    "frame1_ndc": (round(u, 4), round(v, 4)),
                    "cam_distance_m": round(dist, 4),
                    "predicted_mask_frac": round(pred_cov, 6),
                    "intercept_target": tgt_name,
                    "intercept_frame": f_star,
                    "intercept_distance_m": round(dist_to_target, 4)}
    return None, "no inserter could be placed in frame"


# ---------------------------------------------------------------- simulation

def snapshot_state(objs):
    """The exact transforms a simulation must start from."""
    return {o.name: (o.matrix_world.translation.copy(),
                     o.matrix_world.to_quaternion()) for o in objs}


def restore_state(objs, state):
    """Put the props back to their settled start before re-simulating.

    Reading a baked cache writes the result into each object's transform, so after
    simulating one branch the props are left wherever that branch ended. Re-baking
    without restoring starts the next branch from that scattered state -- which made
    video A show objects moving as though struck by something invisible, while the
    gates (computed from the original baseline) still reported a settled scene.
    """
    for o in objs:
        st = state.get(o.name)
        if st is None:
            continue
        loc, quat = st
        o.rotation_mode = "QUATERNION"
        o.location = loc.copy()
        o.rotation_quaternion = quat.copy()


def set_inserter_active(scn, ob, active):
    """Toggle the inserted object in/out of both the solver and the render.

    Removing it from the rigid-body world collection is provably identical to
    deleting it outright (verified to 0.000000000 m over the shared objects), so we
    can flip between the two branches in one process instead of writing and
    reloading a 125 MB .blend per sample.
    """
    coll = scn.rigidbody_world.collection
    present = coll and ob.name in coll.objects
    if active and not present:
        coll.objects.link(ob)
    elif not active and present:
        coll.objects.unlink(ob)
    ob.hide_render = not active
    ob.hide_viewport = not active


def bake(scn, objs=None, state=None):
    """Simulate from a known start.

    Order matters and all three steps are required. Freeing the cache alone is not
    enough: the scene is left on the last frame it was stepped to, and the solver takes
    its initial conditions from the evaluated state at bake time. So rewind to frame 1
    FIRST, then write the settled transforms back, then bake. Getting this wrong made
    branch A start from branch B's scattered end state.
    """
    try:
        bpy.ops.ptcache.free_bake_all()
    except Exception:
        pass
    scn.frame_set(scn.frame_start)
    if objs and state:
        restore_state(objs, state)
        bpy.context.view_layer.update()
    scn.rigidbody_world.point_cache.frame_start = 1
    scn.rigidbody_world.point_cache.frame_end = NFRAMES
    bpy.ops.ptcache.bake_all(bake=True)


def record(scn, objs):
    traj = {o.name: [] for o in objs}
    for f in range(1, NFRAMES + 1):
        scn.frame_set(f)
        for o in objs:
            traj[o.name].append(tuple(o.matrix_world.translation))
    return traj


def traj_max_disp(traj):
    worst = 0.0
    for pts in traj.values():
        p0 = pts[0]
        for p in pts:
            worst = max(worst, max(abs(p[i] - p0[i]) for i in range(3)))
    return worst


def traj_diff(t1, t2):
    """(max positional difference, first frame exceeding 1 mm)."""
    worst, first = 0.0, None
    names = [n for n in t1 if n in t2]
    for f in range(NFRAMES):
        fmax = 0.0
        for n in names:
            p, q = t1[n][f], t2[n][f]
            fmax = max(fmax, max(abs(p[i] - q[i]) for i in range(3)))
        worst = max(worst, fmax)
        if first is None and fmax > 1e-3:
            first = f + 1
    return worst, first


def inframe_flags(scn, cam, traj_pts):
    """Per-frame: is the inserted object inside the frame?"""
    flags = []
    for f in range(1, NFRAMES + 1):
        scn.frame_set(f)
        pr = project_ndc(scn, cam, traj_pts[f - 1])
        flags.append(bool(pr and 0.0 <= pr[0] <= 1.0 and 0.0 <= pr[1] <= 1.0))
    return flags


# ---------------------------------------------------------------- rendering

def configure_render(scn, samples=CYCLES_SAMPLES):
    scn.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    n_gpu = 0
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")      # never enable the duplicate CUDA entry too
        n_gpu += int(d.use)
    scn.cycles.device = "GPU" if n_gpu else "CPU"
    scn.cycles.samples = samples
    scn.cycles.use_adaptive_sampling = True
    scn.cycles.adaptive_threshold = ADAPTIVE_THRESHOLD
    scn.cycles.use_denoising = True
    # OPTIX needs the hardware the line above just established may not be there.
    # OpenImageDenoise runs on CPU, so a no-GPU allocation still denoises.
    if n_gpu:
        scn.cycles.denoiser = "OPTIX"
    else:
        try:
            scn.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception as _e:
            print(f"  WARN no OptiX device and OIDN unavailable ({_e}); "
                  f"denoising left at default")
    scn.cycles.max_bounces = MAX_BOUNCES
    scn.cycles.diffuse_bounces = 3
    scn.cycles.glossy_bounces = 3
    scn.cycles.transmission_bounces = 4
    scn.cycles.caustics_reflective = False
    scn.cycles.caustics_refractive = False
    scn.render.resolution_x, scn.render.resolution_y = RES_X, RES_Y
    scn.render.resolution_percentage = 100
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES
    scn.render.film_transparent = False
    scn.render.use_persistent_data = True   # keep BVH/textures across frames (a 12M-tri prop cost 14 s/frame without it)
    try:
        scn.view_settings.view_transform = VIEW_TRANSFORM
        scn.view_settings.look = VIEW_LOOK          # AgX alone reads flat and pale
    except Exception:
        pass
    scn.render.image_settings.file_format = "PNG"
    scn.render.image_settings.color_mode = "RGB"
    scn.render.image_settings.color_depth = "8"
    return n_gpu


def render_frames(scn, outdir):
    os.makedirs(outdir, exist_ok=True)
    scn.render.filepath = os.path.join(outdir, "f")
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    return time.time() - t0


def encode(frames_dir, mp4_path, fps=FPS):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
           "-i", os.path.join(frames_dir, "f%04d.png"),
           "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", mp4_path]
    subprocess.run(cmd, check=True)


def render_first_frame_mask(scn, mask_path):
    """Binary visible silhouette of the inserted object at frame 1, via the IndexOB pass.

    IndexOB records the object index of the front-most surface, so occluders correctly
    cut the mask -- it is the footprint the object actually occupies in the image.
    """
    vl = bpy.context.view_layer
    vl.use_pass_object_index = True

    # Appended BlenderKit objects can carry a pass_index baked into their source .blend.
    # Any that happens to be 1 collides with the inserter's index and lands in the mask
    # -- a bookcase was being marked as the inserted object. Zero everything, then set
    # the inserter to a value nothing else is likely to hold.
    inserter = None
    for ob in bpy.data.objects:
        if ob.name == "INSERTED":
            inserter = ob
        else:
            ob.pass_index = 0
    if inserter is None:
        return None
    inserter.pass_index = INSERTER_PASS_INDEX

    scn.use_nodes = True
    nt = scn.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    thr = nt.nodes.new("CompositorNodeMath")
    # Polarity: BLACK where the object goes, WHITE everywhere else. IndexOB is 1 on the
    # inserted object and 0 elsewhere, so LESS_THAN inverts it to give a white plate
    # with a black hole at the insertion site.
    thr.operation = "LESS_THAN"
    thr.inputs[1].default_value = INSERTER_PASS_INDEX * 0.5
    comp = nt.nodes.new("CompositorNodeComposite")
    idx_socket = rl.outputs.get("IndexOB")
    if idx_socket is None:
        return None
    nt.links.new(idx_socket, thr.inputs[0])
    nt.links.new(thr.outputs[0], comp.inputs["Image"])

    old = (scn.cycles.samples, scn.cycles.use_denoising,
           scn.render.image_settings.color_mode, scn.view_settings.view_transform,
           scn.render.filepath)
    scn.cycles.samples = 8
    scn.cycles.use_denoising = False
    scn.render.image_settings.color_mode = "BW"
    scn.view_settings.view_transform = "Standard"   # no tonemap on a data pass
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


def mask_coverage(path):
    """Fraction of pixels belonging to the INSERTED OBJECT.

    The mask is black on the object and white elsewhere, so the object is the pixels
    BELOW threshold -- counting bright pixels here would measure the background and
    every gate built on it would be inverted.
    """
    img = bpy.data.images.load(path)
    try:
        px = img.pixels[:]
        n_ch = img.channels
        total = img.size[0] * img.size[1]
        obj = 0
        for i in range(0, len(px), n_ch):
            if px[i] < 0.5:
                obj += 1
        return obj / max(1, total)
    finally:
        bpy.data.images.remove(img)


# ---------------------------------------------------------------- captions

def caption(env, event, dressing, inserter_info, cam_info, with_insert):
    place = "indoor room" if env["kind"] == "indoor" else "outdoor area"
    items = []
    for d in dressing[:3]:
        nm = (d["rec"].get("name") or "object").lower()
        items.append(nm)
    dress = ", ".join(items) if items else "a few objects"
    ev = {"stack": "a stack of objects sits on the floor",
          "row": "a row of objects stands in a line",
          "cluster": "a tight group of objects rests on the floor",
          "scatter": "objects are spread across the floor",
          "ramp_insert": "a ball rolls across the floor",
          "ball_down_ramp": "a ramp stands on the floor with objects at its foot",
          }.get(event, "objects rest on the floor")
    mv = {"orbit": "orbiting", "dolly": "dollying", "truck": "tracking",
          "crane": "craning", "static_handheld": "handheld"}[cam_info["move"]]
    if event == "ramp_insert":
        nm = inserter_info.get("rolling_ball") or "ball"
        if not with_insert:
            return (f"A {mv} shot of an {place} with {dress}. "
                    f"{article(nm).capitalize()} {nm} rolls across the floor and "
                    f"continues on its way.")
        return (f"A {mv} shot of an {place} with {dress}. "
                f"{article(nm).capitalize()} {nm} rolls toward a ramp, rides up it, "
                f"slows to a stop and rolls back down the way it came.")

    if event == "ball_down_ramp":
        nm = inserter_info.get("object_label") or "ball"
        if not with_insert:
            return (f"A {mv} shot of an {place} with {dress}. A ramp stands on the "
                    f"floor with objects at its foot, still and undisturbed.")
        return (f"A {mv} shot of an {place} with {dress}. "
                f"{article(nm).capitalize()} {nm} is released at the top of the ramp, "
                f"rolls down and scatters the objects at the bottom.")

    base = f"A {mv} shot of an {place} with {dress}. {ev}, still and undisturbed."
    if not with_insert:
        return base
    nm = inserter_info.get("object_label") or (inserter_info.get("asset") or "object").lower()
    return (f"A {mv} shot of an {place} with {dress}. {ev}. "
            f"{article(nm).capitalize()} {nm} rolls into frame and collides with them, "
            f"knocking them out of place.")


# ---------------------------------------------------------------- driver

def make_ball(rng, lib, name, tries=8):
    """Instance a real ball at true scale, with mass from its material density."""
    for rec in lib.sample(rng, "inserter", tries):
        size = float(rec.get("max_dim") or (rec.get("dims") or [0.24])[0])
        ob = instance_asset(rec, size, name)
        if ob is None:
            continue
        radius = max(ob.dimensions) / 2.0
        vol = (4.0 / 3.0) * math.pi * (radius ** 3)
        mass = max(0.05, min(20.0, vol * ball_density(rec.get("name"))))
        add_rb(ob, "ACTIVE", "SPHERE", mass=mass,
               friction=rng.uniform(0.25, 0.45), restitution=rng.uniform(0.1, 0.35))
        ob.rigid_body.linear_damping = rng.uniform(0.02, 0.05)
        ob.rigid_body.angular_damping = rng.uniform(0.04, 0.10)
        ob.pass_index = 0
        return ob, {"asset": rec.get("name"),
                    "object_label": canonical_label(rec.get("name"), rec.get("tags")),
                    "object_tags": (rec.get("tags") or [])[:12],
                    "asset_id": rec.get("asset_base_id"),
                    "size_m": round(size, 4), "mass_kg": round(mass, 3),
                    "radius_m": round(radius, 4)}
    return None, None


def build_ramp_scene(seed, lib):
    """Batch 2 -- the counterfactual is a ramp.

    ramp_insert    : a ball is ALREADY rolling in video A and simply carries on.
                     In B a ramp is inserted in its path, so it climbs, slows, stops
                     and rolls back. The inserted object is static geometry that
                     rewrites the motion of something already moving -- the inverse of
                     batch 1, where a moving object disturbed a static scene.

    ball_down_ramp : the ramp is part of the scene. A ball is inserted at the top,
                     rolls down and scatters the props waiting at the bottom.
    """
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES

    mode = rng.choice(RAMP_MODES)
    env = build_outdoor(rng, lib) if rng.random() < 0.45 else build_indoor(rng, lib)
    cam, cam_info = build_camera(rng, scn, env)
    dressing = place_dressing(rng, lib, env, rng.randint(3, 5), cam_info)

    clearance = min_camera_clearance(scn, cam, dressing) if dressing else 1e9
    cam_info["min_clearance_m"] = round(min(clearance, 999.0), 4)
    if clearance < GATE_MIN_CAM_CLEARANCE:
        return None, f"camera passes through set dressing ({clearance:.3f} m)"

    rbw = scn.rigidbody_world
    rbw.substeps_per_frame = SUBSTEPS
    rbw.solver_iterations = SOLVER_ITERS
    rbw.point_cache.frame_start = 1
    rbw.point_cache.frame_end = NFRAMES

    scn.frame_set(1)
    g = 9.81

    if mode == "ramp_insert":
        # Props first and settled while the scene is otherwise EMPTY. Creating the
        # roller first meant it ploughed through them during the 90-frame pre-roll and
        # that scattered arrangement became the "settled" state, so branch A then
        # showed props moving and every sample self-rejected.
        props = []
        prop_state = {}

        ball, ball_info = make_ball(rng, lib, "ROLLER")
        if ball is None:
            return None, "no ball could be instanced"
        radius = ball_info["radius_m"]
        # a rolling ball should keep its energy until it meets the ramp
        ball.rigid_body.linear_damping = rng.uniform(0.005, 0.02)
        ball.rigid_body.angular_damping = rng.uniform(0.02, 0.06)

        # Lay the run across the frame: start on one side, travel toward the other,
        # with the ramp planted partway along so the climb happens on camera.
        placed = None
        for _ in range(200):
            heading = rng.uniform(0, 2 * math.pi)
            aim = Vector((math.cos(heading), math.sin(heading), 0.0))
            start = -aim * rng.uniform(1.4, 3.0)
            start.z = radius
            speed = rng.uniform(2.0, 3.4)          # keeps the ramp furniture-sized
            f_hit = rng.randint(12, 34)
            run = speed * ROLL_EFFICIENCY * ((f_hit - 1) / FPS)
            ramp_at = start + aim * run
            if ramp_at.length > env["bound"] - 1.2:
                continue

            # both the ball at frame 1 and the ramp must be in shot
            p1 = project_ndc(scn, cam, tuple(start))
            scn.frame_set(f_hit)
            p2 = project_ndc(scn, cam, (ramp_at.x, ramp_at.y, radius))
            scn.frame_set(1)
            if p1 is None or p2 is None:
                continue
            if not (0.05 < p1[0] < 0.95 and 0.05 < p1[1] < 0.95):
                continue
            if not (0.12 < p2[0] < 0.88 and 0.12 < p2[1] < 0.88):
                continue
            focal_px = RES_X * (cam.data.lens / max(1e-6, cam.data.sensor_width))
            cov = math.pi * (focal_px * radius / max(1e-6, p1[2])) ** 2 / (RES_X * RES_Y)
            if cov < GATE_MIN_MASK_FRAC:
                continue
            placed = (aim, start, speed, f_hit, ramp_at)
            break

        if placed is None:
            bpy.data.objects.remove(ball, do_unlink=True)
            return None, "no rolling run fits in frame"
        aim, start, speed, f_hit, ramp_at = placed

        ball.location = start
        launch_rolling(ball, aim, speed, start)

        # A rolling sphere carries rotational energy, so it climbs h = 0.7*v^2/g.
        # Size the ramp from that with margin, or the ball crests it and never returns.
        v_hit = speed * 0.92          # low damping now, so little is lost en route
        height = min(1.6, max(0.35, RAMP_CLIMB_COEFF * (v_hit ** 2) / g * RAMP_HEIGHT_MARGIN))
        # the wedge's low edge must face the oncoming ball
        ramp, ramp_info = make_ramp(rng, (ramp_at.x, ramp_at.y),
                                    math.atan2(aim.y, aim.x), height, name="INSERTED",
                                    incline_range=(18.0, 27.0))
        ramp_info.update({"mode": mode, "ball_speed_mps": round(speed, 3),
                          "predicted_climb_m": round(RAMP_CLIMB_COEFF * v_hit ** 2 / g, 3),
                          "impact_frame_est": f_hit})
        ramp_info.update({k: v for k, v in ball_info.items()
                          if k in ("asset", "object_label", "size_m", "mass_kg")})
        ramp_info["object_label"] = "ramp"
        ramp_info["rolling_ball"] = ball_info["object_label"]

        tracked = [ball] + props

        # The ball is mid-run at frame 1 by design, so its launch keyframes are its
        # start state; the props carry the transforms captured before it existed.
        settled_state = dict(prop_state)
        settled_state.update(snapshot_state([ball]))

        # branch A: no ramp -- the ball just carries on across the floor
        set_inserter_active(scn, ramp, False)
        bake(scn, tracked, settled_state)
        traj_a = record(scn, tracked)

        return {"scn": scn, "env": env, "event": mode, "dressing": dressing,
                "dyn": tracked, "settle_exempt": [ball.name],
                "cam": cam, "cam_info": cam_info,
                "inserter": ramp, "ins_info": ramp_info, "traj_a": traj_a,
                "settled_state": settled_state, "roller": ball,
                "ramp": ramp, "mode": mode, "rng": rng}, None

    # ---- ball_down_ramp: the ramp is scenery, the ball is the insertion -----------
    # Search for a ramp placement whose TOP is on camera. A 16-degree incline at 1.1 m
    # high is 4 m long, which pushed the release point right out of frame, so batch-2
    # scenery ramps are steeper and therefore compact.
    scn.frame_set(1)
    chosen = None
    for _ in range(200):
        heading = rng.uniform(0, 2 * math.pi)
        aim = Vector((math.cos(heading), math.sin(heading), 0.0))
        height = rng.uniform(0.5, 1.0)
        incline = rng.uniform(30.0, 42.0)
        length = height / math.tan(math.radians(incline))
        foot = rng.uniform(1.3, 2.0)
        ramp_at = -aim * foot
        top_xy = -aim * (foot + length * 0.85)
        if (foot + length) > env["bound"] - 0.8:
            continue
        pr = project_ndc(scn, cam, (top_xy.x, top_xy.y, height * 0.9))
        if pr is None or not (0.08 < pr[0] < 0.92 and 0.08 < pr[1] < 0.92):
            continue
        chosen = (aim, height, incline, ramp_at)
        break
    if chosen is None:
        return None, "no ramp placement puts the release point in frame"
    aim, height, incline, ramp_at = chosen

    # facing -aim so the incline rises away from the action and the ball rolls DOWN
    # toward the props at the origin
    ramp, ramp_info = make_ramp(rng, (ramp_at.x, ramp_at.y),
                                math.atan2(-aim.y, -aim.x), height,
                                name="RAMP_SCENERY",
                                incline_range=(incline, incline))
    ramp_info["mode"] = mode
    props = place_interactables(rng, lib, env, rng.choice(["cluster", "row", "scatter"]))
    if not props:
        return None, "no props could be placed at the foot of the ramp"

    props = presettle(scn, props)
    if not props:
        return None, "no props survived the settle pre-roll"
    settled_state = snapshot_state(props)
    bake(scn, props, settled_state)
    traj_a = record(scn, props)

    # release the ball at the top of the incline, nudged so it starts down
    ball, ball_info = make_ball(rng, lib, "INSERTED")
    if ball is None:
        return None, "no ball could be instanced"
    radius = ball_info["radius_m"]
    top = Vector((ramp_at.x, ramp_at.y, 0.0)) - aim * (height / math.tan(
        math.radians(ramp_info["incline_deg"]))) * 0.85
    top.z = height * 0.9 + radius

    scn.frame_set(1)
    pr = project_ndc(scn, cam, tuple(top))
    if pr is None or not (0.05 < pr[0] < 0.95 and 0.05 < pr[1] < 0.95):
        bpy.data.objects.remove(ball, do_unlink=True)
        return None, "ball release point is not in frame"
    focal_px = RES_X * (cam.data.lens / max(1e-6, cam.data.sensor_width))
    cov = math.pi * (focal_px * radius / max(1e-6, pr[2])) ** 2 / (RES_X * RES_Y)
    if not (GATE_MIN_MASK_FRAC <= cov <= GATE_MAX_MASK_FRAC):
        bpy.data.objects.remove(ball, do_unlink=True)
        return None, f"ball would cover {cov:.4f} of frame 1"

    ball.location = top
    ball.pass_index = INSERTER_PASS_INDEX
    launch_rolling(ball, aim, rng.uniform(0.6, 1.4), top)
    ball_info.update({"mode": mode, "object_label": ball_info["object_label"],
                      "ramp": ramp_info, "release_height_m": round(top.z, 3)})

    return {"scn": scn, "env": env, "event": mode, "dressing": dressing,
            "dyn": props, "settle_exempt": [], "cam": cam, "cam_info": cam_info,
            "inserter": ball, "ins_info": ball_info, "traj_a": traj_a,
            "settled_state": settled_state, "ramp": ramp, "mode": mode,
            "rng": rng}, None


def build_scene(seed, lib):
    if BATCH == 2:
        return build_ramp_scene(seed, lib)
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.fps = FPS
    scn.frame_start, scn.frame_end = 1, NFRAMES

    env = build_outdoor(rng, lib) if rng.random() < 0.42 else build_indoor(rng, lib)
    event = rng.choice(["stack", "row", "cluster", "scatter"])

    # camera first: dressing placement depends on where the camera will travel
    cam, cam_info = build_camera(rng, scn, env)
    dressing = place_dressing(rng, lib, env, rng.randint(4, 7), cam_info)
    dyn = place_interactables(rng, lib, env, event)
    if not dyn:
        return None, "no interactables could be placed"

    clearance = min_camera_clearance(scn, cam, dressing) if dressing else 1e9
    cam_info["min_clearance_m"] = round(min(clearance, 999.0), 4)
    if clearance < GATE_MIN_CAM_CLEARANCE:
        return None, f"camera passes through set dressing (clearance {clearance:.3f} m)"

    rbw = scn.rigidbody_world
    rbw.substeps_per_frame = SUBSTEPS
    rbw.solver_iterations = SOLVER_ITERS
    rbw.point_cache.frame_start = 1
    rbw.point_cache.frame_end = NFRAMES

    # Bring the props to rest and adopt that as the frame-1 state, so nothing moves
    # before the insertion does.
    dyn = presettle(scn, dyn)
    if not dyn:
        return None, "no props survived the settle pre-roll"
    settled_state = snapshot_state(dyn)

    # Simulate branch A *before* the inserted object exists. We need these trajectories
    # anyway, and they tell us where the props will be at any given frame -- which is
    # what the insertion has to be aimed at.
    bake(scn)
    traj_a = record(scn, dyn)

    inserter, ins_info = place_inserter(rng, lib, scn, cam, env, dyn, dressing, traj_a)
    if inserter is None:
        return None, ins_info
    pred = ins_info.get("predicted_mask_frac", 0.0)
    if not (GATE_MIN_MASK_FRAC <= pred <= GATE_MAX_MASK_FRAC):
        return None, (f"inserted object would cover {pred:.4f} of frame 1 "
                      f"(want {GATE_MIN_MASK_FRAC}-{GATE_MAX_MASK_FRAC})")

    return {"scn": scn, "env": env, "event": event, "dressing": dressing,
            "dyn": dyn, "cam": cam, "cam_info": cam_info,
            "inserter": inserter, "ins_info": ins_info, "traj_a": traj_a,
            "settled_state": settled_state, "rng": rng}, None


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=CYCLES_SAMPLES)
    ap.add_argument("--sim-only", action="store_true",
                    help="run simulation + gates, skip rendering (cheap validation)")
    ap.add_argument("--preview", action="store_true",
                    help="render only frame 1 of branch B at low samples, for fast "
                         "visual iteration on lighting and composition")
    ap.add_argument("--keep-frames", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.time()
    lib = AssetLib(ASSET_INDEX)
    sample_dir = os.path.join(args.out, f"sample_{args.seed:06d}")
    os.makedirs(sample_dir, exist_ok=True)

    built, err = build_scene(args.seed, lib)
    if built is None:
        log(f"REJECT seed={args.seed} at build: {err}")
        json.dump({"seed": args.seed, "status": "rejected", "stage": "build",
                   "reason": err}, open(os.path.join(sample_dir, "meta.json"), "w"), indent=1)
        return 2

    scn = built["scn"]
    inserter = built["inserter"]
    dyn = built["dyn"]
    scn.frame_start, scn.frame_end = 1, NFRAMES

    if args.preview:
        # frame 1 only, low samples: enough to judge lighting, framing and dressing
        set_inserter_active(scn, inserter, True)
        configure_render(scn, samples=24)
        scn.frame_set(1)
        scn.render.filepath = os.path.join(sample_dir, "preview")
        bpy.ops.render.render(write_still=True)
        json.dump({"seed": args.seed, "status": "preview",
                   "env": built["env"]["kind"], "event": built["event"],
                   "camera": built["cam_info"],
        "surfaces": built["env"].get("surfaces"), "inserter": built["ins_info"],
                   "n_dressing": len(built["dressing"]),
                   "n_interactables": len(dyn)},
                  open(os.path.join(sample_dir, "meta.json"), "w"), indent=1)
        log(f"PREVIEW seed={args.seed} env={built['env']['kind']} "
            f"dressing={len(built['dressing'])} props={len(dyn)}")
        return 0

    # branch A was already simulated during build (it is what the aim is solved against)
    traj_a = built["traj_a"]

    settled = built["settled_state"]

    # ---- branch B: with the inserted object
    set_inserter_active(scn, inserter, True)
    bake(scn, dyn, settled)
    traj_b = record(scn, dyn)
    ins_pts = record(scn, [inserter])[inserter.name]
    inframe_seq = inframe_flags(scn, built["cam"], ins_pts)
    inframe = sum(inframe_seq) / len(inframe_seq)

    # In ramp_insert the ball is deliberately rolling in video A, so the "scene is
    # settled" gate applies to everything EXCEPT the objects listed as exempt.
    exempt = set(built.get("settle_exempt") or [])
    settled_only = {k: v for k, v in traj_a.items() if k not in exempt}
    # In ramp_insert the ONLY tracked object is the deliberately-rolling ball, so this
    # dict is empty and there is nothing to hold still. Falling back to the unfiltered
    # trajectories here measured the ball's own roll and failed every sample.
    baseline_motion = traj_max_disp(settled_only) if settled_only else 0.0
    divergence, first_div = traj_diff(traj_a, traj_b)

    # diagnostics recorded whether or not the sample passes, so a sweep of rejects
    # still tells us how to retune instead of just saying "no"
    travel = 0.0
    for i in range(1, len(ins_pts)):
        travel += (Vector(ins_pts[i]) - Vector(ins_pts[i - 1])).length
    net = (Vector(ins_pts[-1]) - Vector(ins_pts[0])).length
    closest = 1e9
    for f in range(NFRAMES):
        ip = Vector(ins_pts[f])
        for n in traj_b:
            closest = min(closest, (ip - Vector(traj_b[n][f])).length)

    # the window that matters: entry, impact, and a little aftermath
    window_end = min(NFRAMES, (first_div or 1) + GATE_INFRAME_WINDOW_PAD)
    window_frac = sum(inframe_seq[:window_end]) / max(1, window_end)

    # ramp_insert only works if the ball reverses; if it crests the ramp or stops on
    # the incline there is no "rolls back" story and the sample is not what we asked for
    reversal = None
    if built.get("mode") == "ramp_insert" and built.get("roller") is not None:
        pts = traj_b.get(built["roller"].name) or []
        if len(pts) > 4:
            o = Vector(pts[0])
            d = (Vector(pts[-1]) - o)
            far = max(range(len(pts)), key=lambda i: (Vector(pts[i]) - o).length)
            reversal = (Vector(pts[far]) - Vector(pts[-1])).length
    if reversal is not None:
        gates_extra_reversal = round(reversal, 4)
    else:
        gates_extra_reversal = None

    gates = {
        "baseline_motion_m": round(baseline_motion, 5),
        "ramp_reversal_m": gates_extra_reversal,
        "divergence_m": round(divergence, 5),
        "first_divergence_frame": first_div,
        "inserter_inframe_frac": round(inframe, 4),
        "inserter_inframe_window": round(window_frac, 4),
        "inserter_inframe_window_end": window_end,
        "inserter_path_len_m": round(travel, 4),
        "inserter_net_disp_m": round(net, 4),
        "inserter_closest_approach_m": round(min(closest, 999.0), 4),
    }
    fails = []
    if (built.get("mode") == "ramp_insert" and
            (reversal is None or reversal < GATE_MIN_RAMP_REVERSAL)):
        fails.append(f"ball did not roll back off the ramp "
                     f"(reversal {reversal if reversal is None else round(reversal, 3)} m)")
    if baseline_motion > GATE_MAX_BASELINE_MOTION:
        fails.append(f"scene not settled, props drift on their own "
                     f"({baseline_motion:.4f} m)")
    if divergence < GATE_MIN_DIVERGENCE:
        fails.append(f"insertion did not change the scene ({divergence:.4f} m)")
    if first_div is None or first_div > GATE_MAX_FIRST_DIVERGENCE_FRAME:
        fails.append(f"interaction too late (frame {first_div})")
    elif first_div < GATE_MIN_FIRST_DIVERGENCE_FRAME:
        fails.append(f"interaction immediate, no shared context (frame {first_div})")
    if window_frac < GATE_MIN_INFRAME_WINDOW:
        fails.append(f"inserter leaves frame during the interaction "
                     f"(window {window_frac:.2f} over frames 1-{window_end})")
    elif inframe < GATE_MIN_INFRAME_FRAC:
        fails.append(f"inserter barely on screen overall ({inframe:.2f})")

    meta = {
        "seed": args.seed,
        "env": built["env"]["kind"],
        "event": built["event"],
        "camera": built["cam_info"],
        "surfaces": built["env"].get("surfaces"),
        "inserter": built["ins_info"],
        "n_dressing": len(built["dressing"]),
        "n_interactables": len(dyn),
        "dressing_assets": [d["rec"].get("name") for d in built["dressing"]],
        "interactable_count": len(dyn),
        "gates": gates,
        "resolution": [RES_X, RES_Y],
        "frames": NFRAMES,
        "fps": FPS,
        "cycles_samples": args.samples,
        "view_transform": VIEW_TRANSFORM,
    }

    if fails:
        meta.update({"status": "rejected", "stage": "gates", "reasons": fails})
        json.dump(meta, open(os.path.join(sample_dir, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={args.seed}: {'; '.join(fails)}")
        return 3

    log(f"PASS gates seed={args.seed} {gates}")
    if args.sim_only:
        meta["status"] = "sim_ok"
        json.dump(meta, open(os.path.join(sample_dir, "meta.json"), "w"), indent=1)
        return 0

    n_gpu = configure_render(scn, args.samples)
    meta["gpu_devices"] = n_gpu

    # ---- CHEAP GATE FIRST: the frame-1 mask is a single 8-sample render (seconds).
    # The analytic size prediction is only a rough pre-filter, so the real silhouette
    # has to be checked before we commit ~25 GPU-minutes to the two video renders.
    mask_path = os.path.join(sample_dir, "mask_first.png")
    got = render_first_frame_mask(scn, mask_path)
    if got is None:
        meta.update({"status": "rejected", "stage": "mask",
                     "reasons": ["IndexOB pass unavailable"]})
        json.dump(meta, open(os.path.join(sample_dir, "meta.json"), "w"), indent=1)
        return 4
    frac = mask_coverage(mask_path)
    meta["mask_coverage"] = round(frac, 6)
    max_mask = 0.60 if built.get("mode") == "ramp_insert" else GATE_MAX_MASK_FRAC
    meta["mask_pred_vs_actual"] = [built["ins_info"].get("predicted_mask_frac"),
                                   round(frac, 6)]
    if not (GATE_MIN_MASK_FRAC <= frac <= max_mask):
        meta.update({"status": "rejected", "stage": "mask",
                     "reasons": [f"inserter not usefully visible in frame 1 "
                                 f"(coverage {frac:.5f})"]})
        json.dump(meta, open(os.path.join(sample_dir, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={args.seed}: mask coverage {frac:.5f} (cheap reject)")
        return 5

    # ---- render B: the live scene is already in the B state and baked
    dir_b = os.path.join(sample_dir, "_frames_b")
    t_b = render_frames(scn, dir_b)
    encode(dir_b, os.path.join(sample_dir, "video_b.mp4"))
    shutil.copyfile(os.path.join(dir_b, "f0001.png"),
                    os.path.join(sample_dir, "frame_b_0001.png"))

    # ---- render A: take the inserted object out of the solver and the render
    set_inserter_active(scn, inserter, False)
    bake(scn, dyn, settled)

    # verify the branch we are about to render really is the baseline the gates passed
    check_a = record(scn, dyn)
    drift_vs_gate, _ = traj_diff(traj_a, check_a)
    meta["render_a_matches_baseline_m"] = round(drift_vs_gate, 6)
    if drift_vs_gate > 1e-3:
        meta.update({"status": "rejected", "stage": "branch_a_mismatch",
                     "reasons": [f"rendered branch A diverges from the gated baseline "
                                 f"by {drift_vs_gate:.4f} m"]})
        json.dump(meta, open(os.path.join(sample_dir, "meta.json"), "w"), indent=1)
        log(f"REJECT seed={args.seed}: branch A mismatch {drift_vs_gate:.4f} m")
        return 6

    dir_a = os.path.join(sample_dir, "_frames_a")
    t_a = render_frames(scn, dir_a)
    encode(dir_a, os.path.join(sample_dir, "video_a.mp4"))

    meta.update({
        "status": "ok",
        "caption_a": caption(built["env"], built["event"], built["dressing"],
                             built["ins_info"], built["cam_info"], False),
        "caption_b": caption(built["env"], built["event"], built["dressing"],
                             built["ins_info"], built["cam_info"], True),
        "render_seconds": {"a": round(t_a, 1), "b": round(t_b, 1)},
        "total_seconds": round(time.time() - t_start, 1),
        "files": {"video_a": "video_a.mp4", "video_b": "video_b.mp4",
                  "mask_first": "mask_first.png", "frame_b_first": "frame_b_0001.png"},
    })
    json.dump(meta, open(os.path.join(sample_dir, "meta.json"), "w"), indent=1)

    if not args.keep_frames:
        shutil.rmtree(dir_a, ignore_errors=True)
        shutil.rmtree(dir_b, ignore_errors=True)

    log(f"OK seed={args.seed} in {meta['total_seconds']}s "
        f"(render a={t_a:.0f}s b={t_b:.0f}s) mask={frac:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
