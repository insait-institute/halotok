"""Shell game: N distinct objects under N identical cups, shuffled, then revealed.

    plausible    every object comes out from under the cup it went in under
    implausible  two objects come out swapped, having exchanged cups while covered

The whole clip is identical between branches until the lift. That is the point: the cups
are opaque and mutually indistinguishable, so the only evidence for where an object
should be is the path its cup took, held across the entire shuffle. A model that cannot
track through occlusion has nothing to fall back on -- which is exactly the ability this
category is meant to isolate.

WHY THE SWAP IS INVISIBLE WHEN IT HAPPENS. The exchange is a single-frame jump performed
while both objects are fully covered, so no frame ever shows an object in transit. This
is asserted from the rendered masks, not assumed: every covered frame must contain ZERO
pixels of every object, or the seed is thrown away. Without that gate a cup riding a
little high would leak the answer at the moment of the cheat and the category would
measure edge-peeking instead of tracking.

WHY THE OBJECTS ARE DENSELY KEYFRAMED. Each object's x,y is written every frame from its
current cup's analytic position rather than parented or sparsely keyed. Sparse keys with
smooth interpolation would slide an object between slots across several frames, and a
slide can poke out from under a cup rim; parenting would have to be re-parented mid-clip,
which Blender cannot animate directly. Per-frame keys mean the object is under a cup at
every integer frame, which is where rendering happens.

Keyframed, not simulated -- as with slot, box and turntable.

    blender -b --python cups_pairgen.py -- --seed 1 --out DIR [--samples 40]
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
import pairgen as P                                     # noqa: E402

NFRAMES, FPS = P.NFRAMES, P.FPS
IMPL_MODE = os.environ.get("IMPL_MODE", "0") == "1"

N_CUPS_CHOICES = tuple(int(x) for x in
                       os.environ.get("CUPS_N", "2,3").split(","))

# ---- diagnostic variants. Off by default; each flag isolates one part of the task ----
# Cups in different colours: a model can then follow a cup by its colour instead of by
# its path through the crossings. Removes the "identical cups" tracking demand only.
DISTINCT = os.environ.get("CUPS_DISTINCT", "0") == "1"
CUP_TONES = ((0.70, 0.09, 0.08), (0.08, 0.18, 0.72), (0.10, 0.55, 0.12), (0.82, 0.66, 0.06))
CUP_TONE_NAMES = ("red", "blue", "green", "yellow")
# Flat single-tone floor and walls, no baseboard, no doorway: nothing in the background
# carries structure a model could anchor positions to.
PLAIN_BG = os.environ.get("CUPS_PLAIN_BG", "0") == "1"
# Dark tones on purpose: the room lights are scaled for textured albedos, and a flat 0.3
# grey under them renders as a white box (AgX, exposure 0). Calibrated on a probe frame.
FLAT_FLOOR = tuple(float(x) for x in
                   os.environ.get("CUPS_FLAT_FLOOR", "0.10,0.10,0.105").split(","))
FLAT_WALL = tuple(float(x) for x in
                  os.environ.get("CUPS_FLAT_WALL", "0.16,0.16,0.165").split(","))
# A short static post at one front corner of the table, with its own mask id, so pooled
# arms keep one stationary reference next to the moving cups.
LANDMARK = os.environ.get("CUPS_LANDMARK", "0") == "1"
LANDMARK_DIM = float(os.environ.get("CUPS_LANDMARK_DIM", "0.08"))
MIN_LANDMARK_PX = int(os.environ.get("CUPS_MIN_LANDMARK_PX", "150"))
# When CUPS_N_SWAPS allows zero swaps the cups sit still for this many frames in place of
# a shuffle, so the covered stretch stays as long as a 2-swap clip's.
HOLD_FRAMES = int(os.environ.get("CUPS_HOLD_FRAMES", "0"))
# "teleport": the implausible branch is a cup-motion violation (one swap becomes an instant
# jump) with NO hidden exchange -- every object stays under its own cup. Detecting it needs the
# cups' own motion, nothing about what is under them.
CUPMOTION = os.environ.get("CUPS_CUPMOTION", "")

TABLE_Z = float(os.environ.get("CUPS_TABLE_Z", "0.74"))
# the landmark sits outside the cups' reach at a front corner, which needs the extra width
TABLE_W = float(os.environ.get("CUPS_TABLE_W", "1.60" if LANDMARK else "1.30"))
TABLE_D = float(os.environ.get("CUPS_TABLE_D", "0.62"))
SLOT_DX = float(os.environ.get("CUPS_SLOT_DX", "0.32"))

CUP_R_BOT = float(os.environ.get("CUPS_R_BOT", "0.115"))
CUP_R_TOP = float(os.environ.get("CUPS_R_TOP", "0.082"))
CUP_H = float(os.environ.get("CUPS_H", "0.215"))
# The object has to fit under the rim with room to spare, or the cup clips it while
# sliding and the occlusion gate rejects the seed after a full render.
OBJ_MAX_DIM = float(os.environ.get("CUPS_OBJ_DIM", "0.105"))
MIN_OBJ_DIM = float(os.environ.get("CUPS_MIN_OBJ_DIM", "0.062"))
# Linear size factors, one per object, shuffled per scene. Squared, these become the
# reveal-area ratios the distinctness gate actually scores.
SIZE_FACTORS = tuple(float(x) for x in
                     os.environ.get("CUPS_SIZE_FACTORS", "1.0,0.78,0.61").split(","))
ARC_Y = float(os.environ.get("CUPS_ARC_Y", "0.17"))
LIFT_Z = float(os.environ.get("CUPS_LIFT_Z", "0.34"))

# Timeline. Cups come down, shuffle, sit still, then lift together.
F_COVER_A = int(os.environ.get("CUPS_F_COVER_A", "6"))
F_COVER_B = int(os.environ.get("CUPS_F_COVER_B", "16"))
F_SHUF_A = int(os.environ.get("CUPS_F_SHUF_A", "18"))
# 13-frame swaps left room for exactly TWO of them before the lift, whatever N_SWAPS
# said. Two swaps with two cups is the identity, so every plausible reveal reproduced
# the opening shot and "the reveal matches the start" predicted the label outright.
SWAP_FRAMES = int(os.environ.get("CUPS_SWAP_FRAMES", "9"))
F_LIFT_LEAD = int(os.environ.get("CUPS_F_LIFT_LEAD", "10"))
LIFT_FRAMES = int(os.environ.get("CUPS_LIFT_FRAMES", "12"))
# Parity matters as much as count. With two cups there are only two possible reveals, so
# whichever parity the shuffle has, ONE of the branches necessarily reproduces the
# opening arrangement. Mixing 1..4 swaps decorrelates that from the label instead of
# pinning it to one branch.
N_SWAPS = tuple(int(x) for x in os.environ.get("CUPS_N_SWAPS", "1,2,3,4").split(","))

MIN_REVEAL_PX = int(os.environ.get("CUPS_MIN_REVEAL_PX", "260"))
# Two objects a model cannot tell apart make a swap unobservable however cleanly it
# rendered. Distance is on mean RGB inside each reveal mask, 0..1 per channel.
MIN_APPEARANCE_DIST = float(os.environ.get("CUPS_MIN_APP_DIST", "0.12"))
MIN_AREA_RATIO = float(os.environ.get("CUPS_MIN_AREA_RATIO", "1.45"))

CUP_TONE = (0.70, 0.09, 0.08)


def log(m):
    print(f"[cups] {m}", flush=True)


def smooth(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


class Plan:
    """Analytic cup motion. One source of truth for cups, objects and the gates.

    Every position in the clip is read from here -- the cup keyframes, the per-frame
    object keyframes, and the frame windows the gates check. A second, separate notion
    of "where the cups are" is how a category ends up with metadata that agrees with
    itself and with nothing on screen.
    """

    def __init__(self, n, xs, swaps):
        self.n = n
        self.xs = xs
        self.swaps = swaps          # [(f0, f1, cup_a, cup_b, slot_a, slot_b)]
        self.teleport = -1          # index into swaps that jumps instead of sliding
        self.f_shuf_end = (swaps[-1][1] if swaps else F_SHUF_A + HOLD_FRAMES)
        self.f_lift = self.f_shuf_end + F_LIFT_LEAD
        self.f_lift_end = min(NFRAMES, self.f_lift + LIFT_FRAMES)

    def cup_xy(self, cup, f):
        """Cup centre at frame f. Walks the swaps so state is never cached twice."""
        slot = cup
        for k, (f0, f1, a, b, sa, sb) in enumerate(self.swaps):
            if cup not in (a, b):
                continue
            frm, to = (sa, sb) if cup == a else (sb, sa)
            if f <= f0:
                slot = frm
                break
            if f >= f1:
                slot = to
                continue
            if k == self.teleport:
                # instant jump at the midpoint: no arc, no in-between position
                return (self.xs[frm], 0.0) if f < (f0 + f1) / 2.0 else (self.xs[to], 0.0)
            t = smooth((f - f0) / max(1, f1 - f0))
            x = self.xs[frm] + (self.xs[to] - self.xs[frm]) * t
            y = (ARC_Y if cup == a else -ARC_Y) * math.sin(math.pi * t)
            return x, y
        return self.xs[slot], 0.0

    def cup_z(self, f):
        """Rim height above the table: down at F_COVER_B, up again from f_lift."""
        if f <= F_COVER_A:
            return LIFT_Z
        if f < F_COVER_B:
            return LIFT_Z * (1.0 - smooth((f - F_COVER_A) / (F_COVER_B - F_COVER_A)))
        if f <= self.f_lift:
            return 0.0
        if f >= self.f_lift_end:
            return LIFT_Z
        return LIFT_Z * smooth((f - self.f_lift) / max(1, self.f_lift_end - self.f_lift))

    def covered_window(self):
        """Frames in which every object must be completely hidden. Starts one frame
        AFTER the rim lands and ends one frame BEFORE it starts to rise, so a partly
        descended cup is never counted as cover."""
        return F_COVER_B + 1, self.f_lift - 1

    def final_slot_of_cup(self, cup):
        slot = cup
        for _f0, _f1, a, b, sa, sb in self.swaps:
            if cup == a:
                slot = sb
            elif cup == b:
                slot = sa
        return slot


def brighten(scn, rng):
    """Soft key light in front of and above the table, plus an ambient lift."""
    aim_z = TABLE_Z + CUP_H * 0.45
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, aim_z))
    aim = bpy.context.object
    aim.name = "CUPS_LIGHT_AIM"
    aim.hide_render = True
    bpy.ops.object.light_add(type="AREA",
                             location=(rng.uniform(-0.35, 0.35), -1.25,
                                       TABLE_Z + rng.uniform(0.95, 1.30)))
    key = bpy.context.object
    key.name = "CUPS_KEY"
    key.data.energy = float(os.environ.get("CUPS_KEY_W", "260"))
    key.data.size = float(os.environ.get("CUPS_KEY_SIZE", "1.7"))
    con = key.constraints.new("TRACK_TO")
    con.target = aim
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    # Ambient floor: without it the side of a cup facing away from the key is black,
    # and a black cup edge reads as a hole rather than as an object.
    w = scn.world
    if w is not None and w.use_nodes:
        bg = next((n for n in w.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg is not None:
            try:
                bg.inputs[1].default_value = max(
                    float(bg.inputs[1].default_value),
                    float(os.environ.get("CUPS_AMBIENT", "1.15")))
            except Exception as e:
                print(f"  WARN could not raise ambient ({e})")
    return key


def place_front_camera(scn, cam, rng):
    """In front of the table, slightly above the cups, tilted a little down.

    Deterministic rather than inherited. The room camera rides a crane orbit and could
    end up anywhere, which is how three seeds produced reveals with zero visible object
    pixels: nothing guaranteed the table was even in shot from a usable angle.
    """
    aim_z = TABLE_Z + CUP_H * 0.45
    tgt = bpy.data.objects.get("CUPS_AIM")
    if tgt is None:
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, aim_z))
        tgt = bpy.context.object
        tgt.name = "CUPS_AIM"
        tgt.hide_render = True
    for con in list(cam.constraints):
        cam.constraints.remove(con)
    cam.animation_data_clear()
    con = cam.constraints.new("TRACK_TO")
    con.target = tgt
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"
    elev = math.radians(rng.uniform(11.0, 21.0))     # slightly down onto the cups
    dist = rng.uniform(1.18, 1.55)
    cam.location = (rng.uniform(-0.10, 0.10),
                    -dist * math.cos(elev),
                    aim_z + dist * math.sin(elev))
    bpy.context.view_layer.update()
    return {"elev_deg": round(math.degrees(elev), 2), "dist": round(dist, 3)}


def frame_table(scn, cam, pts, target=0.62, lo_mm=15.0, hi_mm=85.0, dist=1.45):
    """Aim at the table and solve the FOCAL LENGTH so the points fill about `target`
    of the frame width.

    Two rewrites here. P.build_camera frames a ROOM, which left a 10 cm object at
    ~100 px; the legibility gate was right to reject that. The first fix walked the
    camera closer along its view axis, and failed differently: close in, some span
    points fall BEHIND the camera, which the loop scored as span 0, which told it to
    come closer still, until it hit its own distance floor -- "cannot frame the table
    (span 0.19)" on 2 of 5 seeds. Zooming cannot do that: focal length is monotone in
    span and never reorders the scene relative to the film plane.
    """
    from bpy_extras.object_utils import world_to_camera_view as w2c
    c = Vector((0.0, 0.0, 0.0))
    for q in pts:
        c += q
    c /= len(pts)
    tgt = bpy.data.objects.get("CUPS_AIM")
    if tgt is None:
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=c)
        tgt = bpy.context.object
        tgt.name = "CUPS_AIM"
        tgt.hide_render = True
        for con in list(cam.constraints):
            cam.constraints.remove(con)
        cam.animation_data_clear()
        con = cam.constraints.new("TRACK_TO")
        con.target = tgt
        con.track_axis = "TRACK_NEGATIVE_Z"
        con.up_axis = "UP_Y"
    tgt.location = c

    # The camera is already placed by place_front_camera; only the lens is solved here.
    def span_at(mm):
        cam.data.lens = mm
        bpy.context.view_layer.update()
        uv = [w2c(scn, cam, q) for q in pts]
        if not all(u.z > 0 for u in uv):
            return None
        # Vertical containment was never checked, so nothing stopped the table dropping
        # out of frame -- which is the likeliest cause of the zero-pixel reveals.
        if not all(-0.02 <= u.y <= 1.02 for u in uv):
            return -1.0
        return max(u.x for u in uv) - min(u.x for u in uv)

    lo, hi, best = lo_mm, hi_mm, None
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        sp = span_at(mid)
        if sp is None:
            return False, -1.0          # behind the film plane: only distance fixes that
        if sp < 0:               # in frame horizontally but spilling vertically
            hi = mid                 # shorter lens pulls it back in
            continue
        best = sp
        if abs(sp - target) < 0.02:
            return True, sp
        if sp < target:
            lo = mid                    # longer lens -> larger span
        else:
            hi = mid
    return (best is not None and 0.35 <= best <= 0.92), (best if best else -1.0)


def build_table(rng):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, TABLE_Z - 0.03))
    top = bpy.context.object
    top.name = "TABLE"
    top.scale = (TABLE_W, TABLE_D, 0.06)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    tone = rng.choice([(0.30, 0.20, 0.13), (0.42, 0.31, 0.20), (0.24, 0.24, 0.26)])
    P.assign(top, P.simple_material("TableMat", tone, roughness=0.55))
    for sx in (-1, 1):
        for sy in (-1, 1):
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=16, radius=0.028, depth=TABLE_Z - 0.06,
                location=(sx * (TABLE_W * 0.42), sy * (TABLE_D * 0.36),
                          (TABLE_Z - 0.06) * 0.5))
            leg = bpy.context.object
            leg.name = f"TABLE_LEG_{sx}_{sy}"
            P.assign(leg, P.simple_material("TableMat2", tone, roughness=0.6))
    return top


def build_cup(i):
    bpy.ops.mesh.primitive_cone_add(
        vertices=44, radius1=CUP_R_BOT, radius2=CUP_R_TOP, depth=CUP_H,
        location=(0.0, 0.0, TABLE_Z + CUP_H * 0.5))
    cup = bpy.context.object
    cup.name = f"CUP_{i}"
    # Identical material on every cup: a cup that could be told apart from its
    # neighbours would let a model follow the cup instead of tracking the shuffle.
    # CUPS_DISTINCT=1 does exactly that on purpose, as a diagnostic.
    if DISTINCT:
        tone = CUP_TONES[i % len(CUP_TONES)]
        P.assign(cup, P.simple_material(f"CupMat_{i}", tone, roughness=0.42))
    else:
        P.assign(cup, P.simple_material("CupMat", CUP_TONE, roughness=0.42))
    return cup


def flatten_room():
    """CUPS_PLAIN_BG: flat single-tone floor and walls; baseboards and the doorway go.
    The table, cups and objects are then the only structured things in the frame."""
    for ob in list(bpy.data.objects):
        if ob.name.startswith(("Base", "Doorway")):
            bpy.data.objects.remove(ob, do_unlink=True)
    for ob in bpy.data.objects:
        if ob.name == "Floor":
            P.assign(ob, P.simple_material("FlatFloor", FLAT_FLOOR, roughness=0.7))
        elif ob.name.startswith("Wall"):
            P.assign(ob, P.simple_material("FlatWall", FLAT_WALL, roughness=0.8))


def build_landmark(rng, xs):
    """CUPS_LANDMARK: a short green post at a front corner of the table, beyond the
    outermost slot plus a cup radius plus the swap arc, so no cup ever reaches it. The
    side is random so its position says nothing about the answer."""
    side = rng.choice((-1, 1))
    x = side * (abs(xs[0]) + CUP_R_BOT + ARC_Y + 0.12)
    y = -0.20
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=24, radius=LANDMARK_DIM * 0.42, depth=LANDMARK_DIM,
        location=(x, y, TABLE_Z + LANDMARK_DIM * 0.5))
    lm = bpy.context.object
    lm.name = "LANDMARK"
    P.assign(lm, P.simple_material("LandmarkMat", (0.10, 0.62, 0.14), roughness=0.5))
    return lm, {"x": round(x, 3), "y": y, "side": side, "dim": LANDMARK_DIM}


def build(seed, impl):
    import random
    rng = random.Random(seed * 7919 + 13)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.frame_start, scn.frame_end = 1, NFRAMES
    scn.render.fps = FPS

    lib = P.AssetLib(P.ASSET_INDEX)
    env = P.build_indoor(rng, lib)
    if PLAIN_BG:
        flatten_room()
    cam, cam_info = P.build_camera(rng, scn, env)
    build_table(rng)
    brighten(scn, rng)
    cam_place = place_front_camera(scn, cam, rng)

    n = rng.choice(N_CUPS_CHOICES)
    # A lone cup (CUPS_N=1) still needs somewhere to slide to: two slots, one cup.
    n_slots = max(n, 2)
    xs = [(i - (n_slots - 1) * 0.5) * SLOT_DX for i in range(n_slots)]
    landmark, lm_info = (build_landmark(rng, xs) if LANDMARK else (None, None))

    pool = []
    for cls in ("interactable", "dressing"):
        pool += lib.by_cls.get(cls, [])
    if len(pool) < n:
        return None, f"asset pool holds only {len(pool)}"
    # One distinct target size per object, order shuffled so size does not correlate
    # with slot position (which would make the reveal readable without tracking).
    factors = list(SIZE_FACTORS[:n]) if len(SIZE_FACTORS) >= n else \
        [1.0 - 0.22 * i for i in range(n)]
    rng.shuffle(factors)
    objs, used, sizes = [], [], []
    for rec in rng.sample(pool, min(len(pool), n * 8)):
        want = OBJ_MAX_DIM * factors[len(objs)]
        ob = P.instance_asset(rec, want, f"cups_obj_{len(objs)}")
        if ob is None:
            continue
        d = [float(v) for v in ob.dimensions]
        # must clear the rim on all sides and under the ceiling of the cup, and be big
        # enough to read at the reveal: seed 1207 framed fine and still gave object 0
        # only 112 px, because the asset itself was tiny.
        if max(d) < MIN_OBJ_DIM:
            bpy.data.objects.remove(ob, do_unlink=True)
            continue
        if max(d[0], d[1]) > CUP_R_TOP * 1.55 or d[2] > CUP_H * 0.80:
            bpy.data.objects.remove(ob, do_unlink=True)
            continue
        ob.location = (xs[len(objs)], 0.0, TABLE_Z + d[2] * 0.5)
        objs.append(ob)
        sizes.append(round(want, 4))
        used.append(os.path.basename(rec["path"]))
        if len(objs) == n:
            break
    if len(objs) < n:
        return None, f"only {len(objs)}/{n} assets fit under a cup"

    cups = [build_cup(i) for i in range(n)]
    # Frame on the widest thing the clip ever shows: the outer slots plus a cup's height,
    # so nothing leaves frame while the cups arc past each other.
    span_pts = []
    for sx in (xs[0] - CUP_R_BOT - ARC_Y, xs[-1] + CUP_R_BOT + ARC_Y):
        for sz in (TABLE_Z, TABLE_Z + CUP_H + LIFT_Z):
            span_pts.append(Vector((sx, 0.0, sz)))
    # Try progressively closer stand-off points. A wide 3-cup table at a steep camera
    # elevation can still need a longer lens than the range admits at 1.45 m; stepping in
    # buys it back. Reject only when every stand-off fails.
    okf, spanf = frame_table(scn, cam, span_pts)
    if not okf:
        return None, (f"cannot frame the table from the front view "
                      f"(best span {spanf:.2f}, {cam_place})")

    # Shuffle: a sequence of pairwise slot exchanges.
    slot_of = list(range(n))                      # slot_of[cup] -> slot
    swaps, f = [], F_SHUF_A
    n_want = rng.choice(N_SWAPS)
    for _ in range(n_want):
        if f + SWAP_FRAMES + F_LIFT_LEAD + LIFT_FRAMES + 2 > NFRAMES:
            break
        if n == 1:
            # the one cup slides to the empty slot; cup -1 is nobody, so Plan.cup_xy
            # only ever resolves the real cup's side of the "swap"
            swaps.append((f, f + SWAP_FRAMES, 0, -1, slot_of[0], 1 - slot_of[0]))
            slot_of[0] = 1 - slot_of[0]
        else:
            a, b = rng.sample(range(n), 2)
            swaps.append((f, f + SWAP_FRAMES, a, b, slot_of[a], slot_of[b]))
            slot_of[a], slot_of[b] = slot_of[b], slot_of[a]
        f += SWAP_FRAMES + 1
    if n_want and not swaps:
        return None, "no room in the timeline for even one swap"
    plan = Plan(n, xs, swaps)
    # One cup cannot exchange with anything: its implausible branch is the object
    # vanishing while covered, i.e. the permanence half of the task with no tracking.
    vanish = impl and n == 1
    teleport = impl and CUPMOTION == "teleport"
    if teleport:
        if not swaps:
            return None, "teleport variant needs at least one swap"
        plan.teleport = rng.randrange(len(swaps))

    # Who is under which cup, per frame. Plausible: never changes. Implausible: two
    # objects trade cups once, on a frame chosen strictly inside the covered window.
    c0, c1 = plan.covered_window()
    obj_cup = list(range(n))
    cheat_f, cheat_pair = -1, None
    if impl and not teleport:
        # after the last swap finishes, so the exchange cannot coincide with cup motion
        lo = max(c0 + 1, plan.f_shuf_end + 1)
        hi = c1 - 1
        if lo >= hi:
            return None, f"covered window {c0}..{c1} too short to hide an exchange"
        cheat_f = rng.randint(lo, hi)
        cheat_pair = (0,) if vanish else tuple(sorted(rng.sample(range(n), 2)))

    for i, cup in enumerate(cups):
        for fr in range(1, NFRAMES + 1):
            x, y = plan.cup_xy(i, fr)
            cup.location = (x, y, TABLE_Z + CUP_H * 0.5 + plan.cup_z(fr))
            cup.keyframe_insert("location", frame=fr)

    for oi, ob in enumerate(objs):
        h = float(ob.dimensions[2])
        for fr in range(1, NFRAMES + 1):
            cup_i = obj_cup[oi]
            if impl and not vanish and not teleport and fr >= cheat_f and oi in cheat_pair:
                other = cheat_pair[1] if oi == cheat_pair[0] else cheat_pair[0]
                cup_i = obj_cup[other]
            x, y = plan.cup_xy(cup_i, fr)
            if vanish and fr >= cheat_f:
                # below the (opaque) floor plane: gone from every pass, not merely hidden
                ob.location = (x, y, -3.0)
            else:
                ob.location = (x, y, TABLE_Z + h * 0.5)
            ob.keyframe_insert("location", frame=fr)
    for thing in cups + objs:
        if thing.animation_data and thing.animation_data.action:
            for fc in thing.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    expect = {}          # slot at reveal -> object index
    for oi in range(n):
        if vanish:
            break        # nothing comes out from under the cup
        src = oi
        if impl and not teleport and oi in cheat_pair:
            src = cheat_pair[1] if oi == cheat_pair[0] else cheat_pair[0]
        expect[plan.final_slot_of_cup(obj_cup[src])] = oi

    net = [plan.final_slot_of_cup(c) for c in range(n)]
    start_slot = {oi: oi for oi in range(n)}
    reveal_slot = {oi: sl for sl, oi in expect.items()}
    info = {"scenario": "cups_shuffle", "seed": seed, "impl": impl,
            "frame_span": round(spanf, 3),
            "camera_placement": cam_place,
            "n_cups": n, "n_swaps": len(swaps),
            "net_cup_permutation": net,
            # Audit handle for the shortcut above: if this correlates with `impl` across
            # a pool, the category is leaking and the swap counts need rebalancing.
            "reveal_matches_start": reveal_slot == start_slot,
            "slot_x": [round(v, 4) for v in xs],
            "swaps": [{"f0": s[0], "f1": s[1], "cups": [s[2], s[3]],
                       "slots": [s[4], s[5]]} for s in swaps],
            "covered_window": [c0, c1],
            "lift_frame": plan.f_lift, "lift_end": plan.f_lift_end,
            "cheat_frame": cheat_f, "cheat_pair": list(cheat_pair) if cheat_pair else None,
            "expected_slot_to_object": {str(k): v for k, v in expect.items()},
            "variant": {"distinct": DISTINCT, "plain_bg": PLAIN_BG,
                        "landmark": LANDMARK, "hold_frames": HOLD_FRAMES,
                        "n_slots": n_slots, "vanish": vanish,
                        "teleport_swap": plan.teleport},
            "landmark": lm_info,
            "assets": used, "object_target_sizes": sizes,
            "size_factors": [round(f, 3) for f in factors[:len(objs)]],
            "camera": cam_info}
    return {"scn": scn, "cam": cam, "cups": cups, "objs": objs, "plan": plan,
            "expect": expect, "info": info, "rng": rng, "landmark": landmark,
            "vanish": vanish, "teleport": teleport}, None


def assign_ids(cups, objs, landmark=None):
    """One id per cup, one per object. The cups are labelled too -- the mask says where
    everything is, never which object is in the wrong place. A landmark, if any, comes
    last so the cup/object numbering is unchanged."""
    for ob in bpy.data.objects:
        ob.pass_index = 0
    ids, k = {}, 1
    for i, c in enumerate(cups):
        c.pass_index = k
        ids[str(k)] = {"obj_name": c.name, "role": f"cup_{i}"}
        k += 1
    for i, o in enumerate(objs):
        o.pass_index = k
        ids[str(k)] = {"obj_name": o.name, "role": f"object_{i}"}
        k += 1
    if landmark is not None:
        landmark.pass_index = k
        ids[str(k)] = {"obj_name": landmark.name, "role": "landmark"}
        k += 1
    return ids, len(cups)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--sim-only", action="store_true")
    a = ap.parse_args(argv)

    sd = os.path.join(a.out, f"cups_{a.seed:05d}")
    os.makedirs(sd, exist_ok=True)
    built, err = build(a.seed, IMPL_MODE)
    if built is None:
        log(f"BUILD FAIL seed={a.seed}: {err}")
        return 2
    scn, cups, objs = built["scn"], built["cups"], built["objs"]
    plan, expect = built["plan"], built["expect"]
    meta = dict(built["info"])
    meta.update({"frames": NFRAMES, "fps": FPS,
                 "video_resolution": [P.RES_X, P.RES_Y]})
    if a.sim_only:
        json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
        log(f"SIM seed={a.seed} n={meta['n_cups']} swaps={meta['n_swaps']} "
            f"cheat={meta['cheat_frame']} pair={meta['cheat_pair']}")
        return 0

    import numpy as np
    meta["gpu_devices"] = P.configure_render(scn, a.samples)
    ids, n_cups = assign_ids(cups, objs, built.get("landmark"))
    meta["mask_ids"] = ids
    vanish = built.get("vanish", False)
    idx_dir = os.path.join(sd, "_idx")
    node = None
    try:
        import turntable_pairgen as T
        node = T.setup_index_output(scn, idx_dir)
    except Exception as e:
        log(f"BUILD FAIL seed={a.seed}: index output unavailable ({e})")
        return 2
    frames_dir = os.path.join(sd, "_frames")
    P.render_frames(scn, frames_dir)
    P.encode(frames_dir, os.path.join(sd, "video.mp4"))
    seg_info = T.collect_index_masks(idx_dir, os.path.join(sd, "segmentation.npz"))
    if seg_info is None:
        log(f"BUILD FAIL seed={a.seed}: no index frames written")
        return 2
    if node is not None:
        node.mute = True
    seg = np.load(os.path.join(sd, "segmentation.npz"))["seg"]
    meta["segmentation"] = seg_info

    n = meta["n_cups"]
    obj_ids = [n_cups + 1 + i for i in range(n)]

    # ---- gate 1: nothing peeks out while covered --------------------------------
    c0, c1 = plan.covered_window()
    leaks = []
    for t in range(max(0, c0 - 1), min(seg.shape[0], c1)):
        for i, oid in enumerate(obj_ids):
            px = int((seg[t] == oid).sum())
            if px:
                leaks.append((t + 1, i, px))
    meta["cover_leak_frames"] = len(leaks)
    if leaks:
        log(f"REJECT seed={a.seed} object visible while covered on {len(leaks)} "
            f"frame/object pairs, first {leaks[:4]} -- a cup rides high enough to leak "
            f"the answer, so this would test edge-peeking rather than tracking")
        return 0

    # ---- gate 2: everything is legible at the reveal ----------------------------
    last = seg.shape[0] - 1
    px = {i: int((seg[last] == oid).sum()) for i, oid in enumerate(obj_ids)}
    meta["reveal_px"] = px
    if vanish and px[0] > 0:
        log(f"REJECT seed={a.seed} the vanished object still shows {px[0]} px at the "
            f"reveal -- it did not actually leave")
        return 0
    if LANDMARK:
        lm_id = n_cups + n + 1
        lm_px = int((seg[0] == lm_id).sum())
        meta["landmark_px"] = lm_px
        if lm_px < MIN_LANDMARK_PX:
            log(f"REJECT seed={a.seed} landmark shows only {lm_px} px on frame 1 -- "
                f"out of frame or too small to own a token cell")
            return 0
    thin = [] if vanish else [i for i, v in px.items() if v < MIN_REVEAL_PX]
    if thin:
        log(f"REJECT seed={a.seed} objects {thin} barely visible at the reveal "
            f"({px}) -- the outcome cannot be read off the last frame")
        return 0

    # ---- gate 3: the reveal really shows the permutation the meta claims --------
    # Nearest-slot per object independently lets two objects claim the SAME slot and
    # the later one silently overwrites the earlier -- 3 objects then report 2 entries
    # and the comparison against the plan is meaningless. Solve it as an assignment:
    # every object gets a distinct slot, chosen to minimise total image-x distance.
    import itertools
    from bpy_extras.object_utils import world_to_camera_view as w2c
    slot_px = []
    for slot in range(len(plan.xs)):      # a lone cup has 2 slots for 1 object
        u = w2c(scn, built["cam"], Vector((plan.xs[slot], 0.0, TABLE_Z + 0.05)))
        slot_px.append(u.x * P.RES_X)
    obj_px = []
    for oid in obj_ids:
        _ys, _xs = np.nonzero(seg[last] == oid)
        obj_px.append(float(_xs.mean()) if len(_xs) else float("nan"))
    best_perm, best_cost = (), 0.0
    if not vanish:
        best_perm, best_cost = None, 1e18
        for perm in itertools.permutations(range(len(plan.xs)), n):
            cost = sum(abs(obj_px[i] - slot_px[perm[i]]) for i in range(n))
            if cost < best_cost:
                best_perm, best_cost = perm, cost
    got = {best_perm[i]: i for i in range(len(best_perm))}
    meta["reveal_assign_cost_px"] = round(best_cost, 1)
    meta["observed_slot_to_object"] = {str(k): v for k, v in got.items()}
    if got != expect:
        log(f"REJECT seed={a.seed} reveal shows {got} but the plan says {expect} -- "
            f"the geometry and the metadata disagree, so one of them is wrong")
        return 0

    # ---- gate 4: the objects are actually tellable apart ------------------------
    from liquid_pairgen import _load_gray  # noqa: F401  (kept for parity with others)
    import numpy as _np
    # Frame 1, NOT the reveal. At the reveal the objects sit at different slots in the
    # two branches, so pixel counts and therefore the score differ: seed 1103 was
    # rejected on its plausible branch (0.691) and accepted on its implausible one
    # (5.015), leaving a half pair. Frame 1 is identical across branches, so this
    # decision is branch-invariant and a pair is accepted or rejected as a unit.
    rev = os.path.join(frames_dir, "f0001.png")
    img = bpy.data.images.load(rev)
    w, h = img.size
    buf = _np.empty(w * h * 4, dtype=_np.float32)
    img.pixels.foreach_get(buf)
    rgb = _np.flipud(buf.reshape(h, w, 4)[:, :, :3])
    bpy.data.images.remove(img)
    means = {}
    for i, oid in enumerate(obj_ids):
        m = seg[0] == oid
        if m.shape != rgb.shape[:2]:
            m = None
        means[i] = (rgb[m].mean(0) if m is not None and m.any() else _np.zeros(3))
    worst, pairs = 1e18, []
    for i in range(n):
        for j in range(i + 1, n):
            dc = float(_np.abs(means[i] - means[j]).mean())
            # area ratio >= 1 either way; two objects of visibly different size are
            # tellable apart even in the same colour
            ai = max(int((seg[0] == obj_ids[i]).sum()), 1)
            aj = max(int((seg[0] == obj_ids[j]).sum()), 1)
            ar = max(ai, aj) / min(ai, aj)
            score = max(dc / MIN_APPEARANCE_DIST, (ar - 1.0) / (MIN_AREA_RATIO - 1.0))
            pairs.append({"i": i, "j": j, "rgb_dist": round(dc, 4),
                          "area_ratio": round(ar, 3), "score": round(score, 3)})
            worst = min(worst, score)
    meta["appearance_pairs"] = pairs
    meta["min_appearance_dist"] = round(worst, 4)
    if worst < 1.0:
        log(f"REJECT seed={a.seed} two objects are not tellable apart at the reveal "
            f"(worst pair scores {worst:.3f} < 1.0 on colour OR size; {pairs}) -- "
            f"a swap between them would be unobservable")
        return 0

    if IMPL_MODE and built.get("teleport"):
        k = plan.teleport; f0, f1, ca, cb, sa, sb = plan.swaps[k]
        meta["violation"] = "cups_teleport"
        meta["violation_params"] = {"n_cups": n, "n_swaps": meta["n_swaps"], "teleport_swap": k,
                                    "jump_frame": int((f0 + f1) // 2), "cups": [ca, cb]}
        meta["violation_description"] = (
            f"{n} different objects are placed on a table and covered with {n} identical red "
            f"cups, which are then shuffled around each other before all of them are lifted. "
            f"Every object comes out from under its own cup, as it should. What is wrong is "
            f"the cups' own motion: in one of the exchanges (around frame {(f0 + f1) // 2}), "
            f"cups {ca} and {cb} do not slide across the table -- they vanish from their "
            f"positions and instantly reappear at each other's positions, a jump with no "
            f"movement in between. All the other exchanges are smooth slides.")
    elif IMPL_MODE and vanish:
        meta["violation"] = "cups_vanished"
        meta["violation_params"] = {"n_cups": 1, "n_swaps": meta["n_swaps"],
                                    "cheat_frame": meta["cheat_frame"],
                                    "vanished_object": 0}
        meta["violation_description"] = (
            f"A single object is placed on a table and covered with a cup, which then "
            f"slides across the table before it is lifted. The object should still be "
            f"under the cup wherever the cup ends up. Instead the cup comes up empty: "
            f"the object vanished at some point while it was hidden. Nothing is ever "
            f"seen leaving the cup.")
    elif IMPL_MODE:
        pair = meta["cheat_pair"]
        meta["violation"] = "cups_swapped"
        meta["violation_params"] = {"n_cups": n, "n_swaps": meta["n_swaps"],
                                    "cheat_frame": meta["cheat_frame"],
                                    "swapped_objects": pair}
        if DISTINCT:
            cups_txt = (f"{n} cups of different colours ("
                        + ", ".join(CUP_TONE_NAMES[i % len(CUP_TONE_NAMES)]
                                    for i in range(n)) + ")")
            which = (f"the {CUP_TONE_NAMES[pair[0]]} and {CUP_TONE_NAMES[pair[1]]} "
                     f"cups (cups {pair[0]} and {pair[1]})")
        else:
            cups_txt = f"{n} identical red cups"
            which = f"cups {pair[0]} and {pair[1]}"
        shuffle_txt = ("which sit still for a while" if meta["n_swaps"] == 0
                       else "which are then shuffled around each other")
        meta["violation_description"] = (
            f"{n} different objects are placed on a table and covered with "
            f"{cups_txt}, {shuffle_txt} before all "
            f"of them are lifted. Following the cups, each object should reappear at the "
            f"place its own cup ended up. Two of them do not: the objects that started "
            f"under {which} come out from under each other's cups, "
            f"having exchanged places at some point while they were hidden. Nothing "
            f"visible moves between them -- the cups never touch and no object is ever "
            f"seen out from under a cup.")

    shutil.rmtree(idx_dir, ignore_errors=True)
    shutil.rmtree(frames_dir, ignore_errors=True)
    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"), indent=1)
    log(f"OK seed={a.seed} impl={IMPL_MODE} cups={n} swaps={meta['n_swaps']} "
        f"cheat_f={meta['cheat_frame']} pair={meta['cheat_pair']} "
        f"reveal_px={px} app_dist={meta['min_appearance_dist']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[sys.argv.index("--") + 1:]
                  if "--" in sys.argv else sys.argv[1:]))
