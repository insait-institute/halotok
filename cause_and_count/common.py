"""Shared constants and the ONE definition of every predicate used by generation, QA and
validation for dataset_tasks2.

Every question, every metadata field and every validation gate that asks "did X move",
"is X in the bowl", "is X visible" calls a function in this file. Nothing else in the
package re-implements these tests. Two tools with different definitions of the same word
is the most common bug this project has had; this file exists to prevent it.

Pure python + numpy, importable both from Blender's python and from the qwenvl env.
"""
import math

import numpy as np

# ---- clip format (matches dataset_v3 apparatus clips) ---------------------------------
RES_X, RES_Y = 832, 480
NFRAMES = 81
FPS = 16
CELL_PX = 32                     # one merged Qwen token cell
FRAME_INDEX_BASE = 0             # every "frame" in metadata indexes the video/mask arrays
# Frames the eval/training processor keeps from an 81-frame clip (round(linspace)).
MODEL_NFRAMES = 60


def model_frame_indices(n=NFRAMES, k=MODEL_NFRAMES):
    return [int(round(x)) for x in np.linspace(0, n - 1, k)]


def frame_time(f):
    """Seconds at video frame f (0-based). Frame f shows the simulation state at f/FPS."""
    return round(f / FPS, 4)


# ---- appearance --------------------------------------------------------------------------
# Chromatic, human-nameable, chosen so every pair is clearly distinct by name. No
# white/grey/black: those collide with the neutral table and floor.
# Target ON-SCREEN colours (sRGB 0-255), clearly nameable; the renderer converts them to
# linear and the lighting is set so a lit face shows roughly this colour. The first palette
# was written as linear values under strong light and rendered washed out: brown came out
# tan (224,165,109) and was called "orange", orange came out near-yellow, pink near-white.
PALETTE_SRGB = {
    "red":    (200, 30, 30),
    "orange": (240, 120, 20),
    "yellow": (235, 205, 30),
    "green":  (40, 150, 50),
    "cyan":   (20, 180, 200),
    "blue":   (30, 70, 200),
    "purple": (120, 45, 170),
    "pink":   (240, 120, 180),
    "brown":  (110, 65, 30),
}


def srgb_to_linear(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


PALETTE = {k: tuple(srgb_to_linear(x) for x in v) for k, v in PALETTE_SRGB.items()}
COLOURS = list(PALETTE)
# Nameable neighbours: the "similar distractor" setting draws from these.
NEAR_COLOURS = {
    "red": ["orange", "pink", "brown"], "orange": ["red", "yellow", "brown"],
    "yellow": ["orange"], "green": ["cyan"], "cyan": ["green", "blue"],
    "blue": ["cyan", "purple"], "purple": ["blue", "pink"], "pink": ["red", "purple"],
    "brown": ["red", "orange"],
}
SHAPES = ["cube", "sphere", "cylinder"]
SHAPE_NOUN = {"cube": "cube", "sphere": "ball", "cylinder": "cylinder"}
SIZE_WORDS = ("small", "large")
LARGE_FACTOR = 1.6               # a "large" object is this much bigger than a "small" one

TABLE_TONE = (0.16, 0.165, 0.17)  # mid grey (linear), never a palette colour
FLOOR_TONE = (0.06, 0.055, 0.05)


def describe(obj, objects):
    """Shortest unique referring expression for obj among objects.

    colour+shape when that is unique in the scene, else size+colour+shape. Generation
    guarantees (size, colour, shape) is unique for every object, so this never fails;
    if it would, raise instead of returning an ambiguous name.
    """
    noun = SHAPE_NOUN[obj["shape"]]
    same = [o for o in objects if o["colour"] == obj["colour"] and o["shape"] == obj["shape"]]
    if len(same) == 1:
        return f"the {obj['colour']} {noun}"
    same_sz = [o for o in same if o["size_word"] == obj["size_word"]]
    if len(same_sz) != 1:
        raise ValueError(f"no unique name for {obj['name']}: {len(same_sz)} identical objects")
    return f"the {obj['size_word']} {obj['colour']} {noun}"


# ---- motion -----------------------------------------------------------------------------
# moved / still / ambiguous. Three-valued on purpose: an object nudged 4 mm is neither, and
# no question may be asked about it (fail closed rather than pick a side).
MOVED_MIN_M = 0.02               # absolute floor
MOVED_MIN_FRAC = 0.30            # ... and at least this fraction of the object's size
STILL_MAX_M = 0.004
SPEED_EPS = 0.05                 # m/s; motion onset for the cause graph


def motion_state(pos, size, f0=0, f1=None):
    """'moved' | 'still' | 'ambiguous' for a [F,3] position track over frames [f0, f1].

    Displacement is the max distance from the position at f0, so an object that moves and
    comes back still counts as moved.
    """
    p = np.asarray(pos)[f0:(None if f1 is None else f1 + 1)]
    d = float(np.linalg.norm(p - p[0], axis=1).max()) if len(p) else 0.0
    if d >= max(MOVED_MIN_M, MOVED_MIN_FRAC * size):
        return "moved"
    if d <= STILL_MAX_M:
        return "still"
    return "ambiguous"


# ---- containers -------------------------------------------------------------------------
def in_container(p, c):
    """Is world point p (object centre) inside container c's interior volume?

    c is a container record (count.containers_at() builds them for a given frame):
      box-like  {"kind": "bin"|"source_box", "center", "quat", "inner": [lx, ly],
                 "floor_local_z", "rim_local_z"}   (center = inner floor centre)
      round     {"kind": "bowl", "center", "inner_r", "floor_z", "rim_z"}
    Box kinds are tested in the container's own frame, which may be rotated (the source
    box tips). The z range runs from the floor to the rim plus a margin, so an object
    resting on the floor counts.
    """
    p = np.asarray(p, float)
    if c["kind"] in ("bowl", "bucket"):
        dx, dy = p[0] - c["center"][0], p[1] - c["center"][1]
        return (math.hypot(dx, dy) <= c["inner_r"]) and (c["floor_z"] - 0.005 <= p[2] <= c["rim_z"] + 0.01)
    # box-like, possibly rotated: transform into the container frame
    R = quat_to_mat(c["quat"])
    q = R.T @ (p - np.asarray(c["center"], float))
    hx, hy = c["inner"][0] / 2, c["inner"][1] / 2
    return (abs(q[0]) <= hx) and (abs(q[1]) <= hy) and (c["floor_local_z"] - 0.005 <= q[2] <= c["rim_local_z"] + 0.01)


def where(p, containers, table_z=0.0, radius=0.0):
    """Single label for a point: a container name, 'table' (resting on the table top),
    'floor' (fell off) or 'air' (anywhere else, e.g. falling).

    The first container that contains p wins; containers never overlap by construction.
    """
    for c in containers:
        if in_container(p, c):
            return c["name"]
    if p[2] < table_z - 0.05:
        return "floor"
    if p[2] <= table_z + max(radius, 0.004) * 1.6:
        return "table"
    return "air"


def quat_to_mat(q):
    """pybullet order (x, y, z, w) -> 3x3."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


# ---- visibility (measured on rendered masks) -------------------------------------------
MIN_VISIBLE_PX = 6               # an object "is visible" in a frame with >= this many px


def visible(seg_frame, mask_id):
    return int((seg_frame == mask_id).sum()) >= MIN_VISIBLE_PX


def visible_frames(seg, mask_id):
    """[F] bool: visible() on every frame."""
    return (seg == mask_id).reshape(seg.shape[0], -1).sum(1) >= MIN_VISIBLE_PX


# ---- contact (measured on rendered masks) ----------------------------------------------
TOUCH_PX_ABS = 3.0
TOUCH_PX_FRAC = 0.25             # of the smaller object's pixel diameter


def mask_gap_px(seg_frame, a, b):
    """Smallest pixel distance between the masks of ids a and b on one frame, or None if
    either mask is empty (cannot measure -> caller must fail closed)."""
    ya, xa = np.nonzero(seg_frame == a)
    yb, xb = np.nonzero(seg_frame == b)
    if len(ya) == 0 or len(yb) == 0:
        return None
    # the masks of touching objects share a boundary; distance between nearest pixels
    pa = np.stack([ya, xa], 1).astype(np.float32)
    pb = np.stack([yb, xb], 1).astype(np.float32)
    if len(pa) > 3000:
        pa = pa[np.linspace(0, len(pa) - 1, 3000).astype(int)]
    if len(pb) > 3000:
        pb = pb[np.linspace(0, len(pb) - 1, 3000).astype(int)]
    d = np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1)).min()
    return float(max(0.0, d - 1.0))       # adjacent pixels are distance 1 apart = touching


def touch_tolerance_px(diam_a_px, diam_b_px):
    return TOUCH_PX_ABS + TOUCH_PX_FRAC * min(diam_a_px, diam_b_px)


def equiv_diam_px(area_px):
    return 2.0 * math.sqrt(max(area_px, 0) / math.pi)


# ---- mask ids ----------------------------------------------------------------------------
def assign_mask_ids(names, rng):
    """Random permutation of 1..N over object names. Never spawn order, causal order or
    count order: the ids must not leak which object matters."""
    if len(names) > 255:
        raise ValueError("uint8 masks hold at most 255 objects")
    perm = rng.permutation(len(names)) + 1
    return {n: int(i) for n, i in zip(names, perm)}
