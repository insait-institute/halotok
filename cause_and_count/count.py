"""Family B: counting small balls as they drop, one at a time, into buckets.

A shelf above the table holds the balls single-file in 1-4 narrow lanes. A paddle pushes
every lane slowly toward the open front edge, so balls tip off one by one and fall into
the bucket(s) below. Lanes sit at different positions: some over a bucket's opening, some
near or past its rim, so some balls land outside. Every ball is visible while it falls;
once it lands it may be hidden inside a bucket. Counts come only from the simulator's
positions, through common.where().

Variants: "bucket" (one bucket) and "two_buckets" (left and right).
"""
import math

import numpy as np

import common as C
import physics as PH

LEVELS = {
    1: dict(diam=(0.026, 0.032), n=(3, 8), lanes=(1, 2), drop=(0.12, 0.16), wall=(0.035, 0.045),
            colours="distinct", push_s=(2.6, 3.2)),
    2: dict(diam=(0.017, 0.021), n=(6, 14), lanes=(2, 2), drop=(0.15, 0.22), wall=(0.045, 0.06),
            colours="distinct", push_s=(2.6, 3.2)),
    3: dict(diam=(0.012, 0.014), n=(10, 24), lanes=(2, 3), drop=(0.20, 0.28), wall=(0.06, 0.08),
            colours="near", push_s=(2.8, 3.4)),
    4: dict(diam=(0.008, 0.010), n=(20, 40), lanes=(3, 4), drop=(0.24, 0.32), wall=(0.07, 0.09),
            colours="near", push_s=(3.0, 3.5)),
}
# COUNT_DESIGN=v2 (opt-in; v1 reproduces the rendered sets): lower bucket walls at levels
# 3-4 and a higher camera, so objects are seen landing INSIDE the bucket. In v1 the tall walls
# plus a low camera hid ~40% of level 3-4 landings (user: "they do not really fall inside
# the bucket visibly").
import os as _os
DESIGN = _os.environ.get("COUNT_DESIGN", "v1")
WALL_V2 = {1: (0.035, 0.045), 2: (0.04, 0.05), 3: (0.04, 0.05), 4: (0.045, 0.055)}
TABLE = (0.56, 0.42)
RIM_H = 0.025
WALL_T = 0.010                      # thick enough that fast small balls cannot tunnel through
BALL_DENSITY = 1200.0
BUCKET_TONE = (0.62, 0.60, 0.55)
SHELF_TONE = (0.50, 0.56, 0.66)
PADDLE_TONE = (0.35, 0.38, 0.45)
PUSH_START_S = (0.3, 0.5)
SETTLE_AFTER_POUR_S = 0.8          # "after the pour" = last ball off the shelf + this long
SPACING = 1.04                      # ball pitch in a lane, in diameters


def _zq(a):
    return [0.0, 0.0, math.sin(a / 2), math.cos(a / 2)]


# hidden-source family: how many shape types are mixed per scene, per level
SHAPE_MIX = {1: (1, 1), 2: (1, 2), 3: (2, 3), 4: (2, 3)}
# hidden family: a tall open gap between the box and the buckets so each fall is tracked over
# several frames (the user rejected 10-20 cm gaps: "too close"); objects a little larger at
# levels 3-4 to stay ~9-10 px in the taller frame
HIDDEN_DIAM = {1: (0.026, 0.032), 2: (0.018, 0.022), 3: (0.014, 0.016), 4: (0.011, 0.0125)}
HIDDEN_SLOT_Z = (0.34, 0.48)          # height of the slot (where objects appear) above the table
# user asked for falls ~10% slower: fall time scales as 1/sqrt(g), so g x (1/1.1)^2
HIDDEN_GRAVITY = -9.81 / 1.21
COVER_TONE = (0.46, 0.50, 0.58)


def _volume(shape, s):
    return {"cube": s ** 3, "sphere": math.pi / 6 * s ** 3, "cylinder": math.pi / 4 * s ** 3}[shape]


def bucket_part(name, r, h, rgb, nseg=28):
    """Round bucket: overlapping wall slabs on a cylinder floor; origin = inner floor centre."""
    t = WALL_T
    chord = 2 * (r + t) * math.tan(math.pi / nseg) + 2.5 * t
    boxes = [{"half": [t / 2, chord / 2, h / 2],
              "pos": [(r + t / 2) * math.cos(2 * math.pi * k / nseg),
                      (r + t / 2) * math.sin(2 * math.pi * k / nseg), h / 2],
              "quat": _zq(2 * math.pi * k / nseg)} for k in range(nseg)]
    boxes.append({"cyl": {"radius": r + t, "height": t}, "pos": [0, 0, -t / 2]})
    # render-only rounded rim over the slab tops (the slab joints showed as black dots)
    return {"name": name, "rgb": list(rgb), "boxes": boxes,
            "rim_torus": {"major": r + t / 2, "minor": t * 0.62, "z": h}}


def sample_spec(seed, level, hidden=False, tries=300):
    """hidden=True: the shelf is inside a closed box, objects drop out through a slot in its
    floor and are never visible before they fall; shapes are mixed (cubes, balls,
    cylinders). hidden=False reproduces the original count family exactly."""
    rng = np.random.default_rng(seed)
    L = LEVELS[level]
    for _ in range(tries):
        s = _try(rng, seed, level, L, hidden)
        if s is not None:
            return s
    raise RuntimeError(f"could not build seed {seed}")


def _try(rng, seed, level, L, hidden=False):
    variant = "bucket" if seed % 2 == 0 else "two_buckets"
    d = float(rng.uniform(*L["diam"]))
    n = int(rng.integers(L["n"][0], L["n"][1] + 1))
    k = min(int(rng.integers(L["lanes"][0], L["lanes"][1] + 1)), n)
    drop = float(rng.uniform(*L["drop"]))
    wall = float(rng.uniform(*(WALL_V2[level] if DESIGN == "v2" else L["wall"])))
    T_push = float(rng.uniform(*L["push_s"]))
    t0 = float(rng.uniform(*PUSH_START_S))
    if hidden:                     # extra draws only on the hidden path: open seeds unchanged
        d = float(rng.uniform(*HIDDEN_DIAM[level]))
        slot_z = float(rng.uniform(*HIDDEN_SLOT_Z))
        drop = slot_z + 0.025 + 1.2 * d            # shelf top = slot bottom + skirt depth

    # receivers. Balls tip off the shelf's front edge (y = 0) and land ~1 diameter in front.
    R = float(rng.uniform(0.055, 0.075)) + 2 * d
    y_edge = 0.0
    y_land = y_edge - 1.0 * d
    parts, containers, buckets = [], [], []
    if variant == "bucket":
        cy = y_land - float(rng.uniform(-0.35, 0.75)) * R      # edge over the opening ... past the far rim
        buckets.append(("bucket", 0.0, cy))
    else:
        gap = float(rng.uniform(0.01, 0.04))
        cy = y_land - float(rng.uniform(0.0, 0.6)) * R
        buckets.append(("bucket_left", -(R + WALL_T + gap / 2), cy))
        buckets.append(("bucket_right", +(R + WALL_T + gap / 2), cy))
    for nm, bx, by in buckets:
        b = bucket_part(nm, R, wall, BUCKET_TONE)
        b.update({"pos": [bx, by, WALL_T], "quat": [0, 0, 0, 1]})
        parts.append(b)
        containers.append({"name": nm, "kind": "bucket", "center": [bx, by, WALL_T],
                           "inner_r": R, "floor_z": WALL_T, "rim_z": WALL_T + wall})

    # lanes: x positions spread over the bucket(s); some near or beyond a rim
    x_span = (R * 1.25) if variant == "bucket" else (2 * R + 0.03)
    lane_w = 1.35 * d
    t = WALL_T * 0.6
    xs = []
    def over_wall(x):
        """Drop point right above a bucket wall: flat-sided objects come to rest on top of
        the 1 cm wall and their end location is undefined."""
        return any(abs(math.hypot(x - bx, y_land - by) - (R + WALL_T / 2)) < WALL_T / 2 + 0.7 * d
                   for _n, bx, by in buckets)
    for _ in range(200):
        x = float(rng.uniform(-x_span, x_span))
        if hidden and over_wall(x):
            continue
        if all(abs(x - y) >= lane_w + 2 * t + 0.004 for y in xs):
            xs.append(x)
        if len(xs) == k:
            break
    if len(xs) < k:
        return None
    xs.sort()
    counts = np.ones(k, int) + rng.multinomial(n - k, np.ones(k) / k)
    lane_len = (counts.max() * SPACING + 1.6) * d
    shelf_z = drop                                   # top of the shelf floor
    cx_shelf = (max(xs) + min(xs)) / 2
    half_w = (max(xs) - min(xs)) / 2 + lane_w / 2 + 2 * t
    sboxes = [{"half": [half_w, lane_len / 2, t / 2], "pos": [cx_shelf, lane_len / 2, -t / 2]}]
    for x in xs:
        for side in (-1, 1):
            sboxes.append({"half": [t / 2, lane_len / 2, 0.45 * d],
                           "pos": [x + side * (lane_w / 2 + t / 2), lane_len / 2, 0.45 * d]})
    sboxes.append({"half": [half_w, t / 2, 0.9 * d], "pos": [cx_shelf, lane_len + t / 2, 0.9 * d]})
    shelf = {"name": "shelf", "rgb": list(SHELF_TONE), "pos": [0, y_edge, shelf_z], "quat": [0, 0, 0, 1],
             "boxes": sboxes}
    posts = {"name": "posts", "rgb": list(SHELF_TONE), "background": True, "pos": [0, 0, 0],
             "quat": [0, 0, 0, 1], "boxes": [
                 {"half": [0.006, 0.006, (shelf_z - t) / 2],
                  "pos": [cx_shelf + s * (half_w - 0.006), y_edge + lane_len - 0.008, (shelf_z - t) / 2]}
                 for s in (-1, 1)]}
    paddle_start_y = y_edge + (counts.max() * SPACING + 0.55) * d + 0.007
    paddle_end_y = y_edge + 0.003                  # stops flush with the edge, never past it
    paddle = {"name": "paddle", "rgb": list(PADDLE_TONE), "kinematic": True,
              "pos": [0, paddle_start_y, shelf_z], "quat": [0, 0, 0, 1],
              "start_y": paddle_start_y, "end_y": paddle_end_y,
              "push_start_s": t0, "push_duration_s": T_push,
              "boxes": [{"half": [lane_w / 2 - 0.0015, 0.003, 0.4 * d], "pos": [x, 0.003, 0.42 * d]} for x in xs]}
    parts = parts + [shelf, posts, paddle]
    if hidden:
        # closed box over the shelf: top, sides, back, and a front skirt that reaches below
        # the shelf. Objects leave the shelf edge into a slot that is open only downward,
        # so the camera (always above) first sees each one as it drops out of the bottom.
        g = 1.6 * d + 0.004                         # slot depth in y, wider than any object
        Hc = 1.5 * d + 0.012                        # roof above the shelf floor
        s_below = 0.025 + 1.2 * d                   # skirt reaches this far below the shelf
        tw = 0.004
        y0, y1 = -g - tw, lane_len + 2 * t + tw
        xm = half_w + tw
        cov = [
            {"half": [xm + tw, (y1 - y0) / 2, tw / 2], "pos": [cx_shelf, (y0 + y1) / 2, Hc + tw / 2]},
            {"half": [xm + tw, tw / 2, (Hc + s_below) / 2], "pos": [cx_shelf, y0 + tw / 2, (Hc - s_below) / 2]},
            {"half": [xm + tw, tw / 2, Hc / 2], "pos": [cx_shelf, y1 - tw / 2, Hc / 2]},
        ]
        for sx in (-1, 1):
            cov.append({"half": [tw / 2, (y1 - y0) / 2, (Hc + s_below) / 2],
                        "pos": [cx_shelf + sx * (xm + tw / 2), (y0 + y1) / 2, (Hc - s_below) / 2]})
        parts.append({"name": "cover", "rgb": list(COVER_TONE), "pos": [0, y_edge, shelf_z],
                      "quat": [0, 0, 0, 1], "boxes": cov, "slot_bottom_z": shelf_z - s_below})
    # balls, packed against the back of each lane so every lane empties by the end
    if L["colours"] == "distinct":
        c1 = str(rng.choice(C.COLOURS))
        c2 = str(rng.choice([c for c in C.COLOURS if c != c1 and c not in C.NEAR_COLOURS[c1]]))
    else:
        c1 = str(rng.choice(C.COLOURS))
        c2 = str(rng.choice(C.NEAR_COLOURS[c1]))
    n1 = int(rng.integers(1, n)) if n > 1 else 1
    cols = [c1] * n1 + [c2] * (n - n1)
    rng.shuffle(cols)
    if hidden:
        k_sh = int(rng.integers(SHAPE_MIX[level][0], SHAPE_MIX[level][1] + 1))
        shape_set = [str(x) for x in rng.choice(C.SHAPES, k_sh, replace=False)]
        shapes = [str(rng.choice(shape_set)) for _ in range(n)]
        for sh in shape_set:                       # every listed shape really appears
            if sh not in shapes:
                shapes[int(rng.integers(0, n))] = sh
        if len(set(shapes)) < k_sh:
            return None
    else:
        shapes = ["sphere"] * n
    balls, b = [], 0
    for li, (x, cnt) in enumerate(zip(xs, counts)):
        for j in range(cnt):
            y = y_edge + (0.55 + j * SPACING) * d + (counts.max() - cnt) * SPACING * d
            sh = shapes[b]
            balls.append({"name": (f"obj_{b:02d}" if hidden else f"ball_{b:02d}"), "shape": sh,
                          "colour": cols[b], "size_word": "small",
                          "size_m": round(d, 4), "mass": round(BALL_DENSITY * _volume(sh, d), 6),
                          "friction": 0.35, "restitution": 0.3, "rolling_friction": 0.0015,
                          "start_pos": [x, float(y), shelf_z + d / 2 + 0.0005], "lane": li,
                          "role": "counted", "is_distractor": False})
            b += 1
    hx, hy = TABLE[0] / 2, TABLE[1] / 2
    rim = {"name": "table_rim", "rgb": list(C.TABLE_TONE), "background": True,
           "pos": [0, 0, 0], "quat": [0, 0, 0, 1], "boxes": [
               {"half": [0.005, hy, RIM_H / 2], "pos": [hx - 0.005, 0, RIM_H / 2]},
               {"half": [0.005, hy, RIM_H / 2], "pos": [-hx + 0.005, 0, RIM_H / 2]},
               {"half": [hx, 0.005, RIM_H / 2], "pos": [0, hy - 0.005, RIM_H / 2]},
               {"half": [hx, 0.005, RIM_H / 2], "pos": [0, -hy + 0.005, RIM_H / 2]}]}
    parts.append(rim)
    ext_x = max(max(abs(bx) + R + WALL_T for _n, bx, _y in buckets), half_w + abs(cx_shelf))
    if ext_x > hx - 0.02 or abs(cy) + R + WALL_T > hy - 0.02 or lane_len > hy - 0.03:
        return None
    if hidden:
        cam = _camera_tall(rng, float(np.mean([bx for _n, bx, _y in buckets])), cy,
                           drop - 0.025 - 1.2 * d, ext_x)
    else:
        cam = _camera(rng, float(np.mean([bx for _n, bx, _y in buckets])), cy, drop, ext_x)
    return {"family": "count_hidden" if hidden else "count", "seed": int(seed), "level": int(level),
            "variant": variant, "hidden_source": bool(hidden),
            "sim_hz": 960, "sim_frames": C.NFRAMES,
            **({"gravity": HIDDEN_GRAVITY} if hidden else {}),
            "table": {"size": list(TABLE), "thick": 0.04, "friction": 0.4},
            "objects": balls, "parts": parts, "containers": containers,
            "difficulty": {"level": level, "n_balls": n, "ball_diam_m": round(d, 4), "n_lanes": k,
                           "balls_per_lane": [int(c) for c in counts],
                           "drop_height_m": round(drop, 3), "bucket_wall_height_m": round(wall, 3),
                           "colour_similarity": L["colours"], "colours": sorted(set(cols)),
                           "release_duration_s": round(T_push, 2),
                           "release_interval_per_lane_s": round(T_push / (counts.max() + 1), 3),
                           "variant": variant, "hidden_source": bool(hidden),
                           "gravity_m_s2": round(-(HIDDEN_GRAVITY if hidden else -9.81), 3),
                           "shapes": sorted(set(shapes))},
            "camera": cam, "design": DESIGN}


def _camera(rng, x_mid, y_b, drop, ext_x, close=False, high=False):
    """In front, a little above; frames the shelf edge, the falls and the buckets.
    close=True (hidden family) sits ~20% nearer: the open family's level-4 balls came out
    at a median 6 px, below the ~9-10 px intended."""
    elev = math.radians(rng.uniform(22, 32))
    az = math.radians(rng.uniform(-15, 15)) - math.pi / 2
    if DESIGN == "v2":
        elev = math.radians(30 + (math.degrees(elev) - 22) * 0.8)       # 30-38 degrees
    if high:
        # hidden family: look down past the closed box into the buckets; at 22-32 degrees the
        # box hung in front of the bucket and hid most of each fall
        elev = math.radians(34 + (math.degrees(elev) - 22) * 1.2)
    if close:
        dist = 0.36 + 0.72 * drop + 0.95 * max(0.0, ext_x - 0.12) + rng.uniform(0.0, 0.03)
    else:
        dist = 0.45 + 0.9 * drop + 1.2 * max(0.0, ext_x - 0.12) + rng.uniform(0.0, 0.04)
    tgt = [float(x_mid + rng.uniform(-0.01, 0.01)), float(y_b * 0.5),
           float((0.35 if high else 0.5) * drop + 0.01)]
    loc = [tgt[0] + dist * math.cos(elev) * math.cos(az),
           tgt[1] + dist * math.cos(elev) * math.sin(az),
           tgt[2] + dist * math.sin(elev)]
    return {"location": [float(x) for x in loc], "target": tgt, "lens_mm": float(rng.uniform(32, 38)),
            "sensor_width_mm": 36.0, "motion": "static", "elev_deg": round(math.degrees(elev), 2),
            "azimuth_deg": round(math.degrees(az), 2), "distance_m": round(dist, 3)}


def _camera_tall(rng, x_mid, y_b, slot_z, ext_x):
    """Hidden family: a low, side-on view framed from the bucket bottoms to just above the
    slot in the box, so the whole fall is on screen; the box top may leave the frame.
    Distance is the larger of what the height and the width of that region need."""
    elev = math.radians(rng.uniform(15, 25))
    az = math.radians(rng.uniform(-12, 12)) - math.pi / 2
    if DESIGN == "v2":
        elev = math.radians(30 + (math.degrees(elev) - 15) * 0.8)       # 30-38 degrees
    lens = float(rng.uniform(34, 40))
    sw = 36.0
    sh = sw * C.RES_Y / C.RES_X
    span_z = slot_z + 0.06                          # table .. a little above the slot
    span_x = 2 * ext_x + 0.06
    d_h = (span_z * math.cos(elev)) / (2 * math.tan(math.atan(sh / 2 / lens)))
    d_w = span_x / (2 * math.tan(math.atan(sw / 2 / lens)))
    dist = 1.08 * max(d_h, d_w)
    tgt = [float(x_mid + rng.uniform(-0.01, 0.01)), float(y_b * 0.5), float(0.47 * span_z)]
    loc = [tgt[0] + dist * math.cos(elev) * math.cos(az),
           tgt[1] + dist * math.cos(elev) * math.sin(az),
           tgt[2] + dist * math.sin(elev)]
    return {"location": [float(x) for x in loc], "target": tgt, "lens_mm": lens,
            "sensor_width_mm": sw, "motion": "static", "elev_deg": round(math.degrees(elev), 2),
            "azimuth_deg": round(math.degrees(az), 2), "distance_m": round(dist, 3)}


def kinematic_pose(p, t):
    """Paddle pose at time t: slides from start_y to end_y at constant speed."""
    u = min(1.0, max(0.0, (t - p["push_start_s"]) / p["push_duration_s"]))
    y = p["start_y"] + (p["end_y"] - p["start_y"]) * u
    return [p["pos"][0], y, p["pos"][2]], [0, 0, 0, 1]


def part_motion_fn(spec):
    p = next(q for q in spec["parts"] if q["name"] == "paddle")
    return lambda t: {"paddle": kinematic_pose(p, t)}


def on_shelf(spec, p, size):
    shelf = next(q for q in spec["parts"] if q["name"] == "shelf")
    return p[1] > shelf["pos"][1] - 0.002 and abs(p[2] - shelf["pos"][2] - size / 2) < 0.01


def labels(spec, run):
    """[F][N] label of every ball on every frame: 'shelf' while on the shelf, else where()."""
    F, N = run["pos"].shape[:2]
    out = []
    for f in range(F):
        row = []
        for i in range(N):
            p = run["pos"][f, i]
            s = spec["objects"][i]["size_m"]
            row.append("shelf" if on_shelf(spec, p, s) else C.where(p, spec["containers"], 0.0, s / 2))
        out.append(row)
    return out


def transitions(lab_track, min_hold=2):
    """[(frame, from, to)] between settled labels; 'air' is in transit, never a state."""
    F = len(lab_track)
    out, cur = [], lab_track[0]
    f = 1
    while f < F:
        l = lab_track[f]
        if l != cur and l != "air":
            run_ = 1
            while f + run_ < F and lab_track[f + run_] == l:
                run_ += 1
            if run_ >= min_hold or f + run_ == F:
                out.append((f, cur, l))
                cur = l
                f += run_
                continue
        f += 1
    return out


def tunnelled(spec, run, i, lab_track):
    """True if ball i crossed a bucket wall instead of going over the rim: a direct change
    between a bucket and table/floor on consecutive frames while below that rim."""
    rims = {c["name"]: c["rim_z"] for c in spec["containers"]}
    z = run["pos"][:, i, 2]
    r = spec["objects"][i]["size_m"] / 2
    for f in range(1, len(lab_track)):
        a, b = lab_track[f - 1], lab_track[f]
        if a == b or "air" in (a, b):
            continue
        for side in (a, b):
            if side in rims and max(z[f - 1], z[f]) < rims[side] + 0.5 * r:
                return True
    return False


def analyse(spec):
    run = PH.simulate(spec, part_motion=part_motion_fn(spec), presettle_s=0.4)
    lab = labels(spec, run)
    objs = spec["objects"]
    F = len(lab)
    names = [c["name"] for c in spec["containers"]] + ["table", "floor", "shelf"]
    leave = {}
    for i, o in enumerate(objs):
        for f in range(F):
            if lab[f][i] != "shelf":
                leave[o["name"]] = f
                break
    f_last_off = max(leave.values()) if leave else F - 1
    f_after = min(F - 1, f_last_off + int(round(SETTLE_AFTER_POUR_S * C.FPS)))
    times = {"start": 0, "after_pour": f_after, "end": F - 1}
    counts = {}
    for tn, f in times.items():
        per = {}
        for nm in names:
            members = [i for i in range(len(objs)) if lab[f][i] == nm]
            per[nm] = {"total": len(members),
                       "by_colour": {c: sum(objs[i]["colour"] == c for i in members)
                                     for c in spec["difficulty"]["colours"]},
                       "by_shape": {sh: sum(objs[i]["shape"] == sh for i in members)
                                    for sh in sorted({o["shape"] for o in objs})}}
        per["air"] = {"total": sum(lab[f][i] == "air" for i in range(len(objs)))}
        counts[tn] = {"frame": f, "t": C.frame_time(f), "where": per}
    events, histories = [], {}
    for i, o in enumerate(objs):
        track = [lab[f][i] for f in range(F)]
        tr = transitions(track)
        histories[o["name"]] = {"start": track[0], "end": track[-1], "left_shelf_frame": leave.get(o["name"]),
                                "visited": sorted({l for l in track if l != "air"}),
                                "tunnelled": tunnelled(spec, run, i, track),
                                "transitions": [{"frame": f, "t": C.frame_time(f), "from": a, "to": b}
                                                for f, a, b in tr]}
        if o["name"] in leave:
            f = leave[o["name"]]
            events.append({"type": "dropped_off_shelf", "t": C.frame_time(f), "frame": f, "objects": [o["name"]]})
        for f, a, b in tr:
            if a == "shelf":
                kind = ("landed_in_" if b.startswith("bucket") else "landed_on_") + b
            elif b == "floor":
                kind = "fell_off_table"
            elif a.startswith("bucket"):
                kind = "bounced_out_of_" + a
            elif b.startswith("bucket"):
                kind = "rolled_into_" + b
            else:
                kind = "moved_to_" + b
            events.append({"type": kind, "t": C.frame_time(f), "frame": f, "objects": [o["name"]],
                           "from": a, "to": b})
    events.sort(key=lambda e: (e["t"], e["type"]))
    return run, {"labels_end": dict(zip([o["name"] for o in objs], lab[-1])),
                 "counts": counts, "named_times": times, "events": events, "histories": histories,
                 "left_shelf_frame": leave}


def sim_gate(spec, run, ana):
    end = ana["counts"]["end"]["where"]
    if end["air"]["total"]:
        return "a ball is in the air at the last frame"
    if end["shelf"]["total"]:
        return f"{end['shelf']['total']} balls never left the shelf"
    tun = [n for n, h in ana["histories"].items() if h["tunnelled"]]
    if tun:
        return f"balls {tun} crossed a bucket wall below its rim (tunnelling)"
    start = ana["counts"]["start"]["where"]["shelf"]["total"]
    if start != len(spec["objects"]):
        return f"only {start}/{len(spec['objects'])} balls on the shelf at the start"
    if sum(end[c["name"]]["total"] for c in spec["containers"]) == 0:
        return "no ball ended in a bucket"
    lf = sorted(ana["left_shelf_frame"].values())
    if len(lf) > 1 and (lf[-1] - lf[0]) < 0.4 * spec["difficulty"]["release_duration_s"] * C.FPS:
        return f"release took only {lf[-1] - lf[0]} frames; not a stream"
    return None
