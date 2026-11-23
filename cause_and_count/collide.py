"""Family A: cause and counterfactual questions in cluttered scenes.

    sample_spec(seed, level)  -> scene spec (objects, launch velocities, camera)
    analyse(spec)             -> factual run, event log, cause graph, counterfactuals

A launcher is already moving at frame 0 and hits a chain of one or two resting objects,
ending at a target. Distractors fill the table; at harder levels they are smaller, more
numerous, closer to the chain, look like chain objects, and some are themselves launched
into other distractors (decoy collisions). Every answer comes from the simulator: the
cause graph from the contact log, counterfactuals from re-running physics with one object
removed.
"""
import math

import numpy as np

import common as C
import physics as PH

# Difficulty levels. Every factor is also recorded per scene, so later analysis can split
# by any one of them; the level co-varies all of them for the headline curve.
LEVELS = {
    1: dict(n_obj=(8, 10), base_size=(0.075, 0.09), similarity="distinct", near_gap=(2.5, 4.0),
            n_near=(0, 1), n_moving=(0, 0)),
    2: dict(n_obj=(14, 18), base_size=(0.05, 0.06), similarity="mixed", near_gap=(1.0, 2.0),
            n_near=(2, 3), n_moving=(1, 1)),
    3: dict(n_obj=(22, 28), base_size=(0.036, 0.044), similarity="similar", near_gap=(0.4, 1.0),
            n_near=(3, 5), n_moving=(1, 2)),
    4: dict(n_obj=(32, 40), base_size=(0.026, 0.032), similarity="similar", near_gap=(0.25, 0.6),
            n_near=(4, 6), n_moving=(2, 3)),
}
TABLE = (1.4, 0.9)
DENSITY = 500.0                     # kg/m^3, wood-like
MU = 0.2
G = 9.81


def _volume(shape, s):
    if shape == "cube":
        return s ** 3
    if shape == "sphere":
        return math.pi / 6 * s ** 3
    return math.pi / 4 * s ** 3                  # cylinder, height = diameter


def _launch(rng, obj, direction, dist, v_arrive):
    """Initial velocity so obj covers `dist` and arrives at about v_arrive.

    Spheres roll (almost no loss). Cubes and cylinders slide, decelerating at
    mu_obj * mu_table * g -- Bullet combines friction coefficients by multiplying them.
    """
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    if obj["shape"] == "sphere":
        v0 = v_arrive * 1.05
        r = obj["size_m"] / 2
        w = np.cross([0, 0, 1], d) * (v0 / r)    # rolling without slipping
        obj["init_angvel"] = [float(x) for x in w]
    else:
        a = obj["friction"] * MU * G
        v0 = math.sqrt(v_arrive ** 2 + 2 * a * dist)
    obj["init_vel"] = [float(d[0] * v0), float(d[1] * v0), 0.0]


def arrival_time(obj, dist, v_arrive):
    if obj["shape"] == "sphere":
        return dist / v_arrive
    a = obj["friction"] * MU * G
    return (math.sqrt(v_arrive ** 2 + 2 * a * dist) - v_arrive) / a


PREDICT_EXTRA_FRAMES = 48          # prediction scenes simulate 3 s past the end of the clip


def sample_spec(seed, level, predict=False, tries=400):
    """predict=True: the launcher is a slow rolling ball that reaches the chain only
    after the clip ends (5.5-6.4 s), so "what happens next" is answered by the part of the
    simulation that is never rendered."""
    rng = np.random.default_rng(seed)
    L = LEVELS[level]
    for _ in range(tries):
        spec = _try_spec(rng, seed, level, L, predict)
        if spec is not None:
            return spec
    raise RuntimeError(f"could not place seed {seed} level {level}")


def _try_spec(rng, seed, level, L, predict=False):
    n_obj = int(rng.integers(L["n_obj"][0], L["n_obj"][1] + 1))
    base = float(rng.uniform(*L["base_size"]))
    chain_len = int(rng.choice([2, 3]))          # launcher + (mid) + target
    similarity = L["similarity"]
    if similarity == "mixed":
        similarity = str(rng.choice(["distinct", "similar"]))
    used = set()

    def new_obj(name, colour=None, shape=None, size_word=None, avoid=()):
        for _ in range(60):
            col = colour or str(rng.choice(C.COLOURS))
            shp = shape or str(rng.choice(C.SHAPES))
            sw = size_word or str(rng.choice(C.SIZE_WORDS))
            key = (sw, col, shp)
            if key in used or (col, shp) in avoid:
                continue
            used.add(key)
            s = base * (C.LARGE_FACTOR if sw == "large" else 1.0)
            return {"name": name, "shape": shp, "colour": col, "size_word": sw,
                    "size_m": round(s, 4), "mass": round(DENSITY * _volume(shp, s), 5),
                    "friction": MU, "restitution": 0.6}
        return None

    # ---- causal chain --------------------------------------------------------------
    chain = []
    chain_cols = list(rng.choice(C.COLOURS, chain_len, replace=False))
    # one size for the whole chain: a small object hitting one 1.6x its size (4x the mass)
    # barely moves it, and the scene fails the "target moved" gate
    chain_size = str(rng.choice(C.SIZE_WORDS))
    for k in range(chain_len):
        # prediction: the slow rolling launcher is large and the rest small, so its ~0.18 m/s
        # arrival still moves the target clearly (equal sizes moved it only 1-2 cm)
        sw = ("large" if k == 0 else "small") if predict else chain_size
        o = new_obj(f"o{k}", colour=str(chain_cols[k]), size_word=sw,
                    shape="sphere" if (predict and k == 0) else None)
        if o is None:
            return None
        chain.append(o)
    hx, hy = TABLE[0] / 2 - 0.08, TABLE[1] / 2 - 0.08
    if predict:                                   # long roll: run along the table's length
        theta = float(rng.choice([0.0, math.pi]) + rng.uniform(-0.3, 0.3))
    else:
        theta = rng.uniform(0, 2 * math.pi)
    d = np.array([math.cos(theta), math.sin(theta), 0.0])
    if predict:
        tgt = d * rng.uniform(0.3, 0.55) + np.array([0.0, rng.uniform(-hy * 0.5, hy * 0.5), 0.0])
    else:
        tgt = np.array([rng.uniform(-hx * 0.6, hx * 0.6), rng.uniform(-hy * 0.6, hy * 0.6), 0.0])
    pts = [tgt]
    for k in range(chain_len - 2, 0, -1):         # mid objects, walking back from target
        gap = (chain[k]["size_m"] + chain[k + 1]["size_m"]) / 2 + rng.uniform(0.01, 0.04)
        pts.insert(0, pts[0] - d * gap)
    if predict:
        v_arr = float(rng.uniform(0.17, 0.21))
        run = 1.05 * v_arr * rng.uniform(5.4, 5.9)
    else:
        v_arr = float(rng.uniform(0.3, 0.5))
        run = rng.uniform(0.35, 0.85)
    pts.insert(0, pts[0] - d * (run + (chain[0]["size_m"] + chain[1]["size_m"]) / 2))
    for p in pts:
        if abs(p[0]) > hx or abs(p[1]) > hy:
            return None
    for o, p in zip(chain, pts):
        o["start_pos"] = [float(p[0]), float(p[1]), o["size_m"] / 2 + 0.0005]
        o["start_quat"] = _yaw_quat(rng.uniform(0, 2 * math.pi)) if o["shape"] != "sphere" else [0, 0, 0, 1]
    _launch(rng, chain[0], d, run, v_arr)
    roles = {chain[0]["name"]: "launcher", chain[-1]["name"]: "target"}
    for o in chain[1:-1]:
        roles[o["name"]] = "mid"

    # ---- distractors ---------------------------------------------------------------
    chain_keys = {(o["colour"], o["shape"]) for o in chain}
    chain_near = {(nc, o["shape"]) for o in chain for nc in C.NEAR_COLOURS[o["colour"]]}
    distractors = []
    n_near = int(rng.integers(L["n_near"][0], L["n_near"][1] + 1))
    n_dis = n_obj - chain_len

    def look(k_near):
        """(colour, shape, size_word) constraints for one distractor."""
        if similarity == "similar" and k_near is not None:
            src = chain[k_near]
            if rng.random() < 0.5:                # same colour + shape, other size
                return src["colour"], src["shape"], ("large" if src["size_word"] == "small" else "small"), ()
            return str(rng.choice(C.NEAR_COLOURS[src["colour"]])), src["shape"], src["size_word"], ()
        if similarity == "similar":
            return None, None, None, ()
        return None, None, None, chain_keys | chain_near

    placed = [(np.array(o["start_pos"]), o["size_m"]) for o in chain]
    corridor = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    corridor.append((pts[-1], pts[-1] + d * 0.25))      # where the target will slide
    for j in range(n_dis):
        k_near = int(rng.integers(0, chain_len)) if j < n_near else None
        if similarity == "similar" and k_near is None and rng.random() < 0.5:
            k_near = int(rng.integers(0, chain_len))     # look-alike, placed anywhere
            near_place = False
        else:
            near_place = j < n_near
        col, shp, sw, avoid = look(k_near)
        o = new_obj(f"d{j}", colour=col, shape=shp, size_word=sw, avoid=avoid)
        if o is None:
            o = new_obj(f"d{j}", avoid=avoid)
            if o is None:
                return None
        ok = False
        for _ in range(300):
            if near_place:
                src = np.array(chain[k_near]["start_pos"])
                side = np.array([-d[1], d[0], 0.0]) * rng.choice([-1, 1])
                g = rng.uniform(*L["near_gap"]) * base
                off = (chain[k_near]["size_m"] + o["size_m"]) / 2 + g
                along = rng.uniform(-1.0, 1.0) * base
                p = src + side * off + d * along
            else:
                p = np.array([rng.uniform(-hx, hx), rng.uniform(-hy, hy), 0.0])
            p[2] = 0.0
            if abs(p[0]) > hx or abs(p[1]) > hy:
                continue
            if any(np.linalg.norm((p - q)[:2]) < (s + o["size_m"]) / 2 + 0.3 * base
                   for q, s in placed):
                continue
            if any(_seg_dist(p, a, b) < (o["size_m"] + max(c["size_m"] for c in chain)) / 2 + 0.01
                   for a, b in corridor):
                continue
            ok = True
            break
        if not ok:
            used.discard((o["size_word"], o["colour"], o["shape"]))
            continue
        o["start_pos"] = [float(p[0]), float(p[1]), o["size_m"] / 2 + 0.0005]
        o["start_quat"] = _yaw_quat(rng.uniform(0, 2 * math.pi)) if o["shape"] != "sphere" else [0, 0, 0, 1]
        roles[o["name"]] = "distractor_near" if near_place else "distractor"
        placed.append((np.array(o["start_pos"]), o["size_m"]))
        distractors.append(o)
    if len(distractors) < n_dis - 2:
        return None

    # ---- moving distractors (decoy collisions away from the chain) --------------------
    n_moving = int(rng.integers(L["n_moving"][0], L["n_moving"][1] + 1))
    far = [o for o in distractors
           if min(np.linalg.norm(np.array(o["start_pos"][:2]) - pts_[:2]) for pts_ in pts) > 0.22]
    rng.shuffle(far)
    moving = []
    for o in far:
        if len(moving) >= n_moving:
            break
        others = [q for q in far if q is not o and q not in moving and roles[q["name"]] == "distractor"]
        if not others:
            break
        tgt_d = min(others, key=lambda q: np.linalg.norm(np.array(q["start_pos"]) - o["start_pos"]))
        vec = np.array(tgt_d["start_pos"]) - np.array(o["start_pos"])
        dist = np.linalg.norm(vec[:2]) - (o["size_m"] + tgt_d["size_m"]) / 2
        if dist < 0.05 or dist > 0.45:
            continue
        # its path must stay well clear of the chain's path, or it becomes part of the chain
        path = [np.array(o["start_pos"]) + u * vec for u in np.linspace(0, 1, 12)]
        if min(_seg_dist(q, a_, b_) for q in path for a_, b_ in corridor) < 0.12:
            continue
        vec[2] = 0
        _launch(rng, o, vec, dist, float(rng.uniform(0.3, 0.55)))
        roles[o["name"]] = "moving_distractor"
        moving.append(o)

    objects = chain + distractors
    # object names are opaque and shuffled so their order says nothing about role
    perm = rng.permutation(len(objects))
    objects = [objects[i] for i in perm]
    rename = {o["name"]: f"obj_{k:02d}" for k, o in enumerate(objects)}
    for o in objects:
        o["role"] = roles[o["name"]]
        o["name"] = rename[o["name"]]
        o["is_distractor"] = o["role"].endswith("distractor") or o["role"] == "distractor_near"

    spec = {
        "family": "collide_predict" if predict else "collide", "seed": int(seed),
        "level": int(level), "sim_hz": 480, "predict": bool(predict),
        "sim_frames": C.NFRAMES + (PREDICT_EXTRA_FRAMES if predict else 0),
        "table": {"size": list(TABLE), "thick": 0.04, "friction": MU},
        "objects": objects,
        "difficulty": {
            "level": level, "n_objects": len(objects), "base_size_m": round(base, 4),
            "similarity": similarity, "n_near_distractors": sum(o["role"] == "distractor_near" for o in objects),
            "near_gap_in_sizes": list(L["near_gap"]), "n_moving_distractors": len(moving),
            "chain_length": chain_len,
        },
        "camera": _camera(rng),
    }
    return spec


def _camera(rng):
    """Static camera in front of the table, looking down at it."""
    elev = math.radians(rng.uniform(38, 58))
    az = math.radians(rng.uniform(-25, 25)) - math.pi / 2       # in front = -y
    dist = rng.uniform(1.4, 1.6)
    tgt = [float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03)), 0.0]
    loc = [tgt[0] + dist * math.cos(elev) * math.cos(az),
           tgt[1] + dist * math.cos(elev) * math.sin(az),
           dist * math.sin(elev)]
    return {"location": [float(x) for x in loc], "target": tgt, "lens_mm": float(rng.uniform(30, 36)),
            "sensor_width_mm": 36.0, "motion": "static", "elev_deg": round(math.degrees(elev), 2),
            "azimuth_deg": round(math.degrees(az), 2), "distance_m": round(dist, 3)}


def _yaw_quat(a):
    return [0.0, 0.0, math.sin(a / 2), math.cos(a / 2)]


def _seg_dist(p, a, b):
    p, a, b = (np.asarray(x, float)[:2] for x in (p, a, b))
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


# ---- analysis --------------------------------------------------------------------------
CLIP = (0, C.NFRAMES - 1)                 # frames the video shows
AFTER = (C.NFRAMES - 1, None)             # from the last shown frame to the end of the sim


def motion_states(spec, run, window=CLIP):
    f0, f1 = window
    return [C.motion_state(run["pos"][:, i], o["size_m"], f0, f1)
            for i, o in enumerate(spec["objects"])]


def cause_graph(spec, run, window=(0, None)):
    """For every object whose motion_state is 'moved': how it came to move.

    'launched' if it was already moving at frame 0; otherwise the bodies it was touching,
    themselves moving, at the substep it first exceeded SPEED_EPS. An object with no such
    partner, or more than one, gets cause None / multiple causes and is not asked about.
    """
    objs = spec["objects"]
    states = motion_states(spec, run, window)
    graph = {}
    for i, o in enumerate(objs):
        if states[i] != "moved":
            continue
        if run["init_speed"][i] > C.SPEED_EPS:
            graph[o["name"]] = {"cause": "launched", "direct": [], "onset_s": 0.0}
            continue
        t_on = run["onset"][i]
        partners = run["onset_partners"][i] or []
        if t_on is None:
            graph[o["name"]] = {"cause": None, "direct": [], "onset_s": None}
            continue
        f = PH.time_to_frame(t_on)
        hitters = [objs[j]["name"] for j in partners
                   if run["speed"][max(0, f - 1), j] > C.SPEED_EPS or run["init_speed"][j] > C.SPEED_EPS]
        if not hitters:
            hitters = [objs[j]["name"] for j in partners]
        graph[o["name"]] = {"cause": "hit" if len(hitters) == 1 else ("multiple" if hitters else None),
                            "direct": hitters, "onset_s": t_on, "onset_frame": f}
    for name, g in graph.items():
        g["chain"] = _chain(name, graph)
    return graph


def _chain(name, graph, depth=0):
    """[root, ..., name] following single direct causes back to a launched object, or
    None when any link is missing or ambiguous."""
    g = graph.get(name)
    if g is None or depth > 10:
        return None
    if g["cause"] == "launched":
        return [name]
    if g["cause"] != "hit":
        return None
    up = _chain(g["direct"][0], graph, depth + 1)
    return None if up is None else up + [name]


def event_log(spec, run):
    """Collisions between objects, falls off the table and comes-to-rest, time-ordered."""
    objs = spec["objects"]
    ev = []
    for t, a, b, fn in run["contacts"]:
        ev.append({"type": "collision", "t": t, "frame": PH.time_to_frame(t),
                   "objects": [objs[a]["name"], objs[b]["name"]], "normal_force": fn})
    F = run["pos"].shape[0]
    for i, o in enumerate(objs):
        lab = [C.where(run["pos"][f, i], []) for f in range(F)]
        for f in range(1, F):
            if lab[f] == "floor" and lab[f - 1] != "floor":
                ev.append({"type": "fell_off_table", "t": C.frame_time(f), "frame": f,
                           "objects": [o["name"]]})
        moving = run["speed"][:, i] > C.SPEED_EPS
        if moving.any() and not moving[-1]:
            last = int(np.nonzero(moving)[0].max()) + 1
            ev.append({"type": "came_to_rest", "t": C.frame_time(last), "frame": last,
                       "objects": [o["name"]]})
    ev.sort(key=lambda e: (e["t"], e["type"]))
    return ev


MAX_CF = 6


def counterfactuals(spec, run, graph, rng):
    """Re-simulate with one object removed, for chain objects upstream of the target and
    for nearby / random distractors. Returns {removed_name: {"states": {...},
    "end_shift_m": {...}}} with states from the same motion_state() as the factual run."""
    objs = spec["objects"]
    names = [o["name"] for o in objs]
    tgt = next(o["name"] for o in objs if o["role"] == "target")
    cand = []
    ch = graph.get(tgt, {}).get("chain") or []
    cand += [n for n in ch if n != tgt]
    near = [o["name"] for o in objs if o["role"] == "distractor_near"]
    rng.shuffle(near)
    cand += near[:2]
    movers = [o["name"] for o in objs if o["role"] == "moving_distractor"]
    cand += movers[:1]
    rest = [n for n in names if n not in cand and n != tgt]
    rng.shuffle(rest)
    cand += rest[:max(0, MAX_CF - len(cand))]
    out = {}
    for r in cand[:MAX_CF]:
        rr = PH.simulate(spec, removed={r})
        states = {}
        shift = {}
        for i, o in enumerate(objs):
            if o["name"] == r:
                continue
            states[o["name"]] = C.motion_state(rr["pos"][:, i], o["size_m"], *CLIP)
            shift[o["name"]] = round(float(np.linalg.norm(rr["pos"][-1, i] - run["pos"][-1, i])), 4)
        out[r] = {"states": states, "end_shift_m": shift}
    return out


def determinism_check(spec, run):
    """(1) re-running with nothing removed reproduces every trajectory exactly;
    (2) removing an object that never touched anything leaves all other trajectories
    unchanged. (2) is what licenses reading a counterfactual difference as causal."""
    again = PH.simulate(spec)
    d_same = PH.max_traj_diff(run, again)
    touched = {a for _, a, b, _ in run["contacts"]} | {b for _, a, b, _ in run["contacts"]}
    states = motion_states(spec, run, (0, None))
    loners = [i for i, o in enumerate(spec["objects"])
              if i not in touched and states[i] == "still"]
    d_null, null_obj = None, None
    if loners:
        i = loners[0]
        null_obj = spec["objects"][i]["name"]
        rr = PH.simulate(spec, removed={null_obj})
        d_null = PH.max_traj_diff(run, rr, skip=(i,))
    return {"rerun_max_diff_m": d_same, "null_removal_obj": null_obj,
            "null_removal_max_diff_m": d_null}


def analyse(spec, rng):
    run = PH.simulate(spec)
    whole = (0, None)
    graph = cause_graph(spec, run, CLIP if not spec.get("predict") else whole)
    det = determinism_check(spec, run)
    ev = event_log(spec, run)
    for e in ev:
        e["in_clip"] = e["frame"] <= C.NFRAMES - 1
    names = [o["name"] for o in spec["objects"]]
    ana = {"cause_graph": graph, "events": ev, "determinism": det,
           "motion_states": dict(zip(names, motion_states(spec, run, CLIP)))}
    if spec.get("predict"):
        ana["motion_states_after_clip"] = dict(zip(names, motion_states(spec, run, AFTER)))
        ana["counterfactuals"] = {}
    else:
        ana["counterfactuals"] = counterfactuals(spec, run, graph, rng)
    return run, ana


def sim_gate(spec, run, ana):
    """Accept the simulated scene only if the planned story happened unambiguously.
    Returns None if fine, else a reason string. Fail closed."""
    det = ana["determinism"]
    if det["rerun_max_diff_m"] != 0.0:
        return f"rerun not bit-identical ({det['rerun_max_diff_m']:.2e} m)"
    if det["null_removal_max_diff_m"] is None:
        return "no untouched object to run the null-removal check on"
    if det["null_removal_max_diff_m"] > 1e-6:
        return f"null removal changed other trajectories by {det['null_removal_max_diff_m']:.2e} m"
    tgt = next(o["name"] for o in spec["objects"] if o["role"] == "target")
    g = ana["cause_graph"].get(tgt)
    if g is None:
        return "target did not move"
    if g.get("chain") is None:
        return f"target's cause is not a single clean chain ({g})"
    if len(g["chain"]) < 2:
        return "target chain too short"
    f_hit = g["onset_frame"]
    if spec.get("predict"):
        if ana["motion_states"][tgt] != "still":
            return "prediction target already moves inside the clip"
        if not (C.NFRAMES + 4 <= f_hit <= spec["sim_frames"] - 12):
            return f"prediction target set in motion at frame {f_hit}, not 0.25-2.2 s after the clip"
        launcher = g["chain"][0]
        if any(e["type"] == "collision" and e["in_clip"] and launcher in e["objects"]
               for e in ana["events"]):
            return "prediction launcher hits something inside the clip"
    elif not (8 <= f_hit <= C.NFRAMES - 16):
        return f"target set in motion at frame {f_hit}, too close to the clip edge"
    return None
