"""pybullet world shared by both families: build from a scene spec, step, record.

Same spec + same `removed` set -> bit-identical trajectories. Removal never deletes a
body: the removed body is made static with collisions disabled, so every other body keeps
its index and the solver sees the same ordering. That is what lets a counterfactual
differ from the factual run only by the removal (checked by determinism_check()).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pylib"))
import pybullet as pb                                    # noqa: E402

import common as C                                       # noqa: E402

GRAVITY = -9.81
FLOOR_Z = -0.75                  # floor under the table; table top is z = 0
CONTACT_GAP_S = 0.06
MAX_SHAPES = 8                   # children per compound body; see _make_part             # a pair must be apart this long before a new collision counts


class World:
    def __init__(self, spec, removed=(), sim_hz=None):
        self.spec = spec
        self.hz = int(sim_hz or spec.get("sim_hz", 480))
        assert self.hz % C.FPS == 0
        self.sub = self.hz // C.FPS
        self.cid = pb.connect(pb.DIRECT)
        c = self.cid
        pb.resetSimulation(physicsClientId=c)
        pb.setGravity(0, 0, spec.get("gravity", GRAVITY), physicsClientId=c)
        pb.setPhysicsEngineParameter(fixedTimeStep=1.0 / self.hz, numSolverIterations=60,
                                     numSubSteps=0, deterministicOverlappingPairs=1,
                                     solverResidualThreshold=0.0,
                                     physicsClientId=c)
        # solverResidualThreshold=0: always run every solver iteration. With the default
        # early exit, the global residual -- and therefore every body's result -- depends on
        # which other contacts exist, so removing an untouched object moved others by mm.
        self.static_ids = []
        tb = spec["table"]
        hx, hy, th = tb["size"][0] / 2, tb["size"][1] / 2, tb["thick"]
        col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[hx, hy, th / 2], physicsClientId=c)
        self.table = pb.createMultiBody(0, col, basePosition=[0, 0, -th / 2], physicsClientId=c)
        pb.changeDynamics(self.table, -1, lateralFriction=tb.get("friction", 0.35),
                          restitution=0.3, physicsClientId=c)
        colf = pb.createCollisionShape(pb.GEOM_PLANE, physicsClientId=c)
        self.floor = pb.createMultiBody(0, colf, basePosition=[0, 0, FLOOR_Z], physicsClientId=c)
        pb.changeDynamics(self.floor, -1, lateralFriction=0.6, restitution=0.2, physicsClientId=c)
        self.static_ids = [self.table, self.floor]

        # containers / kinematic parts are compound boxes; built in spec order
        self.part_ids = {}
        for part in spec.get("parts", []):
            self.part_ids[part["name"]] = self._make_part(part)

        self.names = [o["name"] for o in spec["objects"]]
        self.ids = []
        removed = set(removed)
        for o in spec["objects"]:
            bid = self._make_object(o)
            if o["name"] in removed:
                pb.changeDynamics(bid, -1, mass=0, physicsClientId=c)
                pb.setCollisionFilterGroupMask(bid, -1, 0, 0, physicsClientId=c)
            self.ids.append(bid)
        self.removed = removed
        self.dyn_index = {bid: i for i, bid in enumerate(self.ids)}

    # ---- construction --------------------------------------------------------------
    def _make_object(self, o):
        c = self.cid
        if o["shape"] == "cube":
            h = o["size_m"] / 2
            col = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=[h, h, h], physicsClientId=c)
        elif o["shape"] == "sphere":
            col = pb.createCollisionShape(pb.GEOM_SPHERE, radius=o["size_m"] / 2, physicsClientId=c)
        elif o["shape"] == "cylinder":
            col = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=o["size_m"] / 2,
                                          height=o["size_m"], physicsClientId=c)
        else:
            raise ValueError(o["shape"])
        bid = pb.createMultiBody(o["mass"], col, basePosition=o["start_pos"],
                                 baseOrientation=o.get("start_quat", [0, 0, 0, 1]),
                                 physicsClientId=c)
        pb.changeDynamics(bid, -1, lateralFriction=o.get("friction", 0.35),
                          restitution=o.get("restitution", 0.4),
                          rollingFriction=o.get("rolling_friction", 0.00002),
                          spinningFriction=o.get("spinning_friction", 0.0001),
                          linearDamping=0.0, angularDamping=0.0, physicsClientId=c)
        if o["size_m"] < 0.03:
            # small fast objects tunnel through thin walls without swept collision
            pb.changeDynamics(bid, -1, ccdSweptSphereRadius=o["size_m"] * 0.4,
                              physicsClientId=c)
        return bid

    def _make_part(self, part):
        """Static or kinematic compound of boxes / cylinders, posed at part['pos'/'quat'];
        part['boxes'] = [{"half", "pos", "quat"?}] or [{"cyl": {radius, height}, "pos"}] in
        the part frame. Built as several bodies of at most MAX_SHAPES children each: one
        compound of 29 children (a bucket's 28 wall slabs + floor) silently lost the floor's
        collisions and small balls fell through it."""
        c = self.cid
        boxes = part["boxes"]
        bids = []
        for k0 in range(0, len(boxes), MAX_SHAPES):
            chunk = boxes[k0:k0 + MAX_SHAPES]
            kw = dict(shapeTypes=[], halfExtents=[], radii=[], lengths=[],
                      collisionFramePositions=[], collisionFrameOrientations=[])
            for b in chunk:
                if "cyl" in b:
                    kw["shapeTypes"].append(pb.GEOM_CYLINDER)
                    kw["halfExtents"].append([0, 0, 0])
                    kw["radii"].append(b["cyl"]["radius"])
                    kw["lengths"].append(b["cyl"]["height"])
                else:
                    kw["shapeTypes"].append(pb.GEOM_BOX)
                    kw["halfExtents"].append(b["half"])
                    kw["radii"].append(0.0)
                    kw["lengths"].append(0.0)
                kw["collisionFramePositions"].append(b["pos"])
                kw["collisionFrameOrientations"].append(b.get("quat", [0, 0, 0, 1]))
            col = pb.createCollisionShapeArray(physicsClientId=c, **kw)
            bid = pb.createMultiBody(0, col, basePosition=part["pos"],
                                     baseOrientation=part.get("quat", [0, 0, 0, 1]), physicsClientId=c)
            pb.changeDynamics(bid, -1, lateralFriction=part.get("friction", 0.4),
                              restitution=part.get("restitution", 0.3), physicsClientId=c)
            self.static_ids.append(bid)
            bids.append(bid)
        return bids

    def set_part_pose(self, name, pos, quat):
        for bid in self.part_ids[name]:
            pb.resetBasePositionAndOrientation(bid, pos, quat, physicsClientId=self.cid)

    # ---- stepping --------------------------------------------------------------------
    def run(self, nframes=C.NFRAMES, presettle_s=0.0, part_motion=None):
        """Simulate. Returns dict with pos [F,N,3], quat [F,N,4], speed [F,N] and a
        substep-resolution contact log among dynamic bodies.

        part_motion(t) -> {part_name: (pos, quat)} drives kinematic parts (time t in s,
        t=0 at video frame 0). presettle_s runs the world first with parts at t=0 and
        is not recorded (lets beads settle in their box before the clip starts).
        """
        c = self.cid
        dt = 1.0 / self.hz
        n = len(self.ids)
        # Settle every body onto its support before the clip starts (spawn heights carry a
        # small clearance, and a body dropping 0.5 mm would read as "started moving"), then
        # zero all velocities and only then apply the launch velocities.
        if part_motion:
            for k, (pp, qq) in part_motion(0.0).items():
                self.set_part_pose(k, pp, qq)
        for _ in range(int(round(max(presettle_s, 0.25) * self.hz))):
            pb.stepSimulation(physicsClientId=c)
        for o, bid in zip(self.spec["objects"], self.ids):
            pb.resetBaseVelocity(bid, [0, 0, 0], [0, 0, 0], physicsClientId=c)
            if o["name"] in self.removed:
                continue
            v, w = o.get("init_vel"), o.get("init_angvel")
            if v or w:
                pb.resetBaseVelocity(bid, v or [0, 0, 0], w or [0, 0, 0], physicsClientId=c)
        pos = np.zeros((nframes, n, 3))
        quat = np.zeros((nframes, n, 4))
        speed = np.zeros((nframes, n))
        contacts = []                    # [(t, a_idx, b_idx, normal_force)] pair onsets
        last_touch = {}                  # pair -> last substep time in contact
        onset = [None] * n               # first time speed > eps for bodies that started at rest
        onset_partners = [None] * n
        started_moving = [False] * n
        init_speed = None
        static_contacts = []             # [(t, idx, part_name)] onsets with kinematic parts
        part_names = {bid: k for k, v in self.part_ids.items() for bid in v}
        t = 0.0
        for f in range(nframes):
            if part_motion:
                for k, (pp, qq) in part_motion(f / C.FPS).items():
                    self.set_part_pose(k, pp, qq)
            for i, bid in enumerate(self.ids):
                p_, q_ = pb.getBasePositionAndOrientation(bid, physicsClientId=c)
                v_, _w = pb.getBaseVelocity(bid, physicsClientId=c)
                pos[f, i], quat[f, i] = p_, q_
                speed[f, i] = math.sqrt(sum(x * x for x in v_))
            if f == 0:
                init_speed = speed[0].copy()
            if f == nframes - 1:
                break
            for s in range(self.sub):
                if part_motion and s > 0:
                    for k, (pp, qq) in part_motion(t).items():
                        self.set_part_pose(k, pp, qq)
                pb.stepSimulation(physicsClientId=c)
                t += dt
                touching = {}
                for cp in pb.getContactPoints(physicsClientId=c):
                    a, b, fn = cp[1], cp[2], cp[9]
                    if a in self.dyn_index and b in self.dyn_index:
                        key = (min(self.dyn_index[a], self.dyn_index[b]),
                               max(self.dyn_index[a], self.dyn_index[b]))
                        touching[key] = max(touching.get(key, 0.0), fn)
                    elif (a in self.dyn_index and b in part_names) or (b in self.dyn_index and a in part_names):
                        i = self.dyn_index[a] if a in self.dyn_index else self.dyn_index[b]
                        pn = part_names[b] if a in self.dyn_index else part_names[a]
                        key = (i, "part:" + pn)
                        touching[key] = max(touching.get(key, 0.0), fn)
                for key, fn in touching.items():
                    prev = last_touch.get(key)
                    if prev is None or t - prev > CONTACT_GAP_S + dt / 2:
                        if isinstance(key[1], str):
                            static_contacts.append((round(t, 5), key[0], key[1][5:]))
                        else:
                            contacts.append((round(t, 5), key[0], key[1], round(fn, 4)))
                    last_touch[key] = t
                # motion onset for bodies that began at rest
                for i, bid in enumerate(self.ids):
                    if started_moving[i] or init_speed[i] > C.SPEED_EPS:
                        continue
                    v_, _w = pb.getBaseVelocity(bid, physicsClientId=c)
                    if math.sqrt(sum(x * x for x in v_)) > C.SPEED_EPS:
                        started_moving[i] = True
                        onset[i] = round(t, 5)
                        onset_partners[i] = sorted(
                            j for (a, b) in touching if not isinstance(b, str)
                            for j in ((b,) if a == i else (a,) if b == i else ()))
        pb.disconnect(c)
        return {"pos": pos, "quat": quat, "speed": speed, "contacts": contacts,
                "part_contacts": static_contacts, "onset": onset,
                "onset_partners": onset_partners, "init_speed": init_speed}


def simulate(spec, removed=(), part_motion=None, presettle_s=0.0):
    return World(spec, removed).run(nframes=spec.get("sim_frames", C.NFRAMES),
                                    part_motion=part_motion, presettle_s=presettle_s)


def max_traj_diff(r1, r2, skip=()):
    keep = [i for i in range(r1["pos"].shape[1]) if i not in set(skip)]
    return float(np.abs(r1["pos"][:, keep] - r2["pos"][:, keep]).max()) if keep else 0.0


def time_to_frame(t):
    """Nearest frame index for time t (s). Frames >= NFRAMES lie after the clip (only
    prediction scenes simulate that far) and are never rendered."""
    return int(max(0, round(t * C.FPS)))
