#!/usr/bin/env python3
"""
Kubric physical plausibility training data generator.

Each scene generates:
  rgb_real.mp4        — physically accurate PyBullet simulation
  rgb_implausible.mp4 — identical scene + one physics violation injected
  metadata.json       — violation type, frame, object index, timing
  qa_pairs.json       — 4 QA pairs per video (8 total: real + implausible)

Violation types:
  float        — object floats upward without any upward force
  grow         — object scale increases spontaneously
  color_change — object colour changes abruptly with no interaction
  wrong_direction — after collision, object bounces the wrong way
  multiply     — object spontaneously duplicates (copies inherit physics trajectory)
  spawn        — entirely new object appears from nowhere mid-scene
  phase_through — large object slowly moves through solid matter and the floor
  disappear     — object suddenly vanishes mid-scene
  teleport      — object instantly jumps to a distant position
  jitter        — object vibrates violently in place with no cause

Camera motion types (randomly selected per scene):
  static, pan, zoom_in, zoom_out, orbit
"""

import os, shutil, tempfile, logging, glob, subprocess, gc, json, math
from pathlib import Path
import numpy as np

import bpy
import kubric as kb
from kubric.simulator import PyBullet
from kubric.renderer import Blender
import pybullet as pb
from types import SimpleNamespace as NS

# ── Config ─────────────────────────────────────────────────────────────────
DEFAULT_SPP = 32

# Jitter shape controls (env vars so they need no plumbing through call sites).
# JITTER_HOLD = frames the displacement sign is held before flipping, so the
# oscillation period is 2*JITTER_HOLD frames. Default 1 = flip every frame =
# period 2, which is exactly Qwen3-VL's temporal_patch_size — the frame pair the
# patch-embed conv consumes contains +d and -d, whose mean is the base position,
# so the motion collapses into a static ghost. HOLD=2 (period 4) puts a real
# positional change between consecutive visual tokens.
# JITTER_AMP_SCALE scales the drawn amplitude. Neither consumes rng draws, so a
# fixed seed renders byte-identical scenes across settings — paired conditions.
# JITTER_CONST_MAG=1 holds the magnitude fixed and flips only the sign, so a
# frame pair averages to EXACTLY the base position: the object is static at token
# level and only the double-exposure ghost survives the patch-embed conv. That is
# the "static yet blurry" control — if the model still answers jitter, the label is
# driven by blur texture rather than by motion.
# JITTER_AXES restricts which axes shake. The original "xyz" drives a settled
# object (resting near z=0.12) below the floor on every negative-z frame, which
# injects a second, unlabelled violation (interpenetration) into jitter scenes.
# "xy" keeps the shake horizontal: still "vibrates in place", no floor contact.
# JITTER_FLOOR_Z clamps z from below when z-jitter is enabled at all.
JITTER_HOLD      = int(os.environ.get("JITTER_HOLD", "1"))
JITTER_AMP_SCALE = float(os.environ.get("JITTER_AMP_SCALE", "1.0"))
JITTER_CONST_MAG = os.environ.get("JITTER_CONST_MAG", "0") == "1"
JITTER_AXES      = os.environ.get("JITTER_AXES", "xyz").lower()
JITTER_FLOOR_Z   = float(os.environ.get("JITTER_FLOOR_Z", "0.12"))
# JITTER_STATIC_BLUR=1 builds the "static yet blurry" stimulus properly, in the
# renderer: the target is FROZEN at its violation_frame position (no motion of its
# own, ever) and oscillates only WITHIN each frame's shutter interval, so Cycles
# motion blur integrates it into a continuous smear. The object therefore does not
# move at all between frames, it only looks blurred — and nothing physical is
# violated, so the correct answer for these clips is "plausible". A post-hoc
# 2-frame average cannot do this: it leaves the object's own motion in place and
# renders two discrete ghosts instead of a smear.
JITTER_STATIC_BLUR = os.environ.get("JITTER_STATIC_BLUR", "0") == "1"

# ── Disappear acuity controls ──────────────────────────────────────────────
# The vision tower merges frames in PAIRS (temporal_patch_size=2), so with 60
# frames rendered as Blender frames 1..60 the pairs are (1,2), (3,4), ... i.e.
# each pair starts on an ODD frame. That makes the visibility of a brief vanish
# predictable from the architecture alone:
#   DISAPPEAR_FRAMES=0  permanent vanish (the original behaviour)
#   DISAPPEAR_FRAMES=1  one frame hidden -> its pair token holds a 50% ghost,
#                       never a full absence                    (hardest)
#   =2 with ALIGN=pair  both frames of ONE pair hidden -> one token-step with the
#                       object fully absent                     (clean gap)
#   =2 with ALIGN=straddle  one frame from each of two pairs -> two token-steps
#                       at 50%, never a full absence            (same stimulus to
#                       a human, harder for the model)
#   =4, =8              2 and 4 fully absent token-steps        (progressively easier)
DISAPPEAR_FRAMES = int(os.environ.get("DISAPPEAR_FRAMES", "0"))
DISAPPEAR_ALIGN  = os.environ.get("DISAPPEAR_ALIGN", "none").lower()  # none|pair|straddle
# DISAPPEAR_BLINK="on:off" strobes the object for the rest of the clip instead of
# hiding it once. "1:1" hides one frame of every pair, so EVERY token carries a
# steady 50% ghost and none is ever empty — after the violation frame the token
# sequence stops changing entirely, even though a viewer sees a 6 Hz flicker.
# "2:2" strobes at half that rate but empties every other pair completely, so the
# same kind of stimulus becomes fully legible. The pair between them isolates the
# pooling window with a continuous stimulus (no single-event timing involved).
DISAPPEAR_BLINK  = os.environ.get("DISAPPEAR_BLINK", "")           # e.g. "1:1" or "2:2"
# REAPPEAR_SHIFT_CELLS: after a brief vanish the object comes back displaced by
# this many MERGED TOKEN CELLS along the camera's screen-right axis (1 cell = 1/10
# of frame width at our resolution). At 0.5 the return position is inside the SAME
# token cell — to a human it reappears "in the same place", and the change exists
# only as sub-token content; at >=1 it lands in a different cell. Sweeping this
# isolates the grid's spatial quantum the way DISAPPEAR_FRAMES isolates the
# temporal one. Requires DISAPPEAR_FRAMES>0 (a vanish that ends).
REAPPEAR_SHIFT_CELLS = float(os.environ.get("REAPPEAR_SHIFT_CELLS", "0"))
TOKEN_CELLS_PER_WIDTH = float(os.environ.get("TOKEN_CELLS_PER_WIDTH", "10"))
# N_VIOLATED>1 applies the SAME violation to the first N objects, so a scene can
# hold several simultaneous implausibilities while clutter is swept.
N_VIOLATED = int(os.environ.get("N_VIOLATED", "1"))

# ── Scene-clutter controls ─────────────────────────────────────────────────
# NUM_OBJECTS forces the object count; TARGET_IDX pins which one is violated.
# Both override AFTER their rng draws, so the random stream stays aligned: object 0
# keeps the same asset, distance, height, scale and mass, and the camera and
# background are drawn earlier still. So raising NUM_OBJECTS adds distractors to an
# otherwise identical scene — the target's own tokens are unchanged, only the
# competition around them grows.
NUM_OBJECTS_ENV = os.environ.get("NUM_OBJECTS")
TARGET_IDX_ENV  = os.environ.get("TARGET_IDX")
CLUTTER_DRAW_N  = int(os.environ.get("CLUTTER_DRAW_N", "8"))   # fixed draw budget per scene

# ── Location-blink controls (violation_type=blink_loc) ─────────────────────
# A localization probe, not a plausibility stimulus. The target freezes at its
# violation-frame pose (position AND rotation, like `freeze`), then its position
# strobes between two offsets ±A along the camera's screen-right axis:
#   BLINK_LOC_MODE=blink : side alternates every BLINK_LOC_HOLD frames
#   BLINK_LOC_MODE=left|right|mid : parked at -A / +A / 0 (static controls)
# Frames merge in pairs starting on ODD frames, so with hold=2 ALIGN=pair makes
# each merged pair see one solid side (legible alternation) while ALIGN=straddle
# makes every pair see (L,R) = a constant double exposure — the spatial analog
# of dis_f2in vs dis_f2str. With hold=1 every pair is (L,R) regardless.
BLINK_LOC_AMP   = float(os.environ.get("BLINK_LOC_AMP", "2.0"))
BLINK_LOC_HOLD  = int(os.environ.get("BLINK_LOC_HOLD", "1"))
BLINK_LOC_MODE  = os.environ.get("BLINK_LOC_MODE", "blink").lower()
BLINK_LOC_ALIGN = os.environ.get("BLINK_LOC_ALIGN", "pair").lower()
# CAMERA_MOTION forces the camera mode (override AFTER the rng draw, stream
# stays aligned). left/right are only well-defined for a static camera.
CAMERA_MOTION_ENV = os.environ.get("CAMERA_MOTION")

# SAVE_SEG=1 saves per-frame instance segmentation (uint8 npz, 0=background,
# i+1 = objs[i], so the target is target_obj_idx+1) next to the videos. Blender
# renders this pass anyway — the generator used to just discard it. Combine
# with SPP=4 for a cheap seed-identical mask-harvest re-render: geometry is
# deterministic, so masks align exactly with videos rendered at full spp.
SAVE_SEG = os.environ.get("SAVE_SEG", "0") == "1"
SPP_ENV  = os.environ.get("SPP")
# SAVE_SIGNALS=1 saves the PRIMITIVES the injection experiments need, as ground
# truth instead of estimates (previously depth came from Video-Depth-Anything and
# tracks from CoTracker, so any negative result was confounded by estimation
# error). Every downstream cache is derivable offline from these:
#   depth_<side>.npz     float16 [T,H,W]  -> DPE / SD-VLM depth caches (any res)
#   poses_<side>.npz     per-frame object position+quaternion + camera params
#                        -> exact rigid-motion point tracks in CoTracker format,
#                           per-object 2D trajectories for the traj-image variant
SAVE_SIGNALS = os.environ.get("SAVE_SIGNALS", "0") == "1"

# Assets created DURING the impl-pass violation (multiply copies, spawn object)
# are not in objsI, so segmentation would map them to background. Every creation
# site appends here; cleared at the start of each impl pass; the impl-side
# save_segmentation call maps objsI + SPAWNED_ASSETS (ids continue after objs).
SPAWNED_ASSETS = []


def target_descriptor(seg_path, rgba, target_idx, violation_frame, frame_start):
    """Derive WHICH object the violation happened to, in terms a captioner can use:
    mask id, normalized image position, apparent size, and mean colour, taken at a
    frame just before the event. The old QA prompt only told the captioner "object
    index N", which it cannot map to anything visible — so it guessed, which is the
    likely source of right-violation/wrong-object captions."""
    try:
        seg = np.load(seg_path)["seg"]
    except Exception:
        return {}
    oid = int(target_idx) + 1
    fr = max(int(violation_frame) - 2, int(frame_start))
    i = fr - int(frame_start)
    if not (0 <= i < seg.shape[0]):
        return {}
    m = seg[i] == oid
    if m.sum() < 20:                       # try a few nearby frames
        for j in range(max(i - 4, 0), min(i + 5, seg.shape[0])):
            if (seg[j] == oid).sum() >= 20:
                i, m = j, seg[j] == oid
                break
    if m.sum() < 20:
        return {"target_mask_id": oid, "target_descriptor_note": "target not visible pre-violation"}
    H, W = m.shape
    ys, xs = np.nonzero(m)
    out = {
        "target_mask_id": oid,
        "target_descriptor_frame": int(i + int(frame_start)),
        "target_center_xy_norm": [round(float(xs.mean() / W), 3), round(float(ys.mean() / H), 3)],
        "target_area_frac": round(float(m.sum() / (H * W)), 4),
        "target_bbox_norm": [round(float(xs.min() / W), 3), round(float(ys.min() / H), 3),
                             round(float(xs.max() / W), 3), round(float(ys.max() / H), 3)],
    }
    try:
        img = np.asarray(rgba[i])[..., :3].astype(float)
        out["target_mean_rgb"] = [int(v) for v in img[m].mean(0)]
    except Exception:
        pass
    # where it sits in the frame, in words the captioner can match to a visible object
    cx, cy = out["target_center_xy_norm"]
    out["target_position_words"] = (
        f"{'left' if cx < 0.4 else 'right' if cx > 0.6 else 'horizontally centred'}"
        f" / {'upper' if cy < 0.4 else 'lower' if cy > 0.6 else 'vertically middle'} part of the frame")
    return out


def seg_id_roles(n_objs, target_idx, spawned, violation, extra):
    """Explicit mask-id -> role map. Ids follow the save order: objects 1..n, then
    assets created during the violation (multiply copies / spawn / substitute /
    exchange) continue from n+1 — so a captioner or the pooler can tell the
    violated object apart from every other mask."""
    roles = {"target": int(target_idx) + 1,
             "distractors": [i + 1 for i in range(n_objs) if i != int(target_idx)]}
    new_ids = list(range(n_objs + 1, n_objs + 1 + len(spawned)))
    if violation == "multiply":
        roles["copies"] = new_ids
    elif violation == "spawn":
        roles["spawned"] = new_ids
    elif violation == "substitute":
        roles["substitute_after"] = new_ids          # what the target BECOMES
        # The replacement is a NEW asset, so it carries a NEW mask id: the original
        # track ENDS and a new one BEGINS. Without this map a per-object tokenizer
        # reads an identity swap as disappear+spawn instead of "same object, new
        # appearance". continuity[new_id] = the id it continues.
        if new_ids:
            roles["continuity"] = {int(new_ids[0]): int(target_idx) + 1}
    elif violation == "exchange":
        roles["exchange_after"] = new_ids            # [target's new look, partner's new look]
        if "exchange_partner_idx" in extra:
            roles["exchange_partner"] = int(extra["exchange_partner_idx"]) + 1
        cont = {}
        if len(new_ids) > 0:
            cont[int(new_ids[0])] = int(target_idx) + 1
        if len(new_ids) > 1 and "exchange_partner_idx" in extra:
            cont[int(new_ids[1])] = int(extra["exchange_partner_idx"]) + 1
        if cont:
            roles["continuity"] = cont
    elif new_ids:
        roles["other_added"] = new_ids
    return roles


def target_visibility(seg_path, target_idx, violation_frame, frame_start, frame_end,
                      replacement_ids=None):
    """Empirical visibility of the violated object around the event, read off the
    saved instance segmentation. Catches occlusion that geometry checks miss —
    e.g. a teleport destination hidden behind another object, which would make
    the clip read as a disappear."""
    try:
        seg = np.load(seg_path)["seg"]
    except Exception:
        return {}
    oid = int(target_idx) + 1
    n = seg.shape[0]

    def px(fr):
        i = int(fr) - int(frame_start)
        return int((seg[i] == oid).sum()) if 0 <= i < n else -1

    before = [px(violation_frame - k) for k in (3, 2, 1)]
    after = [px(violation_frame + k) for k in (0, 1, 2, 3)]
    vis = (seg == oid).sum(axis=(1, 2))
    # For identity violations the ORIGINAL asset is hidden after the swap and its
    # replacement carries a different mask id — so counting only `oid` after the
    # event reads as a disappearance. Count the replacement instead.
    if replacement_ids:
        rep = np.isin(seg, list(replacement_ids))

        def rpx(fr):
            i = int(fr) - int(frame_start)
            return int(rep[i].sum()) if 0 <= i < n else -1
        after = [rpx(violation_frame + k) for k in (0, 1, 2, 3)]
    return {
        "target_px_before_violation": max(before),
        "target_px_after_violation": max(after),
        "target_px_after_is_replacement": bool(replacement_ids),
        "target_px_max_over_clip": int(vis.max()),
        "target_visible_frames": int((vis > 0).sum()),
        # a violated object should be clearly visible BEFORE the event; whether it
        # is visible after depends on the violation type (disappear: no)
        "target_clearly_visible_before": bool(max(before) >= 150),
    }


def save_signals(data, scene, objs, renderer, out_path_stem, frame_start, frame_end):
    """Save GT depth + per-frame object/camera poses (the primitives every
    injection experiment derives its cache from)."""
    # --- depth: keep full resolution, float16 (the mp4 alongside is only an
    # 8-bit colormap visualization and is lossy/quantized)
    d = data.get("depth")
    if d is not None:
        try:
            arr = np.asarray(d).astype(np.float16).squeeze(-1)
            np.savez_compressed(f"{out_path_stem}_depth.npz", depth=arr)
        except Exception as e:
            print(f"  WARNING: depth save failed ({e})")
    # --- poses: object rigid motion + camera, enough to project any 3D point to
    # any frame => exact point tracks without a tracker
    try:
        T = int(frame_end) - int(frame_start) + 1
        pos = np.zeros((len(objs), T, 3), np.float32)
        quat = np.zeros((len(objs), T, 4), np.float32)
        for i, o in enumerate(objs):
            b = o.linked_objects[renderer]
            act = b.animation_data.action if b.animation_data else None
            lx, ly, lz = _get_loc_curves(act) if act else (None, None, None)
            for t in range(T):
                fr = int(frame_start) + t
                pos[i, t] = ((lx.evaluate(fr) if lx else b.location[0]),
                             (ly.evaluate(fr) if ly else b.location[1]),
                             (lz.evaluate(fr) if lz else b.location[2]))
                q = getattr(b, "rotation_quaternion", (1, 0, 0, 0))
                quat[i, t] = tuple(q)[:4]
        cam = scene.camera
        cam_pos = np.zeros((T, 3), np.float32)
        cam_quat = np.zeros((T, 4), np.float32)
        for t in range(T):
            fr = int(frame_start) + t
            try:
                cam_pos[t] = cam.get_value_at("position", fr)
                cam_quat[t] = cam.get_value_at("quaternion", fr)
            except Exception:
                cam_pos[t] = np.asarray(cam.position, np.float32)
                cam_quat[t] = np.asarray(cam.quaternion, np.float32)
        np.savez_compressed(f"{out_path_stem}_poses.npz",
                            obj_position=pos, obj_quaternion=quat,
                            cam_position=cam_pos, cam_quaternion=cam_quat,
                            focal_length=np.float32(getattr(cam, "focal_length", 35.0)),
                            sensor_width=np.float32(getattr(cam, "sensor_width", 32.0)),
                            frame_start=np.int32(frame_start))
    except Exception as e:
        print(f"  WARNING: pose save failed ({e})")


def save_segmentation(data, scene, objs, out_path):
    seg = data.get("segmentation")
    if seg is None:
        print("  WARNING: renderer returned no segmentation layer")
        return
    try:
        seg = kb.adjust_segmentation_idxs(seg, scene.assets, objs)
        np.savez_compressed(out_path, seg=seg.astype(np.uint8).squeeze(-1))
    except Exception as e:                       # fall back to raw ids + mapping
        ids = [getattr(o, "segmentation_id", -1) for o in objs]
        np.savez_compressed(out_path, seg_raw=np.asarray(seg).squeeze(-1),
                            obj_segmentation_ids=np.asarray(ids))
        print(f"  WARNING: adjust_segmentation_idxs failed ({e}); saved raw ids")

VIOLATION_TYPES = ["float", "resize", "color_change", "wrong_direction", "multiply", "spawn",
                   "phase_through", "disappear", "teleport", "jitter", "substitute", "exchange"]

DARK_BACKGROUNDS = [
    "abandoned_hall_01", "adams_place_bridge", "autoshop_01", "bathroom",
    "carpentry_shop_02", "castle_corridor", "castle_hall", "coffee_shop_1k",
    "conference_room", "courtyard_night", "dining_room", "empty_workshop",
    "entrance_hall", "fireplace", "garage", "hall_of_mammals", "hotel_room",
    "industrial_pipe_and_valve_01", "industrial_sunset_puresky", "lebombo",
    "machine_shop_01", "museum_of_ethnography", "narrow_moonlit_road",
    "night_bridge", "old_depot", "old_hall", "old_room",
    "peppermint_powerplant", "phone_shop_01", "photo_studio_01",
    "piazza_san_marco", "preller_drive", "reading_room", "red_wall",
    "royal_esplanade", "secluded_beach", "shudu_lake", "small_empty_house",
    "solitude_interior", "st_fagans_interior", "studio_small_03",
    "syferfontein_0d", "the_sky_is_on_fire", "thatch_chapel", "theater_01",
    "theater_02", "tiergarten", "urban_alley_01", "urban_courtyard",
    "urban_street_04", "venice_sunset", "veranda", "vintage_measuring_lab",
    "warehouse", "workshop", "zen_garden",
]


# QA generation is handled by a separate script (generate_kubric_qa.py)
# which sends video frames + metadata to a VLM (Gemini) to produce
# grounded, object-specific QA pairs.


def apply_spawn_violation(sceneI, rendererI, gso_source, asset_pool,
                           violation, target_obj, target_blender,
                           violation_frame, frame_start, frame_end,
                           rng, all_objs=None, target_idx=None,
                           cam_pos=None, cam_lookat=None) -> dict:
    """
    Handle multiply and spawn violations by adding new objects to the
    Blender scene after PyBullet has already run.
    Objects are hidden before violation_frame and visible from it onward.
    Returns metadata dict.
    """
    extra = {}

    # Get target's position at violation_frame from its fcurves
    anim   = target_blender.animation_data
    action = anim.action if anim else None
    if action:
        cx = next((fc for fc in action.fcurves
                   if fc.data_path == "location" and fc.array_index == 0), None)
        cy = next((fc for fc in action.fcurves
                   if fc.data_path == "location" and fc.array_index == 1), None)
        cz = next((fc for fc in action.fcurves
                   if fc.data_path == "location" and fc.array_index == 2), None)
        base_pos = (
            cx.evaluate(violation_frame) if cx else 0.0,
            cy.evaluate(violation_frame) if cy else 0.0,
            cz.evaluate(violation_frame) if cz else 2.0,
        )
    else:
        base_pos = tuple(target_obj.position)

    if violation == "multiply":
        n_copies = int(rng.randint(1, 5))   # 1–4 copies
        extra["n_copies"] = n_copies
        copy_positions = []

        # Read target's velocity at violation_frame from its fcurves
        # so copies behave physically (same momentum as the original)
        anim   = target_blender.animation_data
        action = anim.action if anim else None
        if action:
            cx = next((fc for fc in action.fcurves
                       if fc.data_path == "location" and fc.array_index == 0), None)
            cy = next((fc for fc in action.fcurves
                       if fc.data_path == "location" and fc.array_index == 1), None)
            cz = next((fc for fc in action.fcurves
                       if fc.data_path == "location" and fc.array_index == 2), None)
            # Velocity = displacement between consecutive frames
            vf = max(frame_start, violation_frame - 1)
            base_vx = (cx.evaluate(violation_frame) - cx.evaluate(vf)) if cx else 0.0
            base_vy = (cy.evaluate(violation_frame) - cy.evaluate(vf)) if cy else 0.0
            base_vz = (cz.evaluate(violation_frame) - cz.evaluate(vf)) if cz else 0.0
        else:
            base_vx = base_vy = base_vz = 0.0

        gravity = -0.068  # approx 9.81 m/s² at 12 fps (1/144 s² per frame²)
        floor_z = 0.12    # floor level + half object radius (approximate)
        restitution = 0.45

        for k in range(n_copies):
            # Spread copies outward from target with a small random kick
            spread = rng.uniform(0.8, 2.5, size=2)
            sign   = rng.choice([-1, 1], size=2)
            pos = (base_pos[0] + sign[0] * spread[0],
                   base_pos[1] + sign[1] * spread[1],
                   base_pos[2])
            copy_positions.append([float(pos[0]), float(pos[1]), float(pos[2])])

            # Kick velocity: target velocity + small outward divergence
            kick_x = float(base_vx + sign[0] * rng.uniform(0.05, 0.20))
            kick_y = float(base_vy + sign[1] * rng.uniform(0.05, 0.20))
            kick_z = float(base_vz)

            # Duplicate the target asset
            copy_obj = gso_source.create(
                asset_id=target_obj.asset_id,
                name=f"multiply_copy_{k}")
            copy_obj.scale = target_obj.scale
            sceneI += copy_obj
            SPAWNED_ASSETS.append(copy_obj)

            b_copy = copy_obj.linked_objects[rendererI]

            # Hide before violation_frame, show from it onward
            b_copy.hide_render   = True
            b_copy.hide_viewport = True
            b_copy.keyframe_insert(data_path="hide_render",   frame=violation_frame - 1)
            b_copy.keyframe_insert(data_path="hide_viewport", frame=violation_frame - 1)
            b_copy.hide_render   = False
            b_copy.hide_viewport = False
            b_copy.keyframe_insert(data_path="hide_render",   frame=violation_frame)
            b_copy.keyframe_insert(data_path="hide_viewport", frame=violation_frame)

            # Keyframe invisible holding position before violation
            for fr in range(frame_start, violation_frame):
                b_copy.location = pos
                b_copy.keyframe_insert(data_path="location", frame=fr)

            # Physics trajectory from violation_frame: inherit velocity + gravity
            # Simulate simple bounce at floor_z with restitution
            z  = pos[2]
            vz = kick_z
            vx = kick_x
            vy = kick_y
            for fr in range(violation_frame, frame_end + 1):
                b_copy.location = (pos[0] + vx * (fr - violation_frame),
                                   pos[1] + vy * (fr - violation_frame),
                                   z)
                b_copy.keyframe_insert(data_path="location", frame=fr)
                # Step forward one frame
                vz += gravity
                z  += vz
                if z < floor_z and vz < 0:
                    z  = floor_z
                    vz = -vz * restitution  # bounce

        extra["copy_positions"] = copy_positions

    elif violation == "spawn":
        # A completely new random object appears from nowhere
        # Pick an asset different from target if possible
        candidates = [a for a in asset_pool if a != target_obj.asset_id]
        asset_id = rng.choice(candidates if candidates else asset_pool)

        spawn_pos = (
            float(rng.uniform(-4.0, 4.0)),
            float(rng.uniform(-4.0, 4.0)),
            float(rng.uniform(3.0, 7.0)),   # appears mid-air
        )
        extra["spawn_asset"]    = str(asset_id)
        extra["spawn_position"] = list(spawn_pos)

        spawn_obj = gso_source.create(asset_id=asset_id, name="spawn_obj")
        spawn_obj.scale = float(rng.uniform(8.0, 15.0))
        sceneI += spawn_obj
        SPAWNED_ASSETS.append(spawn_obj)

        b_spawn = spawn_obj.linked_objects[rendererI]

        # Hidden before violation_frame
        b_spawn.hide_render   = True
        b_spawn.hide_viewport = True
        b_spawn.keyframe_insert(data_path="hide_render",   frame=violation_frame - 1)
        b_spawn.keyframe_insert(data_path="hide_viewport", frame=violation_frame - 1)
        b_spawn.hide_render   = False
        b_spawn.hide_viewport = False
        b_spawn.keyframe_insert(data_path="hide_render",   frame=violation_frame)
        b_spawn.keyframe_insert(data_path="hide_viewport", frame=violation_frame)

        # Falls under gravity from spawn_pos
        gravity = -0.03
        vx = float(rng.uniform(-0.1, 0.1))
        vy = float(rng.uniform(-0.1, 0.1))

        for fr in range(frame_start, violation_frame):
            b_spawn.location = spawn_pos
            b_spawn.keyframe_insert(data_path="location", frame=fr)

        for fr in range(violation_frame, frame_end + 1):
            steps = fr - violation_frame
            new_loc = (
                spawn_pos[0] + vx * steps,
                spawn_pos[1] + vy * steps,
                max(0.1, spawn_pos[2] + 0.5 * gravity * steps ** 2),
            )
            b_spawn.location = new_loc
            b_spawn.keyframe_insert(data_path="location", frame=fr)

    elif violation == "disappear":
        # Target object vanishes at violation_frame, for DISAPPEAR_FRAMES frames
        # (0 = forever). Pairs start on odd Blender frames, so shift the start to
        # land the hidden window inside one pair or across two.
        vf = violation_frame
        if DISAPPEAR_ALIGN == "pair" and vf % 2 == 0:
            vf += 1                      # odd start -> window begins a pair
        elif DISAPPEAR_ALIGN == "straddle" and vf % 2 == 1:
            vf += 1                      # even start -> window crosses a pair boundary
        extra["disappear_frames"] = DISAPPEAR_FRAMES
        extra["disappear_align"]  = DISAPPEAR_ALIGN
        extra["disappear_start"]  = vf
        extra["pair_index_start"] = (vf - 1) // 2      # which frame-pair it starts in
        extra["intra_pair"]       = (vf % 2 == 1)      # True = window opens a pair

        # Reappear displaced by N token cells: the object vanishes briefly and
        # returns at what looks like the same spot, but shifted by a controlled
        # fraction of a TOKEN CELL. Below one cell the change lives entirely
        # inside a single token (invisible to the grid by construction); at one
        # cell or more it crosses into a different cell.
        if REAPPEAR_SHIFT_CELLS and DISAPPEAR_FRAMES > 0 and cam_pos is not None:
            act = (target_blender.animation_data.action
                   if target_blender.animation_data else None)
            cx, cy, cz = _get_loc_curves(act) if act else (None, None, None)
            if cx is not None:
                basis = camera_basis(cam_pos, cam_lookat)
                fwd, right, _ = basis
                resume = vf + DISAPPEAR_FRAMES          # first visible frame again
                p0 = np.array([cx.evaluate(resume), cy.evaluate(resume), cz.evaluate(resume)])
                depth = float(np.dot(p0 - np.array(cam_pos, float), fwd))
                half_w = (16.0 / 35.0) * depth          # focal 35 / sensor 32
                # one cell = 2/TOKEN_CELLS_PER_WIDTH in ecc units (ecc spans -1..1)
                world_per_cell = half_w * (2.0 / TOKEN_CELLS_PER_WIDTH)
                dvec = right * (REAPPEAR_SHIFT_CELLS * world_per_cell)
                for ax, curve in ((0, cx), (1, cy), (2, cz)):
                    base = {fr: curve.evaluate(fr) for fr in range(resume, frame_end + 1)}
                    _remove_from(curve, resume)
                    for fr in range(resume, frame_end + 1):
                        curve.keyframe_points.insert(fr, float(base[fr] + dvec[ax]),
                                                     options={"FAST"})
                    curve.update()
                extra["reappear_shift_cells"] = REAPPEAR_SHIFT_CELLS
                extra["reappear_shift_world"] = round(float(np.linalg.norm(dvec)), 4)
                extra["reappear_frame"] = int(resume)
                extra["reappear_shift_ecc"] = round(
                    REAPPEAR_SHIFT_CELLS * 2.0 / TOKEN_CELLS_PER_WIDTH, 4)

        if DISAPPEAR_BLINK:
            on, off = (int(x) for x in DISAPPEAR_BLINK.split(":"))
            if vf % 2 == 0:
                vf += 1                  # start on an odd frame so the pattern aligns with pairs
            extra["disappear_blink"] = DISAPPEAR_BLINK
            extra["disappear_start"] = vf
            hidden = []
            for fr in range(vf - 1, frame_end + 1):
                hide = fr >= vf and ((fr - vf) % (on + off)) >= on
                target_blender.hide_render   = hide
                target_blender.hide_viewport = hide
                target_blender.keyframe_insert(data_path="hide_render",   frame=fr)
                target_blender.keyframe_insert(data_path="hide_viewport", frame=fr)
                if hide:
                    hidden.append(fr)
            extra["hidden_frames"] = hidden
            return extra

        target_blender.hide_render   = False
        target_blender.hide_viewport = False
        target_blender.keyframe_insert(data_path="hide_render",   frame=vf - 1)
        target_blender.keyframe_insert(data_path="hide_viewport", frame=vf - 1)
        target_blender.hide_render   = True
        target_blender.hide_viewport = True
        target_blender.keyframe_insert(data_path="hide_render",   frame=vf)
        target_blender.keyframe_insert(data_path="hide_viewport", frame=vf)
        if DISAPPEAR_FRAMES > 0:
            back = vf + DISAPPEAR_FRAMES
            if back <= frame_end:
                target_blender.hide_render   = False
                target_blender.hide_viewport = False
                target_blender.keyframe_insert(data_path="hide_render",   frame=back)
                target_blender.keyframe_insert(data_path="hide_viewport", frame=back)
                extra["disappear_return"] = back

    return extra


# ── GPU rendering setup ──────────────────────────────────────────────────────
def enable_gpu_rendering(renderer=None):
    """Activate CUDA devices for Blender Cycles and tell Kubric to use GPU.
    Mirrors the fix from https://github.com/google-research/kubric/issues/...:
    get_devices() returns (cuda_devices, opencl_devices) — iterate and activate each.
    """
    try:
        prefs        = bpy.context.preferences
        cycles_prefs = prefs.addons["cycles"].preferences
        cycles_prefs.compute_device_type = "CUDA"

        cuda_devices, opencl_devices = cycles_prefs.get_devices()
        activated = []
        for device in cuda_devices:
            if device.type != "CPU":
                device.use = True
                activated.append(device.name)

        if activated:
            bpy.context.scene.cycles.device = "GPU"
            # Also tell Kubric's renderer wrapper so it doesn't override us
            if renderer is not None:
                renderer.use_gpu = True
            print(f"  [GPU] Activated CUDA devices: {activated}")
        else:
            print("  [GPU] No CUDA devices found — using CPU")
    except Exception as e:
        print(f"  [GPU] Could not enable GPU rendering: {e}")

    if JITTER_STATIC_BLUR:
        # shutter = 1 frame, centred, so the sub-frame keyframes below are swept
        bpy.context.scene.render.use_motion_blur = True
        bpy.context.scene.render.motion_blur_shutter = 1.0
        print("  [BLUR] motion blur ON (shutter 1.0)")

    # Use all available CPU threads for rendering. Under slurm, os.cpu_count()
    # reports the whole node, so 384 threads get crammed into a 32-cpu cgroup and
    # thrash; RENDER_THREADS (set from SLURM_CPUS_PER_TASK) keeps it honest.
    n_threads = int(os.environ.get("RENDER_THREADS") or (os.cpu_count() or 8))
    bpy.context.scene.render.threads_mode = 'FIXED'
    bpy.context.scene.render.threads = n_threads
    print(f"  [CPU] Render threads: {n_threads}")


# ── Helpers ─────────────────────────────────────────────────────────────────
def cleanup_scene():
    try:
        pb.disconnect()
    except Exception:
        pass
    gc.collect()
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    except Exception:
        pass


def ffmpeg_exe():
    import shutil as _sh
    ff = _sh.which("ffmpeg")
    if ff:
        return ff
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_sequence(pattern_glob: str, out_mp4: Path, fps: int):
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps),
        "-pattern_type", "glob", "-i", pattern_glob,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def encode_depth(pattern_glob: str, out_mp4: Path, fps: int):
    """Normalize 32-bit float depth TIFFs to 8-bit grayscale and encode to mp4."""
    import imageio
    frames = sorted(glob.glob(pattern_glob))
    if not frames:
        print(f"  WARNING: no depth frames matching {pattern_glob}")
        return

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="depth_norm_")

    try:
        # Read all frames to find global min/max for consistent normalization
        raw = [imageio.imread(f).astype(np.float32) for f in frames]
        all_vals = np.concatenate([r.ravel() for r in raw])
        # Clip outliers (infinite depth → use 99th percentile)
        finite = all_vals[np.isfinite(all_vals)]
        if len(finite) == 0:
            print(f"  WARNING: all depth values are non-finite")
            return
        d_min = float(np.percentile(finite, 1))
        d_max = float(np.percentile(finite, 99))
        d_range = max(d_max - d_min, 1e-6)

        try:
            import matplotlib
            cmap = matplotlib.colormaps["turbo"]
        except ImportError:
            # The prebuilt kubruntu image has no matplotlib, and pip-installing it
            # drags in numpy 2.x, which breaks every numpy-1.x-compiled module in
            # that container (kubric, bpy, tensorflow). Depth videos are cosmetic
            # here, so fall back to a numpy-only grey ramp instead of failing the
            # scene and losing metadata.json.
            cmap = lambda x: np.stack([x, x, x, np.ones_like(x)], axis=-1)

        for i, r in enumerate(raw):
            normed = np.clip((r - d_min) / d_range, 0.0, 1.0)
            colored = (cmap(normed)[:, :, :3] * 255).astype(np.uint8)  # RGB from colormap
            imageio.imwrite(os.path.join(tmp_dir, f"depth_{i:04d}.png"), colored)

        encode_sequence(os.path.join(tmp_dir, "depth_*.png"), out_mp4, fps)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def animate_camera(scene, renderer, rng,
                   cam_pos_start, cam_look_at,
                   frame_start, frame_end,
                   motion_type: str) -> str:
    """Set Blender keyframes to add camera movement over the clip.
    Returns a human-readable description of the actual motion chosen."""
    cam_obj = scene.camera.linked_objects[renderer]

    x0, y0, z0 = cam_pos_start

    if motion_type == "static":
        return "the camera is stationary and does not move throughout the clip"

    elif motion_type == "pan":
        # Gentle horizontal pan — camera drifts sideways
        dx = rng.uniform(-3.0, 3.0)
        dy = rng.uniform(-3.0, 3.0)
        positions = [
            (x0,        y0,        z0, frame_start),
            (x0 + dx,   y0 + dy,   z0, frame_end),
        ]
        for x, y, z, fr in positions:
            cam_obj.location = (x, y, z)
            cam_obj.keyframe_insert(data_path="location", frame=fr)
        # Describe dominant pan direction in world space
        if abs(dx) >= abs(dy):
            direction = "left to right" if dx > 0 else "right to left"
            axis = "horizontally"
        else:
            direction = "forward" if dy > 0 else "backward"
            axis = "along its depth axis"
        return f"the camera pans {axis} ({direction}) across the scene"

    elif motion_type in ("zoom_in", "zoom_out"):
        cam_data = cam_obj.data
        focal_start = 35.0
        focal_end   = 60.0 if motion_type == "zoom_in" else 24.0
        cam_data.lens = focal_start
        cam_data.keyframe_insert(data_path="lens", frame=frame_start)
        cam_data.lens = focal_end
        cam_data.keyframe_insert(data_path="lens", frame=frame_end)
        if motion_type == "zoom_in":
            return "the camera zooms in, making objects appear progressively larger"
        else:
            return "the camera zooms out, making objects appear progressively smaller"

    elif motion_type == "orbit":
        # Camera orbits around look_at point, maintaining distance
        dist = math.sqrt(x0**2 + y0**2)
        start_angle = math.atan2(y0, x0)
        sweep = rng.uniform(0.3, 0.8)  # radians — positive = counter-clockwise
        steps = 8
        for s in range(steps + 1):
            frac = s / steps
            angle = start_angle + sweep * frac
            fr = int(frame_start + frac * (frame_end - frame_start))
            x = dist * math.cos(angle)
            y = dist * math.sin(angle)
            cam_obj.location = (x, y, z0)
            cam_obj.keyframe_insert(data_path="location", frame=fr)
        direction = "left to right (counter-clockwise)" if sweep > 0 else "right to left (clockwise)"
        return f"the camera orbits around the scene from {direction}"

    return f"the camera moves ({motion_type})"


def _get_loc_curves(action):
    """Return (x_curve, y_curve, z_curve) for location from a Blender action."""
    curves = {}
    for fc in action.fcurves:
        if fc.data_path == "location":
            curves[fc.array_index] = fc
    return curves.get(0), curves.get(1), curves.get(2)


def _get_rot_curves(action):
    curves = {}
    for fc in action.fcurves:
        if fc.data_path == "rotation_euler":
            curves[fc.array_index] = fc
    return curves.get(0), curves.get(1), curves.get(2)


def _remove_from(curve, from_frame):
    """Remove all keyframe points at or after from_frame."""
    if curve is None:
        return
    # Collect frame numbers first — point references go stale after removal
    frames = [kp.co.x for kp in curve.keyframe_points if kp.co.x >= from_frame]
    for fr in frames:
        idx = next((i for i, kp in enumerate(curve.keyframe_points)
                    if kp.co.x == fr), None)
        if idx is not None:
            curve.keyframe_points.remove(curve.keyframe_points[idx])


def apply_phase_through(objsI, target_obj_idx, rendererI,
                        violation_frame, frame_start, frame_end, rng):
    """Make the target object pass through another object smoothly.
    Scans all frames to find when target and victim are naturally closest,
    then at that moment the target continues its trajectory instead of
    bouncing — passing right through the victim."""
    extra = {}
    target_b = objsI[target_obj_idx].linked_objects[rendererI]
    anim = target_b.animation_data
    if not anim or not anim.action:
        return extra
    action = anim.action
    cx, cy, cz = _get_loc_curves(action)
    if not all([cx, cy, cz]):
        return extra

    # Collect other objects' fcurves
    others = []
    for i, obj in enumerate(objsI):
        if i == target_obj_idx:
            continue
        vb = obj.linked_objects[rendererI]
        va = vb.animation_data
        if not va or not va.action:
            continue
        vact = va.action
        vcx = next((fc for fc in vact.fcurves if fc.data_path == "location" and fc.array_index == 0), None)
        vcy = next((fc for fc in vact.fcurves if fc.data_path == "location" and fc.array_index == 1), None)
        vcz = next((fc for fc in vact.fcurves if fc.data_path == "location" and fc.array_index == 2), None)
        if all([vcx, vcy, vcz]):
            others.append((i, vcx, vcy, vcz))

    if not others:
        return extra

    # Find the frame where distance between target and any other object
    # is DECREASING fastest (= approaching, before collision bounce).
    # Then find the closest-approach frame right after.
    best_frame = violation_frame
    best_dist = float("inf")
    best_victim_idx = 0

    # First pass: find closest approach (collision point)
    for fr in range(frame_start, frame_end + 1):
        tx = cx.evaluate(fr)
        ty = cy.evaluate(fr)
        tz = cz.evaluate(fr)
        for vi, vcx_o, vcy_o, vcz_o in others:
            d = math.sqrt((tx - vcx_o.evaluate(fr))**2 +
                          (ty - vcy_o.evaluate(fr))**2 +
                          (tz - vcz_o.evaluate(fr))**2)
            if d < best_dist:
                best_dist = d
                best_frame = fr
                best_victim_idx = vi

    # Start the violation BEFORE the collision — use the PRE-bounce velocity.
    # Go back enough frames that the approach is visible and we capture the
    # velocity while the object is still heading TOWARD the victim.
    phase_frame = max(frame_start + 3, best_frame - 8)

    # Read velocity well BEFORE the collision (3 frames before closest approach)
    # This is the approach velocity — heading toward the victim, not bouncing away.
    pre_bounce = max(frame_start + 1, best_frame - 3)
    nat_vx = cx.evaluate(pre_bounce) - cx.evaluate(pre_bounce - 1)
    nat_vy = cy.evaluate(pre_bounce) - cy.evaluate(pre_bounce - 1)
    nat_vz = cz.evaluate(pre_bounce) - cz.evaluate(pre_bounce - 1)
    speed = math.sqrt(nat_vx**2 + nat_vy**2 + nat_vz**2)

    # If the object is barely moving, use the early-simulation velocity
    if speed < 0.03:
        nat_vx = cx.evaluate(frame_start + 2) - cx.evaluate(frame_start + 1)
        nat_vy = cy.evaluate(frame_start + 2) - cy.evaluate(frame_start + 1)
        nat_vz = cz.evaluate(frame_start + 2) - cz.evaluate(frame_start + 1)
        speed = math.sqrt(nat_vx**2 + nat_vy**2 + nat_vz**2) or 1.0
        nat_vx, nat_vy, nat_vz = nat_vx/speed * 0.08, nat_vy/speed * 0.08, nat_vz/speed * 0.08

    # Position at phase_frame (continuous from simulation, no teleport)
    bx = cx.evaluate(phase_frame)
    by = cy.evaluate(phase_frame)
    bz = cz.evaluate(phase_frame)

    victim_curves = others[0]  # get first victim's curves for metadata
    for vi, vcx, vcy, vcz in others:
        if vi == best_victim_idx:
            victim_curves = (vi, vcx, vcy, vcz)
            break
    _, vvcx, vvcy, vvcz = victim_curves
    victim_pos = [float(vvcx.evaluate(best_frame)),
                  float(vvcy.evaluate(best_frame)),
                  float(vvcz.evaluate(best_frame))]

    extra["phase_frame"]              = int(phase_frame)
    extra["closest_approach_frame"]   = int(best_frame)
    extra["closest_approach_dist"]    = float(best_dist)
    extra["phase_velocity_per_frame"] = [float(nat_vx), float(nat_vy), float(nat_vz)]
    extra["phase_start_pos"]          = [float(bx), float(by), float(bz)]
    extra["phase_victim_pos"]         = victim_pos

    # Override target fcurves from phase_frame: continue in a straight line
    # at its natural velocity — no collision response, passes through everything
    for curve, base, vel in ((cx, bx, nat_vx), (cy, by, nat_vy), (cz, bz, nat_vz)):
        _remove_from(curve, phase_frame)
        for fr in range(phase_frame, frame_end + 1):
            steps = fr - phase_frame
            curve.keyframe_points.insert(
                fr, base + vel * steps, options={"FAST"})
        curve.update()

    return extra


def camera_basis(cam_pos, cam_lookat):
    """(fwd, right, up) unit vectors for the camera."""
    fwd = np.array(cam_lookat, float) - np.array(cam_pos, float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return fwd, right, up


def screen_ecc(p, cam_pos, basis):
    """Normalized image coords of world point p: (x, y) in [-1,1] inside frame.
    Square sensor: focal 35 mm / sensor 32 mm -> half-extent = (16/35)*depth."""
    fwd, right, up = basis
    v = np.array(p, float) - np.array(cam_pos, float)
    depth = float(np.dot(v, fwd))
    if depth <= 0.1:
        return 9.9, 9.9, depth
    half = (16.0 / 35.0) * depth
    return float(np.dot(v, right) / half), float(np.dot(v, up) / half), depth


def apply_violation_keyframes(blender_obj, violation,
                               violation_frame, frame_start, frame_end,
                               rng, cam_pos=None, cam_lookat=None,
                               other_positions=None):
    """
    Directly manipulate the PyBullet-written fcurves to introduce a
    physics violation from violation_frame onward.
    Uses curve.evaluate(frame) to read animated positions — this is the
    correct way to read Blender animation data, not blender_obj.location.
    """
    extra = {}

    anim = blender_obj.animation_data
    if anim is None or anim.action is None:
        print(f"  WARNING: {blender_obj.name} has no animation data — skipping violation")
        return extra

    action = anim.action
    cx, cy, cz = _get_loc_curves(action)

    if violation == "float":
        float_speed = rng.uniform(0.08, 0.18)
        extra["float_speed_per_frame"] = float(float_speed)

        if cz is not None:
            z_base = cz.evaluate(violation_frame)
            _remove_from(cz, violation_frame)
            for fr in range(violation_frame, frame_end + 1):
                new_z = z_base + float_speed * (fr - violation_frame)
                cz.keyframe_points.insert(fr, new_z, options={"FAST"})
            cz.update()

    elif violation == "freeze":
        for curve in (cx, cy, cz):
            if curve is not None:
                val = curve.evaluate(violation_frame)
                _remove_from(curve, violation_frame + 1)
                curve.keyframe_points.insert(frame_end, val, options={"FAST"})
                curve.update()
        rx, ry, rz = _get_rot_curves(action)
        for curve in (rx, ry, rz):
            if curve is not None:
                val = curve.evaluate(violation_frame)
                _remove_from(curve, violation_frame + 1)
                curve.keyframe_points.insert(frame_end, val, options={"FAST"})
                curve.update()
        if cx:
            extra["frozen_location"] = [
                cx.evaluate(violation_frame),
                cy.evaluate(violation_frame) if cy else 0,
                cz.evaluate(violation_frame) if cz else 0,
            ]

    elif violation == "resize":
        # 50/50 grow or shrink (this is why it is no longer called "grow")
        if rng.rand() < 0.5:
            scale_factor = float(rng.uniform(2.5, 5.0))   # grows to 2.5–5× size
            extra["resize_direction"] = "grow"
        else:
            scale_factor = float(rng.uniform(0.10, 0.35))  # shrinks to 10–35% of size
            extra["resize_direction"] = "shrink"
        extra["scale_factor"] = scale_factor
        for axis in range(3):
            sc = next((fc for fc in action.fcurves
                       if fc.data_path == "scale" and fc.array_index == axis), None)
            base_val = sc.evaluate(violation_frame) if sc else blender_obj.scale[axis]
            if sc is None:
                sc = action.fcurves.new(data_path="scale", index=axis)
                sc.keyframe_points.insert(violation_frame - 1, base_val, options={"FAST"})
            _remove_from(sc, violation_frame)
            for fr in range(violation_frame, frame_end + 1):
                frac = (fr - violation_frame) / max(frame_end - violation_frame, 1)
                sc.keyframe_points.insert(
                    fr, base_val * (1.0 + (scale_factor - 1.0) * frac),
                    options={"FAST"})
            sc.update()

    elif violation == "color_change":
        # Works on ANY material: insert a Mix Shader at the output level.
        # Before violation_frame: original material. After: solid color.
        for mat in blender_obj.data.materials:
            if not mat or not mat.use_nodes:
                continue
            tree = mat.node_tree
            output_node = tree.nodes.get("Material Output")
            if not output_node or not output_node.inputs["Surface"].links:
                continue

            new_col = (float(rng.uniform(0, 1)),
                       float(rng.uniform(0, 1)),
                       float(rng.uniform(0, 1)), 1.0)
            extra["new_color"] = list(new_col)

            # Get the current shader connected to output
            surface_link = output_node.inputs["Surface"].links[0]
            original_shader = surface_link.from_socket

            # New solid-color shader (Diffuse so it still responds to lighting)
            diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
            diffuse.inputs["Color"].default_value = new_col

            # Mix Shader: factor 0 = original, factor 1 = new color
            mix = tree.nodes.new("ShaderNodeMixShader")
            tree.links.remove(surface_link)
            tree.links.new(original_shader, mix.inputs[1])
            tree.links.new(diffuse.outputs[0], mix.inputs[2])
            tree.links.new(mix.outputs[0], output_node.inputs["Surface"])

            # Animate: original until violation_frame, then new color
            mix.inputs["Fac"].default_value = 0.0
            mix.inputs["Fac"].keyframe_insert(
                data_path="default_value", frame=violation_frame - 1)
            mix.inputs["Fac"].default_value = 1.0
            mix.inputs["Fac"].keyframe_insert(
                data_path="default_value", frame=violation_frame)
            break  # only modify the first material

    elif violation == "wrong_direction":
        if cx is not None and cy is not None and cz is not None:
            # Find a collision: scan for the frame with the largest velocity
            # change (acceleration spike = bounce/collision event)
            best_accel = 0.0
            collision_frame = violation_frame
            for fr in range(frame_start + 2, frame_end - 2):
                # Velocity before and after this frame
                vx_before = cx.evaluate(fr) - cx.evaluate(fr - 1)
                vy_before = cy.evaluate(fr) - cy.evaluate(fr - 1)
                vz_before = cz.evaluate(fr) - cz.evaluate(fr - 1)
                vx_after  = cx.evaluate(fr + 1) - cx.evaluate(fr)
                vy_after  = cy.evaluate(fr + 1) - cy.evaluate(fr)
                vz_after  = cz.evaluate(fr + 1) - cz.evaluate(fr)
                # Acceleration = change in velocity
                ax = vx_after - vx_before
                ay = vy_after - vy_before
                az = vz_after - vz_before
                accel = math.sqrt(ax**2 + ay**2 + az**2)
                if accel > best_accel:
                    best_accel = accel
                    collision_frame = fr

            # Read the correct post-collision velocity (what PyBullet computed)
            correct_vx = cx.evaluate(collision_frame + 1) - cx.evaluate(collision_frame)
            correct_vy = cy.evaluate(collision_frame + 1) - cy.evaluate(collision_frame)
            correct_vz = cz.evaluate(collision_frame + 1) - cz.evaluate(collision_frame)
            correct_speed = math.sqrt(correct_vx**2 + correct_vy**2 + correct_vz**2) or 0.15

            # Compute a WRONG direction: rotate the correct bounce by 90-150°
            # around the z-axis. This keeps it clearly a bounce (same speed,
            # same vertical component) but in the wrong horizontal direction.
            wrong_angle = float(rng.uniform(1.6, 2.6))  # ~90°–150° rotation
            cos_a = math.cos(wrong_angle)
            sin_a = math.sin(wrong_angle)
            wrong_vx = correct_vx * cos_a - correct_vy * sin_a
            wrong_vy = correct_vx * sin_a + correct_vy * cos_a
            wrong_vz = correct_vz  # keep vertical component natural

            # Ensure minimum speed so it's visible
            wrong_speed = math.sqrt(wrong_vx**2 + wrong_vy**2)
            if wrong_speed < 0.1:
                wrong_vx = float(rng.choice([-1, 1])) * 0.15
                wrong_vy = float(rng.choice([-1, 1])) * 0.15

            extra["collision_frame"]        = int(collision_frame)
            extra["collision_accel"]        = float(best_accel)
            extra["correct_velocity"]       = [float(correct_vx), float(correct_vy), float(correct_vz)]
            extra["wrong_velocity"]         = [float(wrong_vx), float(wrong_vy), float(wrong_vz)]
            extra["rotation_angle_rad"]     = float(wrong_angle)

            bx = cx.evaluate(collision_frame)
            by = cy.evaluate(collision_frame)
            bz = cz.evaluate(collision_frame)

            gravity = -0.068  # match PyBullet gravity at 12 fps

            # Override from collision_frame: same speed, wrong direction, proper gravity
            _remove_from(cx, collision_frame)
            _remove_from(cy, collision_frame)
            _remove_from(cz, collision_frame)

            z = bz
            vz = wrong_vz
            for fr in range(collision_frame, frame_end + 1):
                steps = fr - collision_frame
                cx.keyframe_points.insert(
                    fr, bx + wrong_vx * steps, options={"FAST"})
                cy.keyframe_points.insert(
                    fr, by + wrong_vy * steps, options={"FAST"})
                cz.keyframe_points.insert(fr, z, options={"FAST"})
                vz += gravity
                z  += vz
                if z < 0.12 and vz < 0:
                    z = 0.12
                    vz = -vz * 0.4  # floor bounce
            cx.update()
            cy.update()
            cz.update()

    elif violation == "teleport":
        # Object instantly jumps to a completely different position
        if cx is not None and cy is not None and cz is not None:
            bx = cx.evaluate(violation_frame)
            by = cy.evaluate(violation_frame)
            bz = cz.evaluate(violation_frame)

            # Destination must be ON SCREEN and clearly displaced there, else a
            # teleport whose endpoint lands off-frame is pixel-identical to a
            # disappear (the teleport/vanish confound). Draw a FIXED number of
            # candidates (keeps the rng stream deterministic) and score them.
            N_CAND = 24
            cands = []
            for _ in range(N_CAND):
                cands.append((float(rng.choice([-1, 1]) * rng.uniform(3.0, 8.0)),
                              float(rng.choice([-1, 1]) * rng.uniform(3.0, 8.0)),
                              float(rng.uniform(-1.0, 3.0))))
            basis = camera_basis(cam_pos, cam_lookat) if cam_pos is not None else None
            src_ecc = screen_ecc((bx, by, bz), cam_pos, basis) if basis else (0, 0, 1)
            best, best_score = None, -1e9
            for dx, dy, dz in cands:
                p = (bx + dx, by + dy, max(0.5, bz + dz))
                if basis is None:
                    best = p
                    break
                ex, ey, depth = screen_ecc(p, cam_pos, basis)
                in_frame = abs(ex) < 0.80 and abs(ey) < 0.80 and depth > 1.0
                shift = ((ex - src_ecc[0]) ** 2 + (ey - src_ecc[1]) ** 2) ** 0.5
                clearance = min([float(np.linalg.norm(np.array(p) - np.array(o)))
                                 for o in (other_positions or [])] or [99.0])
                score = (100.0 if in_frame else 0.0) + 10.0 * min(shift, 1.2) \
                        + min(clearance, 3.0) - (5.0 if clearance < 1.2 else 0.0)
                if score > best_score:
                    best, best_score = p, score
            new_x, new_y, new_z = best
            dst_ecc = screen_ecc((new_x, new_y, new_z), cam_pos, basis) if basis else (0, 0, 1)

            extra["teleport_from"] = [float(bx), float(by), float(bz)]
            extra["teleport_to"]   = [float(new_x), float(new_y), float(new_z)]
            extra["teleport_src_ecc"] = [round(src_ecc[0], 3), round(src_ecc[1], 3)]
            extra["teleport_dst_ecc"] = [round(dst_ecc[0], 3), round(dst_ecc[1], 3)]
            extra["teleport_both_in_frame"] = bool(
                abs(src_ecc[0]) < 0.95 and abs(src_ecc[1]) < 0.95 and
                abs(dst_ecc[0]) < 0.95 and abs(dst_ecc[1]) < 0.95)
            extra["teleport_screen_shift"] = round(
                ((dst_ecc[0] - src_ecc[0]) ** 2 + (dst_ecc[1] - src_ecc[1]) ** 2) ** 0.5, 3)

            # Read velocity at violation_frame — object keeps its momentum after teleport
            vf = max(frame_start, violation_frame - 1)
            vx = cx.evaluate(violation_frame) - cx.evaluate(vf)
            vy = cy.evaluate(violation_frame) - cy.evaluate(vf)
            vz = cz.evaluate(violation_frame) - cz.evaluate(vf)

            gravity = -0.068

            for curve, new_base, vel in ((cx, new_x, vx), (cy, new_y, vy), (cz, new_z, vz)):
                _remove_from(curve, violation_frame)
                z = new_base
                v = vel
                for fr in range(violation_frame, frame_end + 1):
                    steps = fr - violation_frame
                    if curve == cz:
                        # Apply gravity for z-axis with floor bounce
                        curve.keyframe_points.insert(fr, z, options={"FAST"})
                        v += gravity
                        z += v
                        if z < 0.12 and v < 0:
                            z = 0.12
                            v = -v * 0.4
                    else:
                        curve.keyframe_points.insert(
                            fr, new_base + vel * steps, options={"FAST"})
                curve.update()

    elif violation == "jitter":
        # Object vibrates violently in place with no physical cause.
        # Add high-frequency random noise to the existing trajectory.
        if cx is not None and cy is not None and cz is not None:
            amplitude = float(rng.uniform(0.3, 0.8))  # Blender units
            amplitude *= JITTER_AMP_SCALE
            extra["jitter_amplitude"]  = amplitude
            extra["jitter_hold"]       = JITTER_HOLD          # period = 2*hold frames
            extra["jitter_amp_scale"]  = JITTER_AMP_SCALE
            extra["jitter_const_mag"]  = JITTER_CONST_MAG
            extra["jitter_axes"]       = JITTER_AXES
            extra["jitter_static_blur"] = JITTER_STATIC_BLUR

            for axis, curve in (("x", cx), ("y", cy), ("z", cz)):
                for fr in range(violation_frame, frame_end + 1):
                    base_val = curve.evaluate(fr)
                    # draw either way so the rng stream (and thus the scene) is identical
                    drawn = float(rng.uniform(-amplitude, amplitude))
                    noise = amplitude if JITTER_CONST_MAG else drawn
                    _remove_from(curve, fr)
                    # Hold the sign for JITTER_HOLD frames, then flip
                    if ((fr - violation_frame) // JITTER_HOLD) % 2 == 0:
                        noise = abs(noise)
                    else:
                        noise = -abs(noise)
                    if axis not in JITTER_AXES:
                        noise = 0.0
                    if JITTER_STATIC_BLUR:
                        # frozen base: the object never moves between frames
                        frozen = curve.evaluate(violation_frame)
                        lo, hi = frozen - abs(noise), frozen + abs(noise)
                        if axis == "z":
                            lo, hi = max(JITTER_FLOOR_Z, lo), max(JITTER_FLOOR_Z, hi)
                        # triangle sweep inside the shutter window [fr-0.5, fr+0.5]
                        for sub, v in ((-0.5, hi), (0.0, lo), (0.5, hi)):
                            curve.keyframe_points.insert(fr + sub, v, options={"FAST"})
                        continue
                    val = base_val + noise
                    if axis == "z":
                        val = max(JITTER_FLOOR_Z, val)   # never sink through the floor
                    curve.keyframe_points.insert(fr, val, options={"FAST"})
                for kp in curve.keyframe_points:
                    kp.interpolation = "LINEAR"           # uniform sweep, no bezier easing
                curve.update()

    elif violation == "blink_loc":
        # See the BLINK_LOC_* env block up top. The amplitude draw below is
        # consumed in every mode so all conditions share an identical rng
        # stream and the scenes stay paired.
        _ = float(rng.uniform(0.3, 0.8))                  # parity draw, value unused
        if cx is not None and cy is not None and cz is not None:
            fwd = np.array(cam_lookat, float) - np.array(cam_pos, float)
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
            right /= np.linalg.norm(right)                # world direction of image-right
            frozen = np.array([cx.evaluate(violation_frame),
                               cy.evaluate(violation_frame),
                               cz.evaluate(violation_frame)])
            cam = np.array(cam_pos, float)
            # clamp endpoints to 70% of the horizontal half-width at the target's
            # depth (FOV_x = 2*atan(16/35): focal 35 mm, sensor 32 mm). Big-amp
            # conditions request MORE than the clamp on purpose, so the clamp
            # binds and every scene gets the same FAR-left/FAR-right eccentricity
            # (±0.70) — a small hop reads as jitter, not as two locations.
            depth  = float(np.dot(frozen - cam, fwd))
            half_w = (16.0 / 35.0) * depth
            A_eff  = float(min(BLINK_LOC_AMP, 0.70 * half_w))
            hold   = max(1, BLINK_LOC_HOLD)
            shift  = 0 if BLINK_LOC_ALIGN == "pair" else 1
            # strobe centered on the OPTICAL AXIS, not the frozen position —
            # otherwise the object's own eccentricity biases the left/right
            # labels (a "left" endpoint can land at screen center)
            center = cam + fwd * depth
            center[2] = frozen[2]              # stay on the ground plane

            def ecc(p):
                v = np.array(p, float) - cam
                return float(np.dot(v, right) / ((16.0 / 35.0) * np.dot(v, fwd)))

            def side_of(fr):
                if BLINK_LOC_MODE == "left":  return -1.0
                if BLINK_LOC_MODE == "right": return +1.0
                if BLINK_LOC_MODE == "mid":   return 0.0
                # phase locked to ABSOLUTE frame parity (pairs = (1,2),(3,4),…)
                return 1.0 if ((fr - 1 + shift) // hold) % 2 == 0 else -1.0

            for ax, curve in ((0, cx), (1, cy), (2, cz)):
                _remove_from(curve, violation_frame)
                for fr in range(violation_frame, frame_end + 1):
                    val = float(center[ax] + right[ax] * side_of(fr) * A_eff)
                    curve.keyframe_points.insert(fr, val, options={"FAST"})
                for kp in curve.keyframe_points:
                    kp.interpolation = "CONSTANT"         # instant hop, no inter-frame slide
                curve.update()
            rx, ry, rz = _get_rot_curves(action)
            for curve in (rx, ry, rz):
                if curve is not None:
                    v = curve.evaluate(violation_frame)
                    _remove_from(curve, violation_frame + 1)
                    curve.keyframe_points.insert(frame_end, v, options={"FAST"})
                    curve.update()
            extra.update({
                "blink_loc_mode":          BLINK_LOC_MODE,
                "blink_loc_amp_requested": BLINK_LOC_AMP,
                "blink_loc_amp_eff":       A_eff,
                "blink_loc_hold":          hold,
                "blink_loc_align":         BLINK_LOC_ALIGN,
                "screen_right_world":      [float(v) for v in right],
                # normalized image-x, -1..1, positive = image right (exact,
                # computed from the actual endpoint world positions)
                "target_ecc_center":       ecc(center),
                "target_ecc_endpoints":    [ecc(center - right * A_eff),
                                            ecc(center + right * A_eff)],
            })

    return extra


# ── Main scene generator ─────────────────────────────────────────────────────
def generate_one(rng, out_dir: Path,
                 kubasic_source, gso_source, hdri_source,
                 objects_split="train", backgrounds_split="train",
                 frame_start=1, frame_end=48, frame_rate=12,
                 resolution=384, step_rate=240, spp=DEFAULT_SPP,
                 forced_violation=None):

    print(f"\n===== GENERATING: {out_dir.name} =====")

    num_objects   = rng.choice([2, 2, 3, 3, 3])
    if NUM_OBJECTS_ENV:
        num_objects = int(NUM_OBJECTS_ENV)      # override after the draw, stream stays aligned
    violation     = forced_violation if forced_violation else rng.choice(VIOLATION_TYPES)
    # Violation starts early so it's visible for most of the clip
    v_frame_lo    = frame_start + 5
    v_frame_hi    = frame_start + 20
    violation_frame = int(rng.randint(v_frame_lo, min(v_frame_hi, frame_end - 10)))
    # Object that gets the violation (not the static floor object)
    if NUM_OBJECTS_ENV:
        # Constant-width draw: randint's word consumption depends on the range
        # (a range of 1 consumes zero words), so drawing with the forced count
        # as the bound would desync the stream between clutter levels.
        target_obj_idx = int(rng.randint(0, 1 << 30)) % num_objects
    else:
        target_obj_idx = int(rng.randint(0, num_objects))
    if TARGET_IDX_ENV is not None:
        target_obj_idx = min(int(TARGET_IDX_ENV), num_objects - 1)

    camera_motion = rng.choice(["static", "pan", "zoom_in", "zoom_out", "orbit"])
    if CAMERA_MOTION_ENV:
        camera_motion = CAMERA_MOTION_ENV       # override after the draw, stream stays aligned

    print(f"  objects={num_objects}  violation={violation}  "
          f"vframe={violation_frame}  cam={camera_motion}")

    tmp_scratch = tempfile.mkdtemp(prefix="kb_scratch_")
    FLAGS_like = NS(
        frame_start=frame_start, frame_end=frame_end,
        frame_rate=frame_rate, step_rate=step_rate,
        resolution=resolution,
        job_dir=str(out_dir.parent),
        scratch_dir=tmp_scratch,
        seed=12, logging_level="WARNING",
    )

    tmpReal = tmpImpl = None

    try:
        # ── Shared setup ──────────────────────────────────────────────────
        cleanup_scene()

        # Choose background
        train_bg, test_bg = hdri_source.get_test_split(fraction=0.1)
        bg_pool = train_bg if backgrounds_split == "train" else test_bg
        bright  = [b for b in bg_pool if not any(d in b for d in DARK_BACKGROUNDS)]
        hdri_id = rng.choice(bright or bg_pool)

        # Choose objects
        train_ids, test_ids = gso_source.get_test_split(fraction=0.1)
        asset_pool = train_ids if objects_split == "train" else test_ids
        # When the object count is forced (clutter sweep), always consume the SAME
        # number of rng draws regardless of the level, so object 0..k come out
        # identical at every clutter level and the comparison is paired. Without
        # this, picking 8 asset ids advances the stream 7 draws further than picking
        # 1, and the target lands at a different distance/height/scale.
        draw_n = CLUTTER_DRAW_N if NUM_OBJECTS_ENV else num_objects
        chosen_ids = [rng.choice(asset_pool) for _ in range(draw_n)][:num_objects]

        # Camera geometry (shared between both passes)
        cam_dist   = rng.uniform(12.0, 20.0)
        cam_angle  = rng.uniform(-30, 30) * np.pi / 180
        cam_height = rng.uniform(5.0, 10.0)
        cam_pos    = (cam_dist * np.cos(cam_angle),
                      -cam_dist * np.sin(cam_angle),
                      cam_height)
        cam_lookat = (0.0, 0.0, 2.0)

        # Object initial conditions (shared between both passes)
        init_states = []
        for i in range(draw_n):
            angle    = i * 2 * np.pi / max(num_objects, 1)
            distance = rng.uniform(3.5, 6.5)
            height   = rng.uniform(1.0, 3.5)
            scale    = rng.uniform(10.0, 18.0)
            mass     = rng.uniform(0.5, 1.5)
            speed    = rng.uniform(2.0, 5.0)
            # All objects move roughly toward centre
            to_centre = np.array([-np.cos(angle), -np.sin(angle), 0.0])
            vel       = tuple(to_centre * speed)
            if i >= num_objects:
                continue          # draws already consumed; this object is not placed
            init_states.append({
                "asset_id": chosen_ids[i],
                "position": (distance * np.cos(angle),
                             distance * np.sin(angle),
                             height),
                "quaternion": (1, 0, 0, 0),
                "velocity":   vel,
                "angular_velocity": (0.0, 0.0, 0.0),
                "scale": float(scale),
                "mass":  float(mass),
                "friction":    float(rng.uniform(0.3, 0.5)),
                "restitution": float(rng.uniform(0.2, 0.5)),
            })

        # ── Helper: build + simulate a scene ─────────────────────────────
        def build_scene(tag: str):
            scene, _, _, scratch = kb.setup(FLAGS_like)
            renderer  = Blender(scene, scratch, samples_per_pixel=int(spp))
            enable_gpu_rendering(renderer)
            simulator = PyBullet(scene, scratch)

            bg_tex = hdri_source.create(asset_id=hdri_id)
            scene.metadata["background"] = hdri_id
            renderer._set_ambient_light_hdri(bg_tex.filename)

            dome = kubasic_source.create(
                asset_id="dome", name="dome",
                friction=0.5, restitution=0.2, static=True, background=True)
            scene += dome
            dome_b = dome.linked_objects[renderer]
            dome_b.data.materials[0].node_tree.nodes["Image Texture"].image = \
                bpy.data.images.load(bg_tex.filename)

            scene.camera = kb.PerspectiveCamera(focal_length=35.0, sensor_width=32)
            scene.camera.position = cam_pos
            scene.camera.look_at(cam_lookat)

            objs = []
            for i, st in enumerate(init_states):
                o = gso_source.create(asset_id=st["asset_id"],
                                      name=f"{tag}_obj_{i}")
                o.static      = False
                o.mass        = st["mass"]
                o.friction    = st["friction"]
                o.restitution = st["restitution"]
                o.scale       = st["scale"]
                o.position    = st["position"]
                o.quaternion  = st["quaternion"]
                scene += o
                objs.append(o)

            simulator.run(frame_start=scene.frame_start,
                          frame_end=scene.frame_start)   # initialise physics

            for i, o in enumerate(objs):
                o.velocity          = init_states[i]["velocity"]
                o.angular_velocity  = init_states[i]["angular_velocity"]

            return scene, renderer, simulator, objs

        # ── PASS 1: Real (full physics) ───────────────────────────────────
        print("  [real] building scene...")
        sceneR, rendererR, simulatorR, objsR = build_scene("real")

        simulatorR.run(frame_start=sceneR.frame_start,
                       frame_end=sceneR.frame_end)

        # Camera animation on real pass (capture description for metadata)
        camera_description = animate_camera(sceneR, rendererR, rng,
                                            cam_pos, cam_lookat,
                                            frame_start, frame_end, camera_motion)

        print("  [real] rendering...")
        data_R = rendererR.render()
        tmpReal = Path(tempfile.mkdtemp(prefix="real_"))
        kb.write_image_dict(data_R, tmpReal)
        if SAVE_SEG:
            save_segmentation(data_R, sceneR, objsR, out_dir / "segmentation_real.npz")
        if SAVE_SIGNALS:
            save_signals(data_R, sceneR, objsR, rendererR, str(out_dir / "real"),
                         frame_start, frame_end)

        del rendererR, simulatorR, sceneR
        gc.collect()          # see note at the implausible-pass teardown
        cleanup_scene()

        # ── PASS 2: Implausible (physics + violation) ─────────────────────
        print(f"  [implausible] building scene (violation={violation})...")
        SPAWNED_ASSETS.clear()
        sceneI, rendererI, simulatorI, objsI = build_scene("impl")

        if violation in ("multiply", "spawn", "phase_through", "substitute", "exchange"):
            # ── Two-phase simulation ──────────────────────────────────────
            # Phase 1: normal physics up to violation_frame
            print(f"  [implausible] phase 1: simulating frames {frame_start}–{violation_frame}")
            simulatorI.run(frame_start=sceneI.frame_start,
                           frame_end=violation_frame)

            violation_meta = {}

            if violation == "phase_through":
                # Find which other object the target is closest to right now
                target_pb = objsI[target_obj_idx].linked_objects[simulatorI]
                best_dist = float("inf")
                victim_idx = None
                for i, obj in enumerate(objsI):
                    if i == target_obj_idx:
                        continue
                    other_pb = obj.linked_objects[simulatorI]
                    t_pos = pb.getBasePositionAndOrientation(target_pb)[0]
                    o_pos = pb.getBasePositionAndOrientation(other_pb)[0]
                    d = sum((a - b)**2 for a, b in zip(t_pos, o_pos)) ** 0.5
                    if d < best_dist:
                        best_dist = d
                        victim_idx = i

                if victim_idx is not None:
                    victim_pb = objsI[victim_idx].linked_objects[simulatorI]
                    # Disable collision between target and victim only
                    pb.setCollisionFilterPair(target_pb, victim_pb, -1, -1, 0)
                    violation_meta["victim_idx"] = int(victim_idx)
                    violation_meta["closest_dist_at_violation"] = float(best_dist)
                    print(f"  [implausible] disabled collision: target↔obj {victim_idx} (dist={best_dist:.2f})")

            elif violation in ("substitute", "exchange"):
                # Identity violations: the object(s) are REPLACED by different
                # assets that inherit position + velocity, so motion continues
                # across the swap (this is what separates substitute from
                # spawn+disappear, and exchange from anything else).
                # Added here, between simulation phases, because assets must be
                # registered while the PyBullet client is live.
                def _diag(o):
                    lo, hi = np.array(o.bounds[0], float), np.array(o.bounds[1], float)
                    return float(np.linalg.norm(hi - lo))

                def _sc(o):
                    v = getattr(o, "scale", 1.0)
                    return float(v[0] if hasattr(v, "__len__") else v)

                def _replace(idx, new_asset_id, tag):
                    """hide objsI[idx] from violation_frame; add new_asset_id at its
                    current pose/velocity, sized to match. Returns scale ratio."""
                    # `sceneI += new` is an augmented assignment: without this the
                    # name becomes local to this closure -> UnboundLocalError
                    nonlocal sceneI
                    old = objsI[idx]
                    old_pb = old.linked_objects[simulatorI]
                    pos, orn = pb.getBasePositionAndOrientation(old_pb)
                    vel, ang = pb.getBaseVelocity(old_pb)
                    new = gso_source.create(asset_id=new_asset_id, name=f"{tag}_{idx}")
                    ratio = None
                    try:
                        ratio = _diag(old) / max(_diag(new), 1e-6)
                        new.scale = _sc(old) * ratio
                    except Exception:
                        new.scale = _sc(old)
                    new.position = pos
                    new.quaternion = (orn[3], orn[0], orn[1], orn[2])
                    new.mass = init_states[idx]["mass"]
                    new.friction = init_states[idx]["friction"]
                    new.restitution = init_states[idx]["restitution"]
                    new.static = False
                    sceneI += new
                    SPAWNED_ASSETS.append(new)
                    new.velocity = vel
                    new.angular_velocity = ang
                    nb = new.linked_objects[rendererI]
                    ob = old.linked_objects[rendererI]
                    for fr, hide_new in ((violation_frame - 1, True), (violation_frame, False)):
                        nb.hide_render = nb.hide_viewport = hide_new
                        nb.keyframe_insert(data_path="hide_render", frame=fr)
                        nb.keyframe_insert(data_path="hide_viewport", frame=fr)
                        ob.hide_render = ob.hide_viewport = (not hide_new)
                        ob.keyframe_insert(data_path="hide_render", frame=fr)
                        ob.keyframe_insert(data_path="hide_viewport", frame=fr)
                    return None if ratio is None else round(float(ratio), 3)

                tgt_asset = str(objsI[target_obj_idx].asset_id)
                if violation == "substitute":
                    aid = str(rng.choice(asset_pool))
                    for _ in range(12):
                        if aid != tgt_asset:
                            break
                        aid = str(rng.choice(asset_pool))
                    violation_meta["substitute_scale_ratio"] = _replace(
                        target_obj_idx, aid, "substitute")
                    violation_meta["substitute_asset"] = aid
                    violation_meta["substitute_from_asset"] = tgt_asset
                    violation_meta["substitute_frame"] = int(violation_frame)
                else:
                    # partner = other object closest in apparent size, so the trade
                    # reads as an identity swap and not as a resize of either
                    others = [(j, o) for j, o in enumerate(objsI)
                              if j != target_obj_idx and str(o.asset_id) != tgt_asset]
                    if not others:
                        print("  WARNING: no partner for exchange")
                    else:
                        try:
                            d0 = _diag(objsI[target_obj_idx]) * _sc(objsI[target_obj_idx])
                            others.sort(key=lambda jo: abs(_diag(jo[1]) * _sc(jo[1]) - d0))
                        except Exception:
                            pass
                        pj = others[0][0]
                        p_asset = str(objsI[pj].asset_id)
                        r_a = _replace(target_obj_idx, p_asset, "exchange_a")
                        r_b = _replace(pj, tgt_asset, "exchange_b")
                        violation_meta["exchange_partner_idx"] = int(pj)
                        violation_meta["exchange_assets"] = [tgt_asset, p_asset]
                        violation_meta["exchange_scale_ratios"] = [r_a, r_b]
                        violation_meta["exchange_frame"] = int(violation_frame)

            elif violation == "multiply":
                n_copies = int(rng.randint(1, 5))
                violation_meta["n_copies"] = n_copies
                copy_positions = []

                target_pb = objsI[target_obj_idx].linked_objects[simulatorI]
                t_pos, t_orn = pb.getBasePositionAndOrientation(target_pb)
                t_vel, t_ang = pb.getBaseVelocity(target_pb)

                for k in range(n_copies):
                    spread = rng.uniform(0.8, 2.5, size=2)
                    sign = rng.choice([-1, 1], size=2)
                    pos = (t_pos[0] + sign[0] * spread[0],
                           t_pos[1] + sign[1] * spread[1],
                           t_pos[2])
                    copy_positions.append([float(pos[0]), float(pos[1]), float(pos[2])])

                    copy_obj = gso_source.create(
                        asset_id=objsI[target_obj_idx].asset_id,
                        name=f"multiply_copy_{k}")
                    copy_obj.scale    = objsI[target_obj_idx].scale
                    copy_obj.position = pos
                    copy_obj.mass     = init_states[target_obj_idx]["mass"]
                    copy_obj.friction = init_states[target_obj_idx]["friction"]
                    copy_obj.restitution = init_states[target_obj_idx]["restitution"]
                    copy_obj.static   = False
                    sceneI += copy_obj
                    SPAWNED_ASSETS.append(copy_obj)

                    # Set velocity similar to target + small kick
                    kick = (float(sign[0] * rng.uniform(0.5, 2.0)),
                            float(sign[1] * rng.uniform(0.5, 2.0)),
                            float(t_vel[2]))
                    copy_obj.velocity = (t_vel[0] + kick[0],
                                         t_vel[1] + kick[1],
                                         kick[2])

                    # Hide before violation_frame in Blender
                    b_copy = copy_obj.linked_objects[rendererI]
                    b_copy.hide_render = True
                    b_copy.hide_viewport = True
                    b_copy.keyframe_insert(data_path="hide_render",   frame=violation_frame - 1)
                    b_copy.keyframe_insert(data_path="hide_viewport", frame=violation_frame - 1)
                    b_copy.hide_render = False
                    b_copy.hide_viewport = False
                    b_copy.keyframe_insert(data_path="hide_render",   frame=violation_frame)
                    b_copy.keyframe_insert(data_path="hide_viewport", frame=violation_frame)

                violation_meta["copy_positions"] = copy_positions

            elif violation == "spawn":
                candidates = [a for a in asset_pool if a != objsI[target_obj_idx].asset_id]
                asset_id = rng.choice(candidates if candidates else asset_pool)
                spawn_pos = (float(rng.uniform(-4.0, 4.0)),
                             float(rng.uniform(-4.0, 4.0)),
                             float(rng.uniform(3.0, 7.0)))

                spawn_obj = gso_source.create(asset_id=asset_id, name="spawn_obj")
                spawn_obj.scale       = float(rng.uniform(12.0, 18.0))
                spawn_obj.position    = spawn_pos
                spawn_obj.mass        = float(rng.uniform(0.5, 1.5))
                spawn_obj.friction    = 0.4
                spawn_obj.restitution = 0.3
                spawn_obj.static      = False
                spawn_obj.velocity    = (float(rng.uniform(-1.0, 1.0)),
                                         float(rng.uniform(-1.0, 1.0)),
                                         0.0)
                sceneI += spawn_obj
                SPAWNED_ASSETS.append(spawn_obj)   # else it maps to background in seg

                # Hide before violation_frame in Blender
                b_spawn = spawn_obj.linked_objects[rendererI]
                b_spawn.hide_render = True
                b_spawn.hide_viewport = True
                b_spawn.keyframe_insert(data_path="hide_render",   frame=violation_frame - 1)
                b_spawn.keyframe_insert(data_path="hide_viewport", frame=violation_frame - 1)
                b_spawn.hide_render = False
                b_spawn.hide_viewport = False
                b_spawn.keyframe_insert(data_path="hide_render",   frame=violation_frame)
                b_spawn.keyframe_insert(data_path="hide_viewport", frame=violation_frame)

                violation_meta["spawn_asset"]    = str(asset_id)
                violation_meta["spawn_position"] = list(spawn_pos)

            # Phase 2: continue simulation with modified physics
            print(f"  [implausible] phase 2: simulating frames {violation_frame}–{frame_end}")
            simulatorI.run(frame_start=violation_frame,
                           frame_end=sceneI.frame_end)

        elif violation == "disappear":
            # Full simulation first, then hide the object
            simulatorI.run(frame_start=sceneI.frame_start,
                           frame_end=sceneI.frame_end)
            target_blender = objsI[target_obj_idx].linked_objects[rendererI]
            violation_meta = apply_spawn_violation(
                sceneI, rendererI, gso_source, asset_pool,
                violation, objsI[target_obj_idx], target_blender,
                violation_frame, frame_start, frame_end, rng,
                all_objs=objsI, target_idx=target_obj_idx,
                cam_pos=cam_pos, cam_lookat=cam_lookat)

        else:
            # All other violations: full simulation, then fcurve manipulation
            simulatorI.run(frame_start=sceneI.frame_start,
                           frame_end=sceneI.frame_end)
            target_blender = objsI[target_obj_idx].linked_objects[rendererI]
            # other objects' positions at the violation frame, so a teleport
            # destination can avoid landing inside/behind another object
            other_pos = []
            for j, ob in enumerate(objsI):
                if j == target_obj_idx:
                    continue
                b = ob.linked_objects[rendererI]
                ac = b.animation_data.action if b.animation_data else None
                if ac is None:
                    continue
                ox, oy, oz = _get_loc_curves(ac)
                if ox is None:
                    continue
                other_pos.append((ox.evaluate(violation_frame),
                                  oy.evaluate(violation_frame),
                                  oz.evaluate(violation_frame)))
            violation_meta = apply_violation_keyframes(
                target_blender, violation,
                violation_frame, frame_start, frame_end, rng,
                cam_pos=cam_pos, cam_lookat=cam_lookat,
                other_positions=other_pos)
            # N_VIOLATED>1: give the SAME violation to additional objects so a
            # scene holds several simultaneous implausibilities (used by the
            # progressive-clutter probe, where the question becomes whether ANY
            # of them is found as the scene fills up).
            if N_VIOLATED > 1:
                extra_targets = [j for j in range(len(objsI)) if j != target_obj_idx
                                 ][:max(0, N_VIOLATED - 1)]
                for j in extra_targets:
                    apply_violation_keyframes(
                        objsI[j].linked_objects[rendererI], violation,
                        violation_frame, frame_start, frame_end, rng,
                        cam_pos=cam_pos, cam_lookat=cam_lookat,
                        other_positions=other_pos)
                violation_meta["n_violated"] = 1 + len(extra_targets)
                violation_meta["violated_obj_idxs"] = [int(target_obj_idx)] + [
                    int(j) for j in extra_targets]

        # Same camera motion as real pass (identical viewpoint for fair comparison)
        # rng state is the same so dx/dy/sweep will match — description is identical
        animate_camera(sceneI, rendererI, rng,
                       cam_pos, cam_lookat,
                       frame_start, frame_end, camera_motion)

        print("  [implausible] rendering...")
        data_I = rendererI.render()
        tmpImpl = Path(tempfile.mkdtemp(prefix="impl_"))
        kb.write_image_dict(data_I, tmpImpl)
        if SAVE_SEG:
            save_segmentation(data_I, sceneI, objsI + list(SPAWNED_ASSETS),
                              out_dir / "segmentation_implausible.npz")
            _roles = seg_id_roles(len(objsI), target_obj_idx, SPAWNED_ASSETS,
                                  violation, violation_meta)
            _repl = _roles.get("substitute_after") or _roles.get("exchange_after") or []
            violation_meta.update(target_visibility(
                out_dir / "segmentation_implausible.npz", target_obj_idx,
                violation_frame, frame_start, frame_end, replacement_ids=_repl))
            violation_meta.update(target_descriptor(
                out_dir / "segmentation_implausible.npz", data_I.get("rgba"),
                target_obj_idx, violation_frame, frame_start))
            if SAVE_SIGNALS:
                save_signals(data_I, sceneI, objsI + list(SPAWNED_ASSETS), rendererI,
                             str(out_dir / "impl"), frame_start, frame_end)
            violation_meta["seg_id_roles"] = _roles

        # Drop references to assets created during the violation BEFORE tearing the
        # scene down. Their `linked_objects` map holds the PyBullet view, so keeping
        # them in a module-level list pins the simulator, leaking one physics
        # connection per scene until pybullet refuses ("Not connected to physics
        # server" — appeared only after several scenes, and sooner for `exchange`,
        # which adds two assets per scene, than for `substitute`, which adds one).
        SPAWNED_ASSETS.clear()

        del rendererI, simulatorI, sceneI
        gc.collect()          # run PyBullet.__del__ NOW, not mid-next-scene
        cleanup_scene()

        # ── Encode videos ─────────────────────────────────────────────────
        fps = int(frame_rate)
        encode_sequence(str(tmpReal / "rgba_*.png"),
                        out_dir / "rgb_real.mp4", fps)
        encode_sequence(str(tmpImpl / "rgba_*.png"),
                        out_dir / "rgb_implausible.mp4", fps)

        # Depth maps (Kubric writes 32-bit float TIFFs — normalize to 8-bit for video)
        encode_depth(str(tmpReal / "depth_*.tiff"),
                     out_dir / "depth_real.mp4", fps)
        encode_depth(str(tmpImpl / "depth_*.tiff"),
                     out_dir / "depth_implausible.mp4", fps)

        # ── Metadata ──────────────────────────────────────────────────────
        target_st = init_states[target_obj_idx]
        meta = {
            "num_objects":      int(num_objects),
            "violation":        str(violation),
            "violation_frame":  int(violation_frame),
            "violation_time_s": float(violation_frame / fps),
            "target_obj_idx":   int(target_obj_idx),
            "camera_motion":      str(camera_motion),
            "camera_description": camera_description,
            "background":       str(hdri_id),
            "fps":              int(fps),
            "resolution":       int(resolution),
            "violation_params": violation_meta,
            # Per-object details for VLM QA generation
            "objects": [
                {
                    "idx":      i,
                    "asset_id": str(st["asset_id"]),
                    "scale":    float(st["scale"]),
                    "position": [float(v) for v in st["position"]],
                    "mass":     float(st["mass"]),
                    "is_violation_target": (i == target_obj_idx),
                }
                for i, st in enumerate(init_states)
            ],
            # Human-readable violation description for VLM prompt
            "violation_description": {
                "float":        f"the target object begins floating upward with no upward force at {float(violation_frame/fps):.1f}s, violating gravity",
                "resize":       (
                    f"the target object spontaneously {'grows larger' if violation_meta.get('resize_direction') == 'grow' else 'shrinks smaller'} "
                    f"from {float(violation_frame/fps):.1f}s onward "
                    f"(scale factor {float(violation_meta.get('scale_factor', 0.0)):.2f}×), "
                    f"violating conservation of mass"
                ),
                "color_change": f"the target object abruptly changes colour at {float(violation_frame/fps):.1f}s with no physical cause",
                "wrong_direction":      f"after a collision the target object bounces in the wrong direction (rotated ~{float(violation_meta.get('rotation_angle_rad', 0))*180/3.14159:.0f}° from correct), violating conservation of momentum",
                "multiply":     f"the target object spontaneously duplicates into {violation_meta.get('n_copies', 0)+1} copies at {float(violation_frame/fps):.1f}s, violating conservation of mass",
                "spawn":        f"a completely new object appears from nothing at {float(violation_frame/fps):.1f}s with no prior existence, violating conservation of mass",
                "phase_through": f"the target object passes through another solid object at {float(violation_frame/fps):.1f}s instead of colliding, violating the impenetrability of matter",
                "disappear":    f"the target object suddenly vanishes at {float(violation_frame/fps):.1f}s with no explanation, violating conservation of mass/energy",
                "teleport":     f"the target object instantly teleports to a completely different location at {float(violation_frame/fps):.1f}s with no traversal, violating spatial continuity",
                "jitter":       f"the target object starts vibrating violently in place from {float(violation_frame/fps):.1f}s onward with no external force, violating Newton's first law",
                "substitute":   f"the target object is abruptly replaced by a completely different object at {float(violation_frame/fps):.1f}s while continuing along the same trajectory, violating the persistence of object identity",
                "exchange":     f"two objects abruptly trade appearances at {float(violation_frame/fps):.1f}s — each stays in place and keeps moving as before, but they swap identities, violating the persistence of object identity",
                "blink_loc":    f"localization probe (not a physics stimulus): from {float(violation_frame/fps):.1f}s the target freezes and its position strobes between two horizontal offsets along the camera's screen-right axis (see blink_loc_* violation_params)",
            }[violation],
        }
        with open(out_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        print(f"  ✓ done  violation={violation}  cam={camera_motion}")

    finally:
        for p in (tmpReal, tmpImpl):
            if p and p.exists():
                shutil.rmtree(p, ignore_errors=True)
        if os.path.isdir(tmp_scratch):
            shutil.rmtree(tmp_scratch, ignore_errors=True)
        cleanup_scene()
        gc.collect()


# ── Post-generation summary ──────────────────────────────────────────────────
def print_summary(root: Path):
    scenes = sorted(root.glob("*/metadata.json"))
    print(f"\n===== GENERATION SUMMARY =====")
    print(f"Scenes: {len(scenes)}")
    violations = {}
    for mf in scenes:
        with open(mf) as f:
            m = json.load(f)
        v = m.get("violation", "?")
        violations[v] = violations.get(v, 0) + 1
    for v, count in sorted(violations.items()):
        print(f"  {v:15s}: {count}")
    print(f"\nNext step: run generate_kubric_qa.py to generate QA pairs via Gemini.")


# ── Entry point ──────────────────────────────────────────────────────────────
def main():
    parser = kb.ArgumentParser()
    parser.add_argument("--objects_split",     choices=["train", "test"], default="train")
    parser.add_argument("--backgrounds_split", choices=["train", "test"], default="train")
    parser.add_argument("--kubasic_assets",    default="gs://kubric-public/assets/KuBasic/KuBasic.json")
    parser.add_argument("--gso_assets",        default="gs://kubric-public/assets/GSO/GSO.json")
    parser.add_argument("--hdri_assets",       default="gs://kubric-public/assets/HDRI_haven/HDRI_haven.json")
    parser.add_argument("--out_prefix",        default="plausibility_v1")
    parser.add_argument("--num_scenes",        type=int, default=200)
    parser.add_argument("--start_index",       type=int, default=0)
    parser.add_argument("--violation_type",    default=None,
                        choices=VIOLATION_TYPES + ["blink_loc"],   # blink_loc: probe only, never drawn randomly
                        help="Force a specific violation type (default: random)")
    parser.add_argument("--combine_json",      action="store_true",
                        help="Print generation summary (QA generation is separate)")
    parser.add_argument("--fast",              action="store_true")
    parser.set_defaults(frame_start=1, frame_end=48,
                        frame_rate=12, resolution=384, step_rate=240)

    FLAGS = parser.parse_args()
    spp = 16 if FLAGS.fast else DEFAULT_SPP
    if SPP_ENV:
        spp = int(SPP_ENV)      # mask-harvest re-renders use SPP=4: geometry (and
        # therefore segmentation) is spp-independent, only RGB noise changes
    if FLAGS.fast:
        FLAGS.frame_end  = 24
        FLAGS.frame_rate = 8

    print("[MAIN] Loading assets...")
    kubasic_source = kb.AssetSource.from_manifest(FLAGS.kubasic_assets)
    gso_source     = kb.AssetSource.from_manifest(FLAGS.gso_assets)
    hdri_source    = kb.AssetSource.from_manifest(FLAGS.hdri_assets)

    _, _, output_dir, _ = kb.setup(FLAGS)
    # If a specific violation is forced, put scenes in a subdirectory for that type
    out_prefix = f"{FLAGS.out_prefix}/{FLAGS.violation_type}" if FLAGS.violation_type else FLAGS.out_prefix
    root = output_dir / out_prefix
    root.mkdir(parents=True, exist_ok=True)

    ok = fail = 0
    for i in range(FLAGS.start_index,
                   FLAGS.start_index + FLAGS.num_scenes):
        out_dir = root / f"{i:05d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Skip if already done
        if (out_dir / "metadata.json").exists() and \
           (out_dir / "rgb_real.mp4").exists() and \
           (out_dir / "rgb_implausible.mp4").exists():
            print(f"[{i:05d}] already done, skipping")
            ok += 1
            continue

        # Seed depends on BOTH scene index AND violation type so each category
        # gets completely different scenes (objects, positions, cameras)
        vtype_hash = hash(FLAGS.violation_type or "random") & 0xFFFFFFFF
        local_rng = np.random.RandomState((i + 9999 + vtype_hash) % (2**31))
        print(f"\n[{i:05d}/{FLAGS.start_index + FLAGS.num_scenes - 1:05d}]")
        try:
            generate_one(
                local_rng, out_dir,
                kubasic_source, gso_source, hdri_source,
                objects_split=FLAGS.objects_split,
                backgrounds_split=FLAGS.backgrounds_split,
                frame_start=FLAGS.frame_start,
                frame_end=FLAGS.frame_end,
                frame_rate=FLAGS.frame_rate,
                resolution=FLAGS.resolution,
                step_rate=FLAGS.step_rate,
                spp=spp,
                forced_violation=FLAGS.violation_type,
            )
            ok += 1
        except Exception as e:
            import traceback
            print(f"[{i:05d}] ERROR: {e}")
            traceback.print_exc()
            fail += 1
            cleanup_scene()
            gc.collect()

    print(f"\n===== DONE: {ok} ok, {fail} failed =====")

    if FLAGS.combine_json:
        print_summary(root)


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    main()
