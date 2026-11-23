"""Checks a rendered scene against its own metadata. Every check fails closed: a value that
cannot be measured rejects the scene.

    check_video_and_masks   frame count, size and dtype of video and masks agree
    check_time_axis         mask centroids follow the logged trajectory at offset 0, and
                            fit worse at offsets +-1, +-2 frames (catches a shifted axis)
    check_contacts          the two masks touch at each logged collision used by a question
    check_visibility        every object a question or count depends on is visible
"""
import numpy as np

import common as C

ALIGN_OFFSETS = (-2, -1, 0, 1, 2)


def read_video_meta(path):
    """(decoded frame count, height, width, fps) via ffprobe -count_frames, so the check
    needs no cv2 and runs under Blender's bundled python."""
    import subprocess
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                          "-show_entries", "stream=nb_read_frames,width,height,r_frame_rate",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    import json
    st = json.loads(out)["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    return int(st["nb_read_frames"]), int(st["height"]), int(st["width"]), float(num) / float(den)


def check_video_and_masks(mp4, seg):
    n, h, w, fps = read_video_meta(mp4)
    if n != C.NFRAMES or (h, w) != (C.RES_Y, C.RES_X):
        return f"video has {n} frames of {w}x{h}, expected {C.NFRAMES} of {C.RES_X}x{C.RES_Y}"
    if abs(fps - C.FPS) > 0.01:
        return f"video fps {fps} != {C.FPS}"
    if seg.shape != (C.NFRAMES, C.RES_Y, C.RES_X) or seg.dtype != np.uint8:
        return f"masks {seg.shape} {seg.dtype}, expected ({C.NFRAMES},{C.RES_Y},{C.RES_X}) uint8"
    return None


def centroids(seg, ids, ring_px=3):
    """[F, N, 2] (x, y) mask centroids, NaN where not visible or where the mask touches the
    mask of another id in `ids` within ring_px (two moving objects in contact partly hide
    each other, which drags the centroid off the true centre); and [F, N] visible areas.
    Static parts (shelf, buckets) are not in `ids` and do not count as occluders: they hide
    a ball the same way on every frame, which shifts all offsets alike."""
    idset = np.zeros(256, bool)
    idset[list(ids)] = True
    F = seg.shape[0]
    out = np.full((F, len(ids), 2), np.nan)
    area = np.zeros((F, len(ids)), int)
    for f in range(F):
        s = seg[f]
        for k, i in enumerate(ids):
            ys, xs = np.nonzero(s == i)
            area[f, k] = len(ys)
            if len(ys) < C.MIN_VISIBLE_PX:
                continue
            y0, y1 = max(0, ys.min() - ring_px), ys.max() + ring_px + 1
            x0, x1 = max(0, xs.min() - ring_px), xs.max() + ring_px + 1
            win = s[y0:y1, x0:x1]
            m = win == i
            grown = m.copy()
            for dy in range(-ring_px, ring_px + 1):
                for dx in range(-ring_px, ring_px + 1):
                    grown |= np.roll(np.roll(m, dy, 0), dx, 1)
            ring = grown & ~m
            other = win[ring]
            if (idset[other] & (other != i)).any():
                continue
            out[f, k] = (xs.mean(), ys.mean())
    return out, area


def check_time_axis(cent, area, proj, names, min_step_px=2.0, margin_px=0.75):
    """Masks must follow the logged trajectory at offset 0, not at +-1 or +-2 frames.

    Only frames where the object moves >= min_step_px per frame on screen have power to
    tell offsets apart (a near-still object fits every offset equally), and frames where
    it is partly hidden (area < 70% of its median) are skipped since occlusion drags the
    centroid. Fails if, summed over all tested objects, any offset beats 0, or if any one
    object fits a shifted axis better by more than margin_px.
    """
    F, N, _ = cent.shape
    total = {off: [] for off in ALIGN_OFFSETS}
    tested = 0
    for k in range(N):
        p = proj[:, k]
        if np.isnan(p).any():
            continue
        step = np.zeros(F)
        step[1:-1] = np.linalg.norm(p[2:] - p[:-2], axis=1) / 2
        a = area[:, k]
        med = np.median(a[a > 0]) if (a > 0).any() else 0
        good = (a >= 0.7 * med) & ~np.isnan(cent[:, k, 0]) & (step >= min_step_px)
        fs = [f for f in range(2, F - 2) if good[f]]
        if not fs:
            continue
        errs = {off: [float(np.linalg.norm(cent[f, k] - p[f + off])) for f in fs] for off in ALIGN_OFFSETS}
        m = {off: float(np.mean(v)) for off, v in errs.items()}
        better = min((m[o], o) for o in ALIGN_OFFSETS if o != 0)
        # per object only with enough frames to judge; short tracks (a ball's 2-4 frames of
        # fall) still count toward the scene-wide test below
        if len(fs) >= 4 and better[0] < m[0] - margin_px:
            return f"{names[k]}: masks fit the trajectory best at offset {better[1]:+d} frames ({m})"
        for off in ALIGN_OFFSETS:
            total[off] += errs[off]
        tested += 1
    if sum(len(v) for v in total.values()) < 5 * 8:
        return "fewer than 8 frames anywhere in the clip with an object moving fast enough to test time alignment"
    agg = {off: float(np.mean(v)) for off, v in total.items()}
    if min(agg, key=agg.get) != 0:
        return f"summed over {tested} objects the masks fit offset {min(agg, key=agg.get):+d} best ({agg})"
    if agg[0] > 6.0:
        return f"centroid error at offset 0 is {agg[0]:.1f} px"
    return None


def check_contacts(seg, pairs, diam_px):
    """pairs = [(frame, id_a, id_b, label)]. Masks must touch within tolerance on the
    collision frame or a neighbour (the contact falls between two rendered frames)."""
    for f, a, b, lab in pairs:
        gaps = []
        for ff in (f - 1, f, f + 1):
            if 0 <= ff < seg.shape[0]:
                g = C.mask_gap_px(seg[ff], a, b)
                if g is not None:
                    gaps.append(g)
        if not gaps:
            return f"collision {lab} at frame {f}: a mask is empty on every nearby frame"
        tol = C.touch_tolerance_px(diam_px.get(a, 0), diam_px.get(b, 0))
        if min(gaps) > tol:
            return f"collision {lab} at frame {f}: masks {min(gaps):.1f} px apart (tolerance {tol:.1f})"
    return None


def object_pixel_stats(area, ids):
    """Per id: frames visible, median visible area, equivalent diameter."""
    out = {}
    for k, i in enumerate(ids):
        a = area[:, k]
        vis = a >= C.MIN_VISIBLE_PX
        med = float(np.median(a[vis])) if vis.any() else 0.0
        out[i] = {"frames_visible": int(vis.sum()), "median_area_px": round(med, 1),
                  "diam_px": round(C.equiv_diam_px(med), 1)}
    return out
