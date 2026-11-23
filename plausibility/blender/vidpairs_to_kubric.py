"""Present vidpairs pools in the layout the Gemini captioner and the trainers expect.

generate_kubric_qa.py wants, per scene directory:
    metadata.json  with a "violation" key
    rgb_real.mp4
    rgb_implausible.mp4
vidpairs writes instead:
    <cat>_<split>/plaus/<cat>_<seed>/video.mp4  + segmentation.npz + meta.json
    <cat>_<split>/impl/<cat>_<seed>/video.mp4   + segmentation.npz + meta.json

So this builds  out/vidpairs_v1/<category>/<NNNNN>/  with the expected names, matching the
Kubric convention where the directory under the root IS the violation type -- which is what
caption_v2.sbatch means by $SRC/$TYPE.

SYMLINKS, not copies. These pools are tens of GB and nothing downstream writes to them.

CAPS AT THE TARGET. Shatter has 361 train pairs against a target of 240, ramp 298 -- and
captioning is 2 Gemini calls per pair against a daily-capped free-tier worker. Captioning
the surplus would spend ~470 calls on pairs that will not be used. Selection is by sorted
seed so it is deterministic and re-runnable.

Mirror is self-paired: one directory holding video_a (plausible) and video_b (implausible),
so it has no impl/plaus split to intersect. Handled separately rather than skipped, which is
what an earlier census did by accident.
"""
import argparse
import glob
import json
import os

R = os.path.expanduser("~/vidpairs/out")

# The violation, in the register the Kubric captions use: what a viewer sees go wrong.
# These are fed verbatim into the Gemini prompt, so they describe the IMPLAUSIBLE branch.
DESCRIPTIONS = {
    "ramp": ("the ball returns to the same height on every swing instead of losing energy "
             "to rolling and drag, so it gains energy from nowhere"),
    "mirror": ("the mirror does not reflect the moving object in front of it, so the "
               "reflection disagrees with the scene it should be showing"),
    "ttstretch": ("while the front of the object is turned away its proportions change "
                  "along the camera-depth axis, so a full turn brings back the same face "
                  "at a different thickness"),
    "turntable": ("a full 360 degree turn brings back a different face than the one that "
                  "started facing the camera, so the object changed while out of sight"),
    "cloth": ("the sheet settles into the shape of an object that is not underneath it, "
              "draping over empty space"),
    "shatter": ("the pieces do not account for the object that broke, so matter is not "
                "conserved through the fracture"),
    "box": ("the objects revealed when the box lifts are not the ones it covered, having "
            "changed while hidden"),
    "slot": ("the object passes through an opening its cross-section cannot fit, moving "
             "through solid matter"),
    "brick": ("a structure that should have toppled under an off-centre load stays "
              "standing, or a stable one collapses with nothing acting on it"),
}

# Basic colour vocabulary for describing an RGB triple to a captioner. Approximate on
# purpose: "yellow" is what a reader sees, and an exact triple in prose is unreadable.
_COLOUR_WORDS = (
    ((0.90, 0.20, 0.20), "red"), ((0.85, 0.45, 0.10), "orange"),
    ((0.93, 0.80, 0.15), "yellow"), ((0.30, 0.65, 0.25), "green"),
    ((0.15, 0.35, 0.75), "blue"), ((0.55, 0.20, 0.65), "purple"),
    ((0.90, 0.55, 0.70), "pink"), ((0.45, 0.30, 0.15), "brown"),
    ((0.95, 0.95, 0.95), "white"), ((0.10, 0.10, 0.10), "black"),
    ((0.55, 0.55, 0.55), "grey"), ((0.20, 0.70, 0.70), "teal"),
)


def _colour_word(rgb):
    if not rgb or len(rgb) < 3:
        return None
    best, bd = None, 1e9
    for ref, name in _COLOUR_WORDS:
        d = sum((a - b) ** 2 for a, b in zip(ref, rgb[:3]))
        if d < bd:
            best, bd = name, d
    return best


def _turntable_description(vm):
    """Name the feature that actually changed, and rule out the two-tone red herring."""
    cm = (vm or {}).get("change_mode")
    d = (vm or {}).get("change_detail") or {}
    frm, to = d.get("from"), d.get("to")
    objs = (vm or {}).get("objects") or [{}]
    o = objs[0] if objs else {}
    pat = o.get("pattern") or "patterned"
    # Stated in every variant: the object is two-tone BY DESIGN, and that is not the
    # violation. Without this the captioner reports the front/back difference as the
    # anomaly, because it is the most obvious difference in the frames.
    caveat = (" The object's two sides are deliberately different colours and its front "
              "and back look different by design -- that is normal and is NOT the "
              "violation.")
    if cm == "colour":
        a, b = _colour_word(frm), _colour_word(to)
        if a and b:
            return (f"while the front of the object is turned away from the camera its base "
                    f"colour changes from {a} to {b}, so a full 360 degree turn brings the "
                    f"same face back looking different." + caveat)
    elif cm == "pattern_colour":
        a, b = _colour_word(frm), _colour_word(to)
        if a and b:
            return (f"while the front of the object is turned away from the camera the "
                    f"{pat} pattern on it changes colour from {a} to {b}. The underlying "
                    f"face colour does not change -- only the pattern does." + caveat)
    elif cm == "stretch":
        d2 = d or {}
        f = d2.get("factor")
        if f:
            way = "deeper (further from front to back)" if float(f) > 1 else \
                  "shallower (flatter from front to back)"
            pct = abs(1.0 - float(f)) * 100.0
            return (f"while the front of the object is turned away from the camera its "
                    f"PROPORTIONS change: it becomes {way}, by roughly {pct:.0f} percent. "
                    f"Its colour and its pattern are completely unchanged -- this is a "
                    f"change of SHAPE, not of appearance. The depth axis is the only one "
                    f"affected, so the object is not taller, shorter, wider or narrower; "
                    f"it is the same object at a different front-to-back thickness." +
                    caveat)
    elif cm == "pattern_type":
        if frm and to:
            return (f"while the front of the object is turned away from the camera the "
                    f"pattern on it changes from {frm} to {to}. The colours do not change "
                    f"-- only the pattern shape does." + caveat)
    return (DESCRIPTIONS["turntable"] + caveat)


def _box_description(vm):
    """Name which of the three changes this scene actually shows."""
    cm = (vm or {}).get("change_mode")
    d = (vm or {}).get("change_detail") or {}
    base = ("a box is lowered over the objects, hiding them completely, and lifted again. "
            "While they are hidden, ")
    tail = (" Nothing else about the scene changes, and the change is never visible "
            "happening -- only its result when the box lifts.")
    if cm == "order":
        return (base + "two of the objects swap places, so they come back in a different "
                "arrangement from the one that went under." + tail)
    if cm == "colour":
        a, b = _colour_word(d.get("from")), _colour_word(d.get("to"))
        if a and b:
            return (base + f"one object changes colour from {a} to {b}. Its shape, size and "
                    f"position are unchanged -- only its colour differs." + tail)
        return base + "one object changes colour." + tail
    if cm == "size":
        f, t = d.get("from"), d.get("to")
        if f and t:
            return (base + f"one object changes size, from scale {f} to {t}. Its colour and "
                    f"position are unchanged -- only its size differs." + tail)
        return base + "one object changes size." + tail
    return DESCRIPTIONS["brick"] if False else (
        base + "one of them is altered." + tail)


def _brick_description(vm):
    """Name which of the brick scenarios this scene is, rather than offering a menu."""
    st = (vm or {}).get("structure", "tee")
    placement = (vm or {}).get("placement") or "structure"
    shape = {"tee": "a T-shaped structure -- an upright with a bar laid across its top",
             "table": "a bench -- a flat top resting on two uprights",
             "double_table": "a two-tier stack -- one bench standing on top of another"}
    body = shape.get(st, "a small structure")
    if placement == "edge":
        return (f"a block is lowered onto {body} and set down right at the edge of its top "
                f"surface, with most of the block overhanging and its centre of mass past "
                f"the lip. It should immediately topple off and fall to the floor. Instead "
                f"it stays sitting there, cantilevered over nothing. The structure itself "
                f"does not move in either case.")
    if st == "tee":
        return (f"a block is lowered onto {body} and released well off to one side of the "
                f"top bar. The load is far enough out that the structure should tip over. "
                f"Instead nothing moves at all -- it stays perfectly balanced.")
    return (f"a block is lowered onto {body} and released squarely in the middle, where the "
            f"load is properly supported and the structure should simply hold it. Instead "
            f"the whole structure topples over as one piece shortly after the block lands, "
            f"with nothing pushing it.")


# Categories whose pool mixes several sub-kinds that must not be left to seed order.
# The value is the list of meta.json keys forming the group identity.
BALANCE_KEYS = {
    "brick": ("placement", "structure"),
    "turntable": ("change_mode",),
    # stretch is one mode with two directions; balance on those so a cap cannot leave the
    # pool all-shallower, which would make "flatter" a shortcut on its own.
    "ttstretch": ("change_mode",),
    "box": ("change_mode",),
}


def _balanced_take(pairs, cap, cat):
    """Round-robin across sub-kinds so an overshooting pool is trimmed evenly.

    pairs items are (scene, plaus_video, impl_video, meta_path, ...). Falls back to plain
    truncation when the category declares no key or the metas cannot be read -- a selection
    that silently dropped everything would be worse than an uneven one.
    """
    keys = BALANCE_KEYS.get(cat)
    if not keys or len(pairs) <= cap:
        return pairs[:cap]
    import collections
    groups = collections.OrderedDict()
    for it in pairs:
        try:
            with open(it[3]) as fh:
                m = json.load(fh)
            g = tuple(_norm_key(k, m.get(k)) for k in keys)
        except Exception:
            g = ("_unknown",)
        groups.setdefault(g, []).append(it)
    order = sorted(groups)
    out, i = [], 0
    while len(out) < cap and any(groups[g] for g in order):
        g = order[i % len(order)]
        if groups[g]:
            out.append(groups[g].pop(0))
        i += 1
    taken = collections.Counter()
    for it in out:
        taken[_group_of(it, keys)] += 1
    print("    balanced %s -> %s" % (
        cat, ", ".join("%s=%d" % ("/".join(g), taken[g]) for g in order)))
    return out


def _norm_key(key, val):
    """A scene predating a field is not a separate kind of scene. brick pairs made before
    the edge scenario have no `placement`; they are structure-placement without the label."""
    if val is None and key == "placement":
        return "structure"
    return str(val)


def _group_of(it, keys):
    try:
        with open(it[3]) as fh:
            m = json.load(fh)
        return tuple(_norm_key(k, m.get(k)) for k in keys)
    except Exception:
        return ("_unknown",)


def _sub_kind(cat, vm):
    """A flat label for the scene's variant, so it can be grouped without special cases."""
    d = (vm or {}).get("change_detail") or {}
    cm = (vm or {}).get("change_mode")
    extra = {}
    if cat in ("turntable", "ttstretch"):
        if cm == "stretch":
            f = d.get("factor")
            if f is not None:
                extra["stretch_factor"] = round(float(f), 4)
                extra["stretch_axis"] = d.get("axis")
                return ("stretch_deeper" if float(f) > 1 else "stretch_shallower"), extra
            return "stretch", extra
        return (cm or "unknown"), extra
    if cat == "brick":
        return ("%s/%s" % ((vm or {}).get("placement") or "structure",
                           (vm or {}).get("structure") or "unknown")), extra
    if cat == "box":
        return (cm or "unknown"), extra
    return None, extra


# Frame at which the violation is identifiable, by category. Where a category records the
# moment (turntable, box, slot, brick) that frame is used; where the violation holds for
# the whole clip (ramp, mirror, cloth, shatter) mid-clip is the honest answer rather than
# a made-up instant.
def _violation_time(cat, vm, fps, frames):
    fps = fps or 16
    # cheat_frame: cups records the exact frame of the hidden exchange. Without it the
    # fall-through below returns the clip midpoint, which is not the violation.
    for key in ("swap_frame", "crossing_frame", "release_frame", "cheat_frame"):
        f = vm.get(key)
        if isinstance(f, (int, float)) and f > 0:
            return round(float(f) / fps, 2)
    cd = vm.get("change_detail") or {}
    f = cd.get("swap_frame") if isinstance(cd, dict) else None
    if isinstance(f, (int, float)) and f > 0:
        return round(float(f) / fps, 2)
    tf = vm.get("turning_frames")
    if isinstance(tf, list) and tf:
        return round(float(tf[0]) / fps, 2)
    return round((frames or 81) / 2.0 / fps, 2)


def _target_idx(vm):
    """0-based index of the affected object, matching Kubric's i -> mask id i+1."""
    for key in ("modified_object", "front_worst_object", "target_obj_idx"):
        v = vm.get(key)
        if isinstance(v, int) and v >= 0:
            return v
    cd = vm.get("change_detail") or {}
    if isinstance(cd, dict):
        v = cd.get("object")
        if isinstance(v, int) and v >= 0:
            return v
        sw = cd.get("swapped")
        if isinstance(sw, list) and sw:
            return int(sw[0])
    return 0


ROOM_NAMES = ("floor", "wall", "ceiling", "room", "base", "doorway", "backdrop",
              "skirting")


def _num_objects(vm):
    """Discrete objects a viewer would count -- architecture excluded.

    Counting every mask id gave 11 for a ball, a trough and four props, because room
    surfaces carry ids too. role="room" is set by repair_roles.py; flat {name: id} maps
    have no roles, so those fall back to a name test.
    """
    mi = vm.get("mask_ids")
    if isinstance(mi, dict) and mi:
        n = 0
        for k, v in mi.items():
            if isinstance(v, dict):
                if v.get("role") == "room":
                    continue
                name = str(v.get("obj_name", "")).lower()
            else:
                name = str(k).lower()
            if name.startswith(ROOM_NAMES):
                continue
            n += 1
        return max(1, n)
    n = vm.get("n_objects") or vm.get("n_platforms") or vm.get("n_base")
    return int(n) if isinstance(n, (int, float)) and n else 2

DEST = os.path.expanduser("~/Qwen3-VL/output/vidpairs_v1")


def seeds_with_meta(d):
    return {os.path.basename(os.path.dirname(p))
            for p in glob.glob(os.path.join(d, "*", "meta.json"))}


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def convert(cat, split, cap, dry):
    base = os.path.join(R, f"{cat}_{split}")
    if not os.path.isdir(base):
        return 0, "no such pool"

    self_paired = not os.path.isdir(os.path.join(base, "impl"))
    if self_paired:
        # mirror: video_a = plausible (rendered BEFORE strip_reflection), video_b = impl
        scenes = sorted(seeds_with_meta(base))
        pairs = [(s, os.path.join(base, s, "video_a.mp4"),
                  os.path.join(base, s, "video_b.mp4"),
                  os.path.join(base, s, "meta.json"),
                  os.path.join(base, s, "segmentation.npz"),
                  os.path.join(base, s, "segmentation.npz")) for s in scenes]
    else:
        i = seeds_with_meta(os.path.join(base, "impl"))
        p = seeds_with_meta(os.path.join(base, "plaus"))
        both = sorted(i & p)
        pairs = []
        for s in both:
            pd, idir = os.path.join(base, "plaus", s), os.path.join(base, "impl", s)
            pv = sorted(glob.glob(os.path.join(pd, "video*.mp4")))
            iv = sorted(glob.glob(os.path.join(idir, "video*.mp4")))
            ps = sorted(glob.glob(os.path.join(pd, "segmentation*.npz")))
            isg = sorted(glob.glob(os.path.join(idir, "segmentation*.npz")))
            if not (pv and iv):
                continue
            pairs.append((s, pv[0], iv[0], os.path.join(idir, "meta.json"),
                          ps[0] if ps else None, isg[0] if isg else None))

    pairs = _balanced_take(pairs, cap, cat)
    # train -> <cat>; any other pool suffix keeps its name (<cat>_test, <cat>_distinct, ...)
    out_root = os.path.join(DEST, cat if split == "train" else f"{cat}_{split}")
    if not dry:
        os.makedirs(out_root, exist_ok=True)

    n = 0
    for idx, (s, real_v, impl_v, meta_p, real_s, impl_s) in enumerate(pairs):
        sd = os.path.join(out_root, "%05d" % idx)
        if dry:
            n += 1
            continue
        os.makedirs(sd, exist_ok=True)
        link(os.path.abspath(real_v), os.path.join(sd, "rgb_real.mp4"))
        link(os.path.abspath(impl_v), os.path.join(sd, "rgb_implausible.mp4"))
        if real_s:
            link(os.path.abspath(real_s), os.path.join(sd, "segmentation_real.npz"))
        if impl_s:
            link(os.path.abspath(impl_s), os.path.join(sd, "segmentation_implausible.npz"))
        try:
            vm = json.load(open(meta_p))
        except Exception:
            vm = {}
        # Every field below is read by generate_kubric_qa.py and goes into the Gemini
        # prompt, so none of it is decoration.
        json.dump({"violation": cat,
                   "violation_time_s": _violation_time(
                       cat, vm, vm.get("fps"), vm.get("frames")),
                   "violation_description": (
                       _turntable_description(vm) if cat in ("turntable", "ttstretch")
                       else _box_description(vm) if cat == "box"
                       else _brick_description(vm) if cat == "brick"
                       # A generator that wrote its own description knows more than a
                       # static per-category string: cups names which cups exchanged.
                       # Falling through to DESCRIPTIONS.get would hand Gemini a generic
                       # ground truth with no error -- it fails open.
                       else vm.get("violation_description")
                       or DESCRIPTIONS.get(cat,
                                           "the scene violates ordinary physics")),
                   "target_obj_idx": _target_idx(vm),
                   "num_objects": _num_objects(vm),
                   "violation_params": dict(
                       # generator params as kwargs: the fixed key list below predates
                       # cups and does not mention n_cups / n_swaps / cheat_frame.
                       # dict() accepts only ONE positional mapping, hence **.
                       {k: vm[k] for k in
                        ("energy_ratio", "peak_decay", "change_mode",
                         "fit_ratio", "offset_frac", "reveal_changed_frac",
                         "front_changed_frac")
                        if k in vm},
                       **(vm.get("violation_params") or {}),
                       **({"sub_kind": _sub_kind(cat, vm)[0]}
                          if _sub_kind(cat, vm)[0] else {}),
                       **_sub_kind(cat, vm)[1]),
                   "source": "vidpairs",
                   "vidpairs_scene": s, "vidpairs_split": split,
                   "vidpairs_meta": vm},
                  open(os.path.join(sd, "metadata.json"), "w"), indent=1)
        n += 1
    return n, out_root


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default="shatter,ramp")
    ap.add_argument("--train-cap", type=int, default=240)
    ap.add_argument("--test-cap", type=int, default=25)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--splits", default="train,test",
                    help="pool suffixes under out/<cat>_<split>; non-train splits use --test-cap")
    a = ap.parse_args()
    dry = not a.apply

    print("  %-12s %-7s %6s  %s" % ("category", "split", "pairs", "destination"))
    tot = 0
    for cat in a.cats.split(","):
        for split in a.splits.split(","):
            cap = a.train_cap if split == "train" else a.test_cap
            n, where = convert(cat, split, cap, dry)
            tot += n
            print("  %-12s %-7s %6d  %s" % (cat, split, n, where))
    print()
    print("  %d pairs -> %d Gemini calls (2 per pair)" % (tot, tot * 2))
    print("  DRY RUN -- pass --apply to create the links" if dry else "  written")
