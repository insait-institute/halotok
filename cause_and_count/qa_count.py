"""Template QA and facts for the count family. Every number comes from count.analyse()."""
from qa_collide import _q

RECEIVER_WORDS = {"bucket": "the bucket", "bucket_left": "the left bucket", "bucket_right": "the right bucket"}
PLURAL = {"sphere": "balls", "cube": "cubes", "cylinder": "cylinders"}
EMIT_COUNT_OUTSIDE = False   # "how many ended up outside": dropped from the benchmark 2026-11-15, the answer is 0 in 81% of scenes


def noun(spec):
    """'balls' when every object is a ball (the original family), 'cubes' etc. for one
    other shape, 'objects' when shapes are mixed."""
    shapes = {o["shape"] for o in spec["objects"]}
    return PLURAL[shapes.pop()] if len(shapes) == 1 else "objects"


def build(spec, ana, rng):
    end = ana["counts"]["end"]["where"]
    start = ana["counts"]["start"]["where"]
    cols = spec["difficulty"]["colours"]
    n = len(spec["objects"])
    out_total = end["table"]["total"] + end["floor"]["total"]
    N = noun(spec)
    if spec.get("hidden_source"):
        # nothing is visible before it drops, so the only way to the total is to count falls
        qa = [_q("count_total_dropped", "count",
                 f"How many {N} dropped out of the box in total?", str(n), [], when="end")]
    else:
        qa = [_q("count_start", "count", f"How many {N} are on the shelf at the start of the video?",
                 str(start["shelf"]["total"]), [], when="start", needs_start_visibility=True)]
    if spec["variant"] == "bucket":
        qa.append(_q("count_container_end", "count", f"How many {N} fell into the bucket and stayed there?",
                     str(end["bucket"]["total"]), [], when="end", container="bucket"))
        if EMIT_COUNT_OUTSIDE:
            qa.append(_q("count_outside_end", "count", f"How many {N} ended up outside the bucket?",
                         str(out_total), [], when="end"))
        # "Did any ball bounce out?" was dropped: in 144/144 pilot scenes the answer was "no"
        if len(cols) == 2:
            c = cols[int(rng.integers(0, 2))]
            qa.append(_q("count_colour_container_end", "count",
                         f"How many {c} {N} are in the bucket at the end of the video?",
                         str(end["bucket"]["by_colour"][c]), [], when="end", container="bucket", colour=c))
    else:
        L, R = end["bucket_left"]["total"], end["bucket_right"]["total"]
        for side in ("bucket_left", "bucket_right"):
            qa.append(_q("count_container_end", "count",
                         f"How many {N} are in {RECEIVER_WORDS[side]} at the end of the video?",
                         str(end[side]["total"]), [], when="end", container=side))
        more = "the left bucket" if L > R else "the right bucket" if R > L else "neither, they hold the same number"
        qa.append(_q("which_more", "object",
                     f"At the end of the video, which bucket holds more {N}, the left one or the right one?",
                     more, [], when="end", answer_attrs={"left": L, "right": R}))
        if EMIT_COUNT_OUTSIDE:
            qa.append(_q("count_outside_end", "count", f"How many {N} ended up outside both buckets?",
                         str(out_total), [], when="end"))
        if len(cols) == 2:
            c = cols[int(rng.integers(0, 2))]
            side = ("bucket_left", "bucket_right")[int(rng.integers(0, 2))]
            qa.append(_q("count_colour_container_end", "count",
                         f"How many {c} {N} are in {RECEIVER_WORDS[side]} at the end of the video?",
                         str(end[side]["by_colour"][c]), [], when="end", container=side, colour=c))
    shapes = sorted({o["shape"] for o in spec["objects"]})
    if len(shapes) > 1:                            # mixed shapes: count one shape in one place
        sh = shapes[int(rng.integers(0, len(shapes)))]
        places = [c["name"] for c in spec["containers"]]
        pl = places[int(rng.integers(0, len(places)))]
        qa.append(_q("count_shape_container_end", "count",
                     f"How many {PLURAL[sh]} are in {RECEIVER_WORDS[pl]} at the end of the video?",
                     str(end[pl]["by_shape"][sh]), [], when="end", container=pl, shape=sh))
    assert sum(v["total"] for v in end.values()) == n
    return qa


def facts(spec, ana):
    d = spec["difficulty"]
    paddle = next(p for p in spec["parts"] if p["name"] == "paddle")
    n = len(spec["objects"])
    cols = d["colours"]
    start = ana["counts"]["start"]["where"]["shelf"]
    colour_txt = " and ".join(f"{start['by_colour'][c]} {c}" for c in cols)
    N = noun(spec)
    shapes = sorted({o["shape"] for o in spec["objects"]})
    shape_txt = ", ".join(f"{start['by_shape'][s]} {PLURAL[s]}" for s in shapes)
    recv = "a round bucket" if spec["variant"] == "bucket" else "two round buckets side by side (a left one and a right one)"
    lanes = "one lane" if d["n_lanes"] == 1 else f"{d['n_lanes']} separate lanes"
    if spec.get("hidden_source"):
        out = [f"The video is {81 / 16:.1f} seconds long, filmed by a camera that does not move. "
               f"A closed box is held {d['drop_height_m'] * 100:.0f} cm above a grey table, with {recv} below it. "
               f"Inside the box, out of sight, are {n} small {N} ({shape_txt}; {colour_txt}). None of them can be "
               f"seen until it drops out of a slot in the bottom of the box."]
        out.append(f"From {paddle['push_start_s']:.1f} s the {N} drop out of the box one at a time.")
    else:
        out = [f"The video is {81 / 16:.1f} seconds long, filmed by a camera that does not move. "
               f"At the start, {n} small {N} ({colour_txt}) sit in single file in {lanes} on a "
               f"shelf {d['drop_height_m'] * 100:.0f} cm above a grey table. Below the front edge of the shelf is {recv}."]
        out.append(f"From {paddle['push_start_s']:.1f} s a paddle slowly pushes the {N} toward the front edge, "
                   f"and they drop off it one at a time.")
    leave = sorted(ana["left_shelf_frame"].values())
    if leave:
        out.append(f"The first one drops at {leave[0] / 16:.2f} s and the last at {leave[-1] / 16:.2f} s.")
    obj = {o["name"]: o for o in spec["objects"]}
    for e in ana["events"]:
        o = obj[e["objects"][0]]
        what = f"{o['colour']} {PLURAL[o['shape']][:-1]}"
        when = f"At {e['t']:.2f} s (frame {e['frame']})"
        if e["type"].startswith("bounced_out_of_"):
            out.append(f"{when} a {what} bounces out of {RECEIVER_WORDS[e['from']]} onto the table.")
        elif e["type"] == "landed_on_table":
            out.append(f"{when} a {what} lands on the table, outside the bucket"
                       f"{'s' if spec['variant'] != 'bucket' else ''}.")
        elif e["type"] == "fell_off_table":
            out.append(f"{when} a {what} falls off the edge of the table.")
    end = ana["counts"]["end"]["where"]
    for c in spec["containers"]:
        e = end[c["name"]]
        by = ", ".join(f"{e['by_colour'][x]} {x}" for x in cols)
        bys = ", ".join(f"{e['by_shape'][s]} {PLURAL[s]}" for s in shapes) if len(shapes) > 1 else ""
        out.append(f"At the end, {e['total']} {N} ({by}{'; ' + bys if bys else ''}) are in {RECEIVER_WORDS[c['name']]}.")
    out.append(f"{end['table']['total']} {N} are on the table outside the bucket"
               f"{'s' if spec['variant'] != 'bucket' else ''} and {end['floor']['total']} on the floor.")
    return " ".join(out)
