"""Template QA and the plain-English facts paragraph for the collide families.

Every answer is read off the analysis (cause graph, motion states, counterfactual runs).
Objects whose motion state is 'ambiguous' are never asked about.
"""
import common as C

ANSWER_FORMAT = {
    "yes/no": "Answer yes or no.",
    "count": "Answer with a single number.",
    "colour": "Answer with a single colour name.",
    "object": "Answer with the object's colour and shape, e.g. 'the blue cube'.",
    "free text": "Answer in one or two sentences.",
}


def _q(kind, typ, question, answer, about, **extra):
    d = {"kind": kind, "qa_answer_type": typ, "question": question, "answer": answer,
         "about": about, "answer_format": ANSWER_FORMAT[typ]}
    d.update(extra)
    return d


def _attrs(o):
    return {"colour": o["colour"], "shape": o["shape"], "size_word": o["size_word"]}


def _motion_word(o, run_init_moving):
    if not run_init_moving:
        return "moving"
    return "rolling" if o["shape"] == "sphere" else "sliding"


def build(spec, ana, rng):
    objs = spec["objects"]
    by = {o["name"]: o for o in objs}
    name = {o["name"]: C.describe(o, objs) for o in objs}
    tgt = next(o["name"] for o in objs if o["role"] == "target")
    g = ana["cause_graph"][tgt]
    chain = g["chain"]
    qa = []
    if spec.get("predict"):
        return _build_predict(spec, ana, rng, name, by, tgt, chain)

    hitter = g["direct"][0]
    launcher = chain[0]
    qa.append(_q("cause_direct", "object", f"What hit {name[tgt]} and set it moving?",
                 name[hitter], [tgt, hitter], answer_attrs=_attrs(by[hitter])))
    qa.append(_q("hitter_colour", "colour", f"What colour is the object that hit {name[tgt]}?",
                 by[hitter]["colour"], [tgt, hitter]))
    qa.append(_q("cause_root", "object",
                 f"Which object started the chain of collisions that ended with {name[tgt]} moving?",
                 name[launcher], [tgt, launcher], answer_attrs=_attrs(by[launcher])))
    steps = [f"{name[launcher]} was already {_motion_word(by[launcher], True)} at the start"]
    for a, b in zip(chain[:-1], chain[1:]):
        steps.append(f"{name[a]} hit {name[b]}")
    qa.append(_q("cause_chain", "free text", f"Explain what made {name[tgt]} move.",
                 _cap("; then ".join(steps)) + ".", list(chain)))

    # counterfactuals: prefer one 'yes' and one 'no' per scene
    yes, no = [], []
    for r, res in ana["counterfactuals"].items():
        st = res["states"].get(tgt)
        if st == "moved":
            yes.append(r)
        elif st == "still":
            no.append(r)
    rng.shuffle(yes)
    rng.shuffle(no)
    for r, ans in ([(yes[0], "yes")] if yes else []) + ([(no[0], "no")] if no else []):
        qa.append(_q("counterfactual", "yes/no",
                     f"If {name[r]} had not been on the table, would {name[tgt]} still have moved?",
                     ans, [r, tgt], removed=r, removed_role=by[r]["role"],
                     cf_end_shift_m=ana["counterfactuals"][r]["end_shift_m"].get(tgt)))

    # did X move: one that did (not the target), one look-alike/nearby that did not
    st = ana["motion_states"]
    moved = [n for n in st if st[n] == "moved" and n != tgt]
    still_near = [n for n in st if st[n] == "still" and by[n]["role"] == "distractor_near"]
    still_any = [n for n in st if st[n] == "still"]
    rng.shuffle(moved)
    rng.shuffle(still_near)
    rng.shuffle(still_any)
    if moved:
        qa.append(_q("did_move", "yes/no", f"Did {name[moved[0]]} move during the video?",
                     "yes", [moved[0]]))
    pick = (still_near or still_any)[:1]
    if pick:
        qa.append(_q("did_move", "yes/no", f"Did {name[pick[0]]} move during the video?",
                     "no", [pick[0]]))
    # how many moved: only when no object is ambiguous, else the count is undefined
    if not any(v == "ambiguous" for v in st.values()):
        n_moved = sum(v == "moved" for v in st.values())
        qa.append(_q("count_moved", "count", "How many objects moved at some point during the video?",
                     str(n_moved), [n for n in st if st[n] == "moved"]))
    return qa


def _build_predict(spec, ana, rng, name, by, tgt, chain):
    qa = []
    after = ana["motion_states_after_clip"]
    clip = ana["motion_states"]
    launcher = chain[0]
    first_hit = next((e for e in ana["events"] if e["type"] == "collision"
                      and launcher in e["objects"]), None)
    qa.append(_q("predict_target", "yes/no",
                 f"The video stops early. If it kept going, would {name[tgt]} be pushed and move?",
                 "yes", [tgt, launcher]))
    # an object at rest through the clip that will still be at rest afterwards, near the path
    cands = [n for n in after if after[n] == "still" and clip[n] == "still"
             and by[n]["role"] == "distractor_near"]
    cands = cands or [n for n in after if after[n] == "still" and clip[n] == "still"]
    rng.shuffle(cands)
    if cands:
        qa.append(_q("predict_target", "yes/no",
                     f"The video stops early. If it kept going, would {name[cands[0]]} be pushed and move?",
                     "no", [cands[0], launcher]))
    if first_hit is not None:
        other = [x for x in first_hit["objects"] if x != launcher][0]
        qa.append(_q("predict_first_hit", "object",
                     f"The video stops early. If it kept going, which object would {name[launcher]} hit first?",
                     name[other], [launcher, other], answer_attrs=_attrs(by[other]),
                     event_frame=first_hit["frame"]))
    return qa


def _cap(s):
    return s[:1].upper() + s[1:]


def facts(spec, ana):
    """Plain-English list of the true events, in time order. This is the ONLY text the
    captioner sees about what happens."""
    objs = spec["objects"]
    name = {o["name"]: C.describe(o, objs) for o in objs}
    out = [f"The video is {C.NFRAMES / C.FPS:.1f} seconds long and shows {len(objs)} objects "
           f"on a grey table, filmed by a camera that does not move."]
    starters = [n for n, g in ana["cause_graph"].items() if g["cause"] == "launched"]
    for n in starters:
        o = next(x for x in objs if x["name"] == n)
        out.append(f"At the start, {name[n]} is already {_motion_word(o, True)} across the table.")
    for e in ana["events"]:
        if not e.get("in_clip", True):
            continue
        a = [name[x] for x in e["objects"]]
        when = f"At {e['t']:.2f} s (frame {e['frame']})"
        if e["type"] == "collision":
            out.append(f"{when}, {a[0]} and {a[1]} collide.")
        elif e["type"] == "fell_off_table":
            out.append(f"{when}, {a[0]} falls off the edge of the table.")
        elif e["type"] == "came_to_rest":
            out.append(f"{when}, {a[0]} comes to rest.")
    st = ana["motion_states"]
    n_still = sum(v == "still" for v in st.values())
    out.append(f"{n_still} of the {len(objs)} objects never move.")
    if spec.get("predict"):
        out.append("The video ends before the moving ball reaches the other objects; "
                   "what happens afterwards is not shown.")
    return " ".join(out)
