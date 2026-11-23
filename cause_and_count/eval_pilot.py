"""Zero-shot base Qwen3-VL-8B on the dataset_tasks2 pilot, at several input resolutions.

    python eval_pilot.py --root ~/Qwen3-VL/dataset_tasks2 --split pilot --out results.jsonl \
        [--conditions full,t6,t4,text]

Conditions
    full   native 832x480, 60 frames (the same decode as eval_kubric_all.py)
    t6     every frame resized to 192x192 = 6x6 merged cells, what a 6x6 thumbnail stream sees
    t4     128x128 = 4x4 cells
    text   the question alone, no video (measures what the wording gives away)

Scoring is exact for count, yes/no, colour and object answers (score_answer); free-text
answers are stored for a judge and not scored here.
"""
import argparse
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C                                       # noqa: E402

NFRAMES = 60
SIZES = {"full": (480, 832), "t6": (192, 192), "t4": (128, 128)}
NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
SHAPE_WORDS = {"cube": ["cube", "block", "box"], "sphere": ["ball", "sphere"],
               "cylinder": ["cylinder", "can", "disc", "disk"]}


def parse_count(ans):
    a = ans.lower()
    m = re.search(r"\d+", a)
    if m:
        return int(m.group())
    for w in re.findall(r"[a-z]+", a):
        if w in NUM_WORDS:
            return NUM_WORDS[w]
    return None


def first_colour(ans):
    a = ans.lower()
    hits = [(a.find(c), c) for c in C.COLOURS if re.search(rf"\b{c}\b", a)]
    return min(hits)[1] if hits else None


def parse_shape(ans):
    a = ans.lower()
    hits = []
    for s, ws in SHAPE_WORDS.items():
        for w in ws:
            m = re.search(rf"\b{w}s?\b", a)
            if m:
                hits.append((m.start(), s))
    return min(hits)[1] if hits else None


def score_answer(q, ans):
    """-> dict(correct=bool|None, parsed=..., abs_err=...). None = not auto-scored."""
    t = q["qa_answer_type"]
    if t == "count":
        p = parse_count(ans)
        g = int(q["answer"])
        return {"correct": p == g, "parsed": p, "abs_err": None if p is None else abs(p - g)}
    if t == "yes/no":
        a = ans.strip().lower()
        p = "yes" if a.startswith("yes") else "no" if a.startswith("no") else None
        return {"correct": p == q["answer"], "parsed": p}
    if t == "colour":
        p = first_colour(ans)
        return {"correct": p == q["answer"], "parsed": p}
    if t == "object":
        if q["kind"] == "which_more":
            a = ans.lower()
            p = "left" if "left" in a and "right" not in a else "right" if "right" in a and "left" not in a \
                else "same" if ("same" in a or "neither" in a or "equal" in a) else None
            g = "left" if "left" in q["answer"] else "right" if "right" in q["answer"] else "same"
            return {"correct": p == g, "parsed": p}
        at = q["answer_attrs"]
        pc, ps = first_colour(ans), parse_shape(ans)
        ok = pc == at["colour"] and ps == at["shape"]
        if ok and q["answer"].split()[1] in C.SIZE_WORDS:       # name needs its size word
            ok = re.search(rf"\b{at['size_word']}\b", ans.lower()) is not None
        return {"correct": ok, "parsed": [pc, ps]}
    return {"correct": None}


def load_model(path):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(path)
    vp = proc.video_processor
    vp.do_sample_frames = False
    if isinstance(getattr(vp, "size", None), dict):
        vp.size["longest_edge"] = 25165824
    model = AutoModelForImageTextToText.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="flash_attention_2")
    model.eval()
    return model, proc


def ask(model, proc, video, cond, text, max_new):
    import torch
    from qwen_vl_utils import process_vision_info
    content = []
    if cond != "text":
        h, w = SIZES[cond]
        content.append({"type": "video", "video": f"file://{os.path.abspath(video)}",
                        "nframes": NFRAMES, "resized_height": h, "resized_width": w})
    content.append({"type": "text", "text": text})
    messages = [{"role": "user", "content": content}]
    prompt = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    kw = {}
    if cond != "text":
        _imgs, vids, vkw = process_vision_info(messages, return_video_kwargs=True,
                                               return_video_metadata=True)
        vids, vmeta = map(list, zip(*vids))
        fps = vmeta[0].get("fps") if isinstance(vmeta[0], dict) else getattr(vmeta[0], "fps", None)
        if not fps:
            raise RuntimeError(f"no fps in decoded metadata for {video}")
        kw = dict(vkw)
        kw.pop("fps", None)
        kw.update(videos=vids, video_metadata=vmeta, do_sample_frames=False)
    inputs = proc(text=[prompt], return_tensors="pt", padding=True, **kw).to(model.device)
    grid = inputs["video_grid_thw"][0].tolist() if "video_grid_thw" in inputs else None
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    ans = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return ans.strip(), grid, int(inputs["input_ids"].shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/Qwen3-VL/dataset_tasks2"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--families", default="collide,collide_predict,count,count_hidden")
    ap.add_argument("--conditions", default="full,t6,t4,text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--limit", type=int, default=0, help="first N scenes only (smoke test)")
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["scene"], r["qi"], r["cond"]))
    model, proc = load_model(a.model)
    scenes = []
    for fam in a.families.split(","):
        scenes += sorted(glob.glob(os.path.join(a.root, fam, a.split, "*", "metadata.json")))
    if a.limit:
        scenes = scenes[:a.limit]
    print(f"{len(scenes)} scenes", flush=True)
    fh = open(a.out, "a")
    t0 = time.time()
    for k, mp in enumerate(scenes):
        meta = json.load(open(mp))
        sd = os.path.dirname(mp)
        video = os.path.join(sd, "rgb_real.mp4")
        sid = os.path.relpath(sd, a.root)
        for cond in a.conditions.split(","):
            for qi, q in enumerate(meta["qa"]):
                if (sid, qi, cond) in done:
                    continue
                text = q["question"] + " " + q["answer_format"]
                if cond == "text":
                    text = ("You cannot see the video; answer with your best guess. "
                            "A video shows " + ("objects on a table. " if meta["family"] != "count"
                                                else "balls being poured from a box. ") + text)
                ans, grid, ntok = ask(model, proc, video, cond, text,
                                      96 if q["qa_answer_type"] == "free text" else 24)
                sc = score_answer(q, ans)
                rec = {"scene": sid, "family": meta["family"], "level": meta["difficulty"]["level"],
                       "qi": qi, "kind": q["kind"], "type": q["qa_answer_type"], "cond": cond,
                       "question": q["question"], "gold": q["answer"], "answer": ans,
                       "grid": grid, "n_tokens": ntok, **sc}
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
        print(f"[{k + 1}/{len(scenes)}] {sid} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
