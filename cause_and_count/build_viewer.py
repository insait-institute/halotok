"""Static HTML viewer for a dataset_tasks2 split: video | mask overlay, QA (with model
answers per input condition when a results file is given), facts, event log.

    python build_viewer.py --split pilot --out ~/Qwen3-VL/dataset_tasks2_viewer/pilot \
        [--results results.jsonl]

Overlay colours encode roles, not ids:
  collide  launcher yellow, mid cyan, target magenta, look-alikes/near distractors orange,
           moving distractors blue, other distractors grey
  count    balls by where they end: bucket / left bucket green, right bucket teal, table red,
           floor dark red, still in the box white; containers outlined grey
"""
import argparse
import glob
import html
import json
import os
import subprocess

import numpy as np

W, H = 832, 480
PW, PH = 832, 480
ROLE_RGB = {"launcher": (255, 220, 0), "mid": (0, 230, 255), "target": (255, 0, 220),
            "distractor_near": (255, 140, 0), "moving_distractor": (60, 110, 255),
            "distractor": (150, 150, 150)}
END_RGB = {"bucket": (40, 220, 60), "bucket_left": (40, 220, 60), "bucket_right": (0, 190, 170),
           "table": (240, 40, 40), "floor": (140, 0, 0), "source_box": (255, 255, 255), "air": (255, 255, 0)}


def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def colour_table(meta):
    """One distinct colour per mask id (golden-ratio hues), so every object's own mask shows."""
    import colorsys
    lut = np.zeros((256, 3), np.uint8)
    for i in range(1, 256):
        r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.85, 1.0)
        lut[i] = (int(r * 255), int(g * 255), int(b * 255))
    return lut


def _encode(frames, out_mp4):
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", "16", "-i", "-", "-c:v", "libx264", "-crf", "20",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames).tobytes())
    p.stdin.close()
    p.wait()


def preview(sd, meta, out_rgb, out_mask):
    """Two clips per scene: the video itself, and the same video with role-coloured masks."""
    rgb = decode(os.path.join(sd, "rgb_real.mp4"))
    seg = np.load(os.path.join(sd, "segmentation_real.npz"))["seg"]
    assert rgb.shape[0] == seg.shape[0], (rgb.shape, seg.shape)
    col = colour_table(meta)[seg]
    m = (seg > 0)[..., None]
    over = np.where(m, (0.35 * rgb + 0.65 * col).astype(np.uint8), (0.45 * rgb).astype(np.uint8))
    _encode(rgb, out_rgb)
    _encode(over, out_mask)


def esc(x):
    return html.escape(str(x))


def card(meta, rel, results):
    d = meta["difficulty"]
    sid = f"{meta['family']}/{meta['split']}/{meta['scene_id']}"
    diff = " · ".join(f"{k}={v}" for k, v in d.items())
    conds = sorted({c for (s, _qi, c) in results if s == sid}, key=lambda c: ["full", "t6", "t4", "text"].index(c)
                   if c in ("full", "t6", "t4", "text") else 9)
    rows = []
    for qi, q in enumerate(meta["qa"]):
        cells = ""
        for c in conds:
            r = results.get((sid, qi, c))
            if r is None:
                cells += "<td></td>"
                continue
            cls = "ok" if r.get("correct") else ("bad" if r.get("correct") is False else "na")
            cells += f"<td class='{cls}'>{esc(r['answer'][:90])}</td>"
        rows.append(f"<tr><td>{esc(q['kind'])}</td><td>{esc(q['question'])}</td>"
                    f"<td><b>{esc(q['answer'])}</b></td>{cells}</tr>")
    head = "".join(f"<th>{esc(c)}</th>" for c in conds)
    ev = "".join(f"<li>{e['t']:.2f}s f{e['frame']} {esc(e['type'])} {esc(', '.join(e['objects']))}</li>"
                 for e in meta["events"][:200])
    names = {o["name"]: o.get("description", o["name"]) for o in meta["objects"]}
    roles = esc(json.dumps(meta["seg_id_roles"]))
    return f"""
<section class="card" data-family="{meta['family']}" data-level="{d['level']}">
 <h2>{esc(sid)}<span class="lvl">level {d['level']}</span></h2>
 <video src="{rel}.mp4" data-rgb="{rel}.mp4" data-mask="{rel}_masks.mp4" controls loop muted playsinline preload="metadata"></video>
 <div class="vbar"><button class="masks" aria-pressed="false">Show masks</button></div>
 <p class="diff">{esc(diff)}</p>
 <div class="tablewrap"><table class="qa"><tr><th>kind</th><th>question</th><th>truth</th>{head}</tr>{''.join(rows)}</table></div>
 <details><summary>facts (the only text the captioner will see)</summary><p>{esc(meta['facts'])}</p></details>
 <details><summary>event log ({len(meta['events'])} events)</summary><ul>{ev}</ul></details>
 <details><summary>mask roles</summary><code>{roles}</code></details>
</section>"""


CSS = """
/* layout: one column of scene cards, filter bar on top; utilitarian lab-notebook look */
:root{--bg:#f3f4f6;--card:#ffffff;--fg:#1b1f24;--muted:#5b6470;--line:#d5d9df;--accent:#2b5fd9;
 --ok:#d7f0dc;--ok-fg:#14532d;--bad:#f7d9d9;--bad-fg:#7f1d1d;--na:#eceef1;
 --font-body:"IBM Plex Sans",system-ui,sans-serif;--font-mono:"IBM Plex Mono",ui-monospace,monospace}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#121417;--card:#1b1e23;--fg:#e6e8eb;
 --muted:#9aa3ad;--line:#2e333a;--accent:#7aa2ff;--ok:#16351f;--ok-fg:#bbf7d0;--bad:#3d1b1b;--bad-fg:#fecaca;
 --na:#24282e;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#121417;--card:#1b1e23;--fg:#e6e8eb;--muted:#9aa3ad;--line:#2e333a;--accent:#7aa2ff;
 --ok:#16351f;--ok-fg:#bbf7d0;--bad:#3d1b1b;--bad-fg:#fecaca;--na:#24282e;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:14px/1.45 var(--font-body);
 padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:20px}
main{max-width:1180px;margin:0 auto;display:flex;flex-direction:column;gap:16px}
h1{font-size:22px;margin:0;text-wrap:balance}
.lede{color:var(--muted);max-width:75ch;margin:0}
.legend{display:flex;flex-wrap:wrap;gap:6px 10px;font-size:12px;color:var(--muted);align-items:center}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
nav,.vbar{display:flex;flex-wrap:wrap;gap:6px}
nav button,.vbar button{font:inherit;font-size:13px;padding:5px 10px;border:1px solid var(--line);background:var(--card);
 color:var(--fg);border-radius:6px;cursor:pointer}
nav button[aria-pressed="true"],.vbar button[aria-pressed="true"]{border-color:var(--accent);color:var(--accent);font-weight:600}
nav button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;display:flex;flex-direction:column;gap:8px;min-width:0}
.card h2{font-size:15px;margin:0;font-family:var(--font-mono);font-weight:500}
.lvl{font-family:var(--font-body);font-size:12px;color:var(--muted);margin-left:8px;text-transform:uppercase;letter-spacing:.06em}
video{width:100%;max-width:100%;height:auto;aspect-ratio:832/480;background:#000;border-radius:4px}
.diff{font-size:12px;color:var(--muted);font-family:var(--font-mono);margin:0;overflow-wrap:anywhere}
.tablewrap{overflow-x:auto}
table.qa{border-collapse:collapse;width:100%;font-size:13px}
table.qa td,table.qa th{border:1px solid var(--line);padding:4px 6px;vertical-align:top;text-align:left}
table.qa th{font-weight:600;color:var(--muted);font-size:12px}
td.ok{background:var(--ok);color:var(--ok-fg)}td.bad{background:var(--bad);color:var(--bad-fg)}td.na{background:var(--na)}
details summary{cursor:pointer;color:var(--accent);font-size:13px}
details p,details ul,details code{font-size:12.5px;max-width:95ch;overflow-wrap:anywhere}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/Qwen3-VL/dataset_tasks2"))
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--results")
    ap.add_argument("--skip-videos", action="store_true")
    ap.add_argument("--families", default="", help="comma list; default all")
    ap.add_argument("--scenes", default="", help="file of family/split/scene_id lines to show, in order")
    ap.add_argument("--per-level", type=int, default=0, help="at most this many scenes per family and level")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "clips"), exist_ok=True)
    results = {}
    if a.results and os.path.exists(a.results):
        for line in open(a.results):
            r = json.loads(line)
            results[(r["scene"], r["qi"], r["cond"])] = r
    metas = sorted(glob.glob(os.path.join(a.root, "*", a.split, "*", "metadata.json")))
    if a.families:
        metas = [m for m in metas if m.split(os.sep)[-4] in a.families.split(",")]
    if a.scenes:
        want = [l.strip() for l in open(a.scenes) if l.strip()]
        metas = [os.path.join(a.root, w, "metadata.json") for w in want]
    if a.per_level:
        import random
        random.Random(0).shuffle(metas)
        seen, pick = {}, []
        for mp in metas:
            mm = json.load(open(mp))
            key = (mm["family"], mm["difficulty"]["level"], mm.get("variant"))
            lvkey = (mm["family"], mm["difficulty"]["level"])
            var_ok = mm.get("variant") is None or seen.get(key, 0) < (a.per_level + 1) // 2
            if seen.get(lvkey, 0) < a.per_level and var_ok:
                seen[lvkey] = seen.get(lvkey, 0) + 1
                seen[key] = seen.get(key, 0) + 1
                pick.append(mp)
        metas = sorted(pick)
    cards = []
    for mp in metas:
        meta = json.load(open(mp))
        sd = os.path.dirname(mp)
        name = f"{meta['family']}_{meta['scene_id']}"
        out_rgb = os.path.join(a.out, "clips", name + ".mp4")
        out_mask = os.path.join(a.out, "clips", name + "_masks.mp4")
        if not a.skip_videos and not os.path.exists(out_mask):
            preview(sd, meta, out_rgb, out_mask)
        cards.append((meta["family"], meta["difficulty"]["level"], card(meta, "clips/" + name, results)))
    if not a.scenes:
        cards.sort(key=lambda x: (x[0], x[1]))
    def sw(c):
        return f"<i style='background:{c}'></i>"
    legend = ("<div class='legend'><b>Show masks</b> gives every object its own colour: one mask "
              "per object per frame (segmentation_real.npz). The mask roles section of each card says "
              "which id is the target, launcher, look-alike, bucket, and so on.</div>")
    fams = sorted({f for f, _l, _c in cards})
    btns = "<button data-f='all' aria-pressed='true'>all</button>" + "".join(
        f"<button data-f='{f}' aria-pressed='false'>{f}</button>" for f in fams) + "".join(
        f"<button data-l='{l}' aria-pressed='false'>level {l}</button>" for l in (1, 2, 3, 4))
    js = """<script>
document.querySelectorAll('.card').forEach(c=>{const v=c.querySelector('video'),b=c.querySelector('.masks');
 b.addEventListener('click',()=>{const on=b.getAttribute('aria-pressed')!=='true',t=v.currentTime,p=!v.paused;
  v.src=on?v.dataset.mask:v.dataset.rgb;v.currentTime=t;if(p)v.play();
  b.setAttribute('aria-pressed',String(on));b.textContent=on?'Show video':'Show masks';});});
const st={f:'all',l:null};
document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',()=>{
 if(b.dataset.f){st.f=b.dataset.f;}else{st.l=(st.l===b.dataset.l)?null:b.dataset.l;}
 document.querySelectorAll('nav button').forEach(x=>x.setAttribute('aria-pressed',
  String(x.dataset.f? x.dataset.f===st.f : x.dataset.l===st.l)));
 document.querySelectorAll('.card').forEach(c=>{c.hidden=!((st.f==='all'||c.dataset.family===st.f)&&(!st.l||c.dataset.level===st.l));});
}));
</script>"""
    intro = ""
    if not a.families and not a.scenes:
        intro = ("<div class='scen'>"
                 "<p><b>collide</b>: 8-40 objects on a table; one is already moving and starts a chain of hits. "
                 "Questions: what hit X, what started the chain, would X still move if Y were removed (answered by "
                 "re-running the physics without Y), colours, did X move, how many moved. Harder levels: more, "
                 "smaller, look-alike objects packed near the chain, plus decoy collisions.</p>"
                 "<p><b>collide_predict</b>: same tables, but a ball is still rolling slowly when the clip ends. "
                 "Questions ask what happens next: will X be pushed, what will the ball hit first. Answers come from "
                 "simulating 3 s past the end of the video.</p>"
                 "<p><b>count</b>: balls sit in lanes on an open shelf; a paddle pushes them off one at a time into "
                 "one or two buckets. Questions: how many on the shelf, in each bucket, by colour, outside, which "
                 "bucket has more.</p>"
                 "<p><b>count_hidden</b>: cubes, balls and cylinders drop one at a time out of a closed box, high "
                 "above the buckets; nothing is visible before it falls. Questions: how many dropped in total, in "
                 "each bucket, by colour and by shape.</p></div>")
    page = (f"<title>{'Counting Pilot Viewer' if a.families == 'count' else 'Tasks2 Scene Viewer'}</title>"
            f"<meta name='claude:viewport-fit-sides' content='cover'>"
            f"<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500"
            f"&family=IBM+Plex+Sans:wght@400;600&display=swap'>"
            f"<style>{CSS}.scen{{display:grid;gap:4px;max-width:95ch;font-size:13.5px}}.scen p{{margin:0}}</style><main><h1>dataset_tasks2 / {esc(a.split)}: {len(cards)} scenes</h1>"
            f"<p class='lede'>Each scene is one video, exactly what the model sees (832×480, 81 frames, "
            f"16 fps). Below each clip: difficulty settings, the "
            f"template questions with their simulator-derived answers, the facts paragraph and the "
            f"physics event log.</p>{intro}{legend}<nav>{btns}</nav>"
            + "".join(c for _f, _l, c in cards) + "</main>" + js)
    open(os.path.join(a.out, "index.html"), "w").write(page)
    print(f"wrote {a.out}/index.html with {len(cards)} scenes")


if __name__ == "__main__":
    main()
