"""Median on-screen sRGB per palette colour name, from preview frames + their index masks.

    python colour_probe.py ~/Qwen3-VL/dataset_tasks2_work/*/cprobe_*
"""
import colorsys
import glob
import json
import os
import subprocess
import sys

import numpy as np


def decode(path, fmt, ch):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", fmt, "-"],
                         capture_output=True, check=True).stdout
    dt = np.uint16 if fmt.startswith("gray16") else np.uint8
    a = np.frombuffer(raw, dt)
    return a.reshape(480, 832, ch) if ch > 1 else a.reshape(480, 832)


by_ev = {}
for wd in sorted(os.path.dirname(x) for p in sys.argv[1:] for x in glob.glob(os.path.join(p, "*", "spec.json"))):
    ev = wd.split("cprobe_")[-1].split("/")[0]
    spec = json.load(open(os.path.join(wd, "spec.json")))
    ids = json.load(open(os.path.join(wd, "mask_ids.json")))
    idx = sorted(glob.glob(os.path.join(wd, "_idx", "idx_*.png")))
    for pf in sorted(glob.glob(os.path.join(wd, "preview_*.png"))):
        f = int(pf.split("_")[-1][:3]) + 1
        ip = [p for p in idx if p.endswith(f"{f:04d}.png")]
        if not ip:
            continue
        rgb = decode(pf, "rgb24", 3)
        seg = np.rint(decode(ip[0], "gray16le", 1) / 65535.0 * 255).astype(int)
        for o in spec["objects"]:
            px = rgb[seg == ids[o["name"]]]
            if len(px) > 20:
                by_ev.setdefault(ev, {}).setdefault(o["colour"], []).append(np.median(px, 0))
for ev, d in sorted(by_ev.items()):
    print(f"exposure {ev}")
    for c, v in sorted(d.items()):
        r, g, b = np.median(v, 0)
        h, s, val = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        print(f"   {c:7s} ({r:3.0f},{g:3.0f},{b:3.0f}) hue {h * 360:5.1f} sat {s:.2f} val {val:.2f} n={len(v)}")
