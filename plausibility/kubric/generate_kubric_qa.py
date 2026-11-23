#!/usr/bin/env python3
"""
Generate QA pairs for Kubric plausibility videos using Gemini.

Reads metadata.json from each scene directory, samples frames from both
rgb_real.mp4 and rgb_implausible.mp4, sends them to Gemini with ground-truth
facts, and generates grounded QA pairs that describe the actual objects seen.

Output: TRAVL_QA_kubric.json in TRAVL_QA_combined format, ready for training.

Usage:
    export CF_USER_ID=...
    export OPENAI_API_KEY=...
    export CF_PROJECT_ID=travl
    export MODEL_ID=google-ai-studio/gemini-2.5-pro-preview-03-25

    python generate_kubric_qa.py \
        --scenes_dir output/plausibility_v1 \
        --output     TRAVL_QA_kubric.json \
        [--start_idx 0] [--end_idx 500]
"""

import argparse
import base64
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from openai import OpenAI

# ── Config ────────────────────────────────────────────────────────────────────
N_QAS_PER_VIDEO = 4
N_FRAMES_TO_SAMPLE = 4   # frames sent to Gemini per video
MAX_RETRIES = 3
RETRY_DELAY = 5

SYSTEM_PROMPT = """You are an expert annotator for a video understanding dataset focused on physical plausibility. Your job is to generate high-quality question-answer pairs that will train a vision-language model to detect physically implausible events in videos.

Your output must be a JSON array and nothing else — no markdown, no preamble, no explanation."""

EVAL_Q = ("Does this video look realistic and follow physics principles, "
          "or is it implausible? Start your answer with 'Real' or "
          "'Implausible', then describe why in detail.")


# ── Frame extraction ───────────────────────────────────────────────────────────
def extract_frames(video_path: Path, n: int) -> list[str]:
    """Extract n evenly-spaced frames from video, return as base64 JPEG strings."""
    with tempfile.TemporaryDirectory() as tmp:
        # Use ffmpeg to extract frames
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            "-vf", f"select=not(mod(n\\,1)),fps=1/999",
            "-vframes", str(n),
            f"{tmp}/frame_%03d.jpg"
        ]
        # Simpler: use select filter with equal spacing
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-count_packets", "-show_entries", "stream=nb_read_packets",
             "-of", "csv=p=0", str(video_path)],
            capture_output=True, text=True
        )
        total_frames = int(probe.stdout.strip() or "24")
        step = max(1, total_frames // n)

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(video_path),
            "-vf", f"select='not(mod(n\\,{step}))',setpts=N/FRAME_RATE/TB",
            "-vframes", str(n),
            f"{tmp}/frame_%03d.jpg"
        ]
        subprocess.run(cmd, check=True)

        frames = []
        for jpg in sorted(Path(tmp).glob("frame_*.jpg"))[:n]:
            with open(jpg, "rb") as f:
                frames.append(base64.b64encode(f.read()).decode("utf-8"))
        return frames


# ── Prompt builders ────────────────────────────────────────────────────────────
def build_real_prompt(meta: dict, n: int) -> str:
    return f"""You are looking at {n} evenly-spaced frames from a short video of {meta['num_objects']} 3D objects undergoing physically realistic motion (gravity, collisions, friction — all correct).

GROUND TRUTH: This video is PHYSICALLY PLAUSIBLE. Every object behaves correctly.

Generate exactly {n} question-answer pairs about this video. Follow every rule:

━━━ RULE 1 — VERDICT FIRST ━━━
Every answer must open with a clear verdict in the first sentence.
For REAL videos: "This video is physically plausible." or "Yes, this is physically realistic."
NEVER describe content before stating the verdict.

━━━ RULE 2 — DESCRIBE THE ACTUAL OBJECTS YOU SEE ━━━
Reference specific objects by their visible appearance (colour, shape, size, position).
Do NOT say "one of the objects" — say "the red cylinder", "the blue sphere on the left", etc.
Explain WHY the specific motion you observe is physically correct.

━━━ RULE 3 — ONE EXACT EVAL FORMAT QUESTION ━━━
Exactly one question must be word-for-word:
"{EVAL_Q}"
Its answer must start with "Real, " then explain the physics.

━━━ RULE 4 — QUESTION VARIETY ━━━
Cover these 4 angles (one each):
1. Direct plausibility (names both outcomes): "Are the events physically plausible or implausible?"
2. Specific object behaviour: ask about a specific object's motion
3. Physics laws: which laws are being followed and how
4. Exact eval format (Rule 3)

━━━ RULE 5 — NO QUESTION-BEGGING ━━━
Questions must not presuppose the answer. Name both "plausible" and "implausible" as options.

━━━ RULE 6 — ANSWER LENGTH ━━━
40–70 words per answer. Specific, grounded, no filler.

Return ONLY a valid JSON array:
[{{"question": "...", "answer": "..."}}, ...]"""



def build_target_facts(meta) -> str:
    """Describe WHICH object was violated in terms the captioner can see.

    The old prompt said only "object index N", which is meaningless to a model
    looking at pixels — it had to guess, and a wrong guess produces confidently
    mislabelled training data (the observed right-violation / wrong-object
    captions). The generator now derives these facts from the exact GT mask."""
    vp = meta.get("violation_params", {}) or {}
    lines = []
    pos = vp.get("target_position_words")
    if pos:
        lines.append(f"- The affected object is in the {pos}.")
    c = vp.get("target_center_xy_norm")
    if c:
        lines.append(f"- Its centre sits at {c[0]*100:.0f}% of the frame width and "
                     f"{c[1]*100:.0f}% of the frame height (0% = left/top).")
    rgb = vp.get("target_mean_rgb")
    if rgb:
        lines.append(f"- Its average colour is approximately RGB{tuple(rgb)}.")
    a = vp.get("target_area_frac")
    if a:
        lines.append(f"- It covers roughly {a*100:.1f}% of the frame.")
    if not lines:
        lines.append(f"- The affected object is object index {meta.get('target_obj_idx')} "
                     f"in the scene.")
    lines.append("- Describe THAT object by its visible appearance. Do not describe a "
                 "different object.")
    # violation-specific extras
    if vp.get("swap_size_note"):
        # measured from the GT masks: 82% of swaps DO change apparent size, so the
        # caption must say so rather than implying only appearance changed
        lines.append(f"- IMPORTANT about the swap: {vp['swap_size_note']}.")
    if vp.get("substitute_from_asset") or vp.get("exchange_assets"):
        lines.append("- The object(s) keep moving smoothly through the change: nothing "
                     "vanishes and nothing new drops in, they become different objects "
                     "- describe what each one turns INTO (its new shape, colour and size).")
    if vp.get("teleport_both_in_frame"):
        lines.append("- Both the departure point and the arrival point are visible "
                     "on screen, so describe it as a jump, not a disappearance.")
    return "\n".join(lines)

def build_implausible_prompt(meta: dict, n: int) -> str:
    violation      = meta["violation"]
    violation_time = meta["violation_time_s"]
    description    = meta["violation_description"]
    target_idx     = meta["target_obj_idx"]
    target_facts   = build_target_facts(meta)

    return f"""You are looking at {n} evenly-spaced frames from a short video of {meta['num_objects']} 3D objects.

GROUND TRUTH FACTS (treat as absolute truth — do not contradict):
- This video is PHYSICALLY IMPLAUSIBLE.
- Violation type: {violation}
- What happens: {description}
- The violation starts at approximately {violation_time:.1f} seconds into the video.
{target_facts}

Generate exactly {n} question-answer pairs about this video. Follow every rule:

━━━ RULE 1 — VERDICT FIRST ━━━
Every answer must open with a clear verdict in the first sentence.
For IMPLAUSIBLE videos: "This video is physically implausible." or "No, this defies physical laws."
NEVER describe content before stating the verdict.

━━━ RULE 2 — DESCRIBE THE ACTUAL OBJECT YOU SEE ━━━
Identify the affected object by its visible appearance in the frames (colour, shape, size, position).
Do NOT say "one of the objects" or "an object" — say "the orange cube", "the small blue sphere", etc.
Explain specifically what the object does wrong and which physical law it violates.

━━━ RULE 3 — ONE EXACT EVAL FORMAT QUESTION ━━━
Exactly one question must be word-for-word:
"{EVAL_Q}"
Its answer must start with "Implausible, " then explain the specific violation with the object description.

━━━ RULE 4 — QUESTION VARIETY ━━━
Cover these 4 angles (one each):
1. Direct plausibility (names both outcomes): "Are the events physically plausible or implausible?"
2. Specific object behaviour: ask about the affected object's motion/change
3. Physics laws: which law is violated and why
4. Exact eval format (Rule 3)

━━━ RULE 5 — NO QUESTION-BEGGING ━━━
Questions must not presuppose the answer. Do not ask "why is the object floating" — ask "does the object's motion follow gravity, or is something wrong?"

━━━ RULE 6 — ANSWER LENGTH ━━━
40–70 words per answer. Specific, grounded, no filler.

Return ONLY a valid JSON array:
[{{"question": "...", "answer": "..."}}, ...]"""


# ── Gemini call ────────────────────────────────────────────────────────────────
def call_gemini(client: OpenAI, prompt: str,
                frames_b64: list[str]) -> list[dict] | None:
    content = [{"type": "text", "text": prompt}]
    for b64 in frames_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
        })

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=os.environ["MODEL_ID"],
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": content},
                ],
                temperature=0.7,
                max_tokens=int(os.environ.get("QA_MAX_TOKENS", "8192")),
            )
            msg = response.choices[0].message
            raw = (msg.content or "").strip()
            if not raw:
                # gemini-3.x is a THINKING model: it can burn the whole output
                # budget on hidden reasoning and return content=None. Report the
                # reason instead of dying on .strip() of None.
                raise ValueError(
                    f"empty content (finish_reason={response.choices[0].finish_reason}, "
                    f"usage={response.usage})")
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]

            pairs = json.loads(raw)
            if not isinstance(pairs, list) or len(pairs) != N_QAS_PER_VIDEO:
                raise ValueError(f"Expected {N_QAS_PER_VIDEO} pairs, got {len(pairs) if isinstance(pairs, list) else type(pairs)}")
            for p in pairs:
                if "question" not in p or "answer" not in p:
                    raise ValueError(f"Missing keys in: {p}")
            return pairs

        except Exception as e:
            print(f"    [attempt {attempt}/{MAX_RETRIES}] {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)

    return None


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes_dir", required=True,
                        help="Root dir containing 00000/, 00001/, ... scene dirs")
    parser.add_argument("--output",     default="TRAVL_QA_kubric.json")
    parser.add_argument("--start_idx",  type=int, default=0)
    parser.add_argument("--end_idx",    type=int, default=None)
    args = parser.parse_args()

    # ── Client ────────────────────────────────────────────────────────────────
    metadata = json.dumps({
        "project_id": os.environ["CF_PROJECT_ID"],
        "user_id":    os.environ["CF_USER_ID"],
    })
    # A hung request must not stall the whole job: the first run blocked with
    # TotalCPU=0 for 29 min because the client had no timeout. Fail fast and let
    # the script's own retry loop handle it.
    client = OpenAI(
        base_url="https://ai-gateway.plain-flower-4887.workers.dev/compat",
        default_headers={"cf-aig-metadata": metadata},
        timeout=float(os.environ.get("GEMINI_TIMEOUT", "180")),
        max_retries=0,
    )

    scenes_dir = Path(args.scenes_dir)
    scene_dirs = sorted(d for d in scenes_dir.iterdir()
                        if d.is_dir() and (d / "metadata.json").exists())

    end = args.end_idx if args.end_idx is not None else len(scene_dirs)
    batch = scene_dirs[args.start_idx:end]
    print(f"Processing {len(batch)} scenes ({args.start_idx}–{end-1})")

    # Load existing output for resume
    if Path(args.output).exists():
        with open(args.output) as f:
            output_data = json.load(f)
        done = set(e["scene_dir"] for e in output_data if "scene_dir" in e)
        print(f"Resuming: {len(done)} scenes already done")
    else:
        output_data = []
        done = set()

    skipped = 0

    for scene_dir in batch:
        if str(scene_dir) in done:
            continue

        meta_path = scene_dir / "metadata.json"
        real_mp4  = scene_dir / "rgb_real.mp4"
        impl_mp4  = scene_dir / "rgb_implausible.mp4"

        if not (real_mp4.exists() and impl_mp4.exists()):
            print(f"  {scene_dir.name}: missing videos, skipping")
            skipped += 1
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        print(f"  {scene_dir.name}  violation={meta['violation']}  t={meta['violation_time_s']:.1f}s")

        try:
            real_frames = extract_frames(real_mp4, N_FRAMES_TO_SAMPLE)
            impl_frames = extract_frames(impl_mp4, N_FRAMES_TO_SAMPLE)
        except Exception as e:
            print(f"    Frame extraction failed: {e}, skipping")
            skipped += 1
            continue

        # Generate QAs for real video
        real_pairs = call_gemini(client, build_real_prompt(meta, N_QAS_PER_VIDEO), real_frames)
        if real_pairs is None:
            print(f"    Real QA generation failed, skipping")
            skipped += 1
            continue

        # Generate QAs for implausible video
        impl_pairs = call_gemini(client, build_implausible_prompt(meta, N_QAS_PER_VIDEO), impl_frames)
        if impl_pairs is None:
            print(f"    Implausible QA generation failed, skipping")
            skipped += 1
            continue

        # Write entries
        for j, pair in enumerate(real_pairs):
            output_data.append({
                "id":    f"kubric_{meta['violation']}_{scene_dir.name}_real_{j:02d}",
                "video": str(real_mp4),
                "conversations": [
                    {"from": "human", "value": f"<video>\n{pair['question']}"},
                    {"from": "gpt",   "value": pair["answer"]},
                ],
                "plausibility_label": 0,
                "violation_type": meta["violation"],
                "scene_dir": str(scene_dir),
            })
        for j, pair in enumerate(impl_pairs):
            output_data.append({
                "id":    f"kubric_{meta['violation']}_{scene_dir.name}_impl_{j:02d}",
                "video": str(impl_mp4),
                "conversations": [
                    {"from": "human", "value": f"<video>\n{pair['question']}"},
                    {"from": "gpt",   "value": pair["answer"]},
                ],
                "plausibility_label": 1,
                "violation_type": meta["violation"],
                "scene_dir": str(scene_dir),
            })

        done.add(str(scene_dir))
        print(f"    ✓ {N_QAS_PER_VIDEO} real + {N_QAS_PER_VIDEO} impl QAs")

        # Save after every scene
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

    real_count = sum(1 for e in output_data if e["plausibility_label"] == 0)
    impl_count = sum(1 for e in output_data if e["plausibility_label"] == 1)
    print(f"\n{'='*50}")
    print(f"Done. {args.output}")
    print(f"  Total: {len(output_data)}  real={real_count}  implausible={impl_count}")
    print(f"  Skipped: {skipped}")


if __name__ == "__main__":
    main()
