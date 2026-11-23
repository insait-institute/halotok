#!/bin/bash
# Caption one v2 violation type with Gemini (4 QA per video, both twins).
#
# CREDENTIALS: export these in YOUR shell before submitting, then submit with
# --export=ALL so they propagate to the job and are never written to disk:
#   export CF_USER_ID=...  CF_PROJECT_ID=travl  OPENAI_API_KEY=...
#   export MODEL_ID=google-ai-studio/gemini-2.5-pro-preview-03-25
#
# Submit one job per type (they are independent and resumable):
#   for T in spawn multiply substitute resize jitter color_change float \
#            wrong_direction disappear teleport exchange; do
#     sbatch --export=ALL,TYPE=$T --job-name=cap-$T caption_v2.sbatch
#   done
#
# Resumable: the script reloads its output json and skips scenes already done,
# so a preempted or re-submitted job costs no extra API calls.
#SBATCH --job-name=cap-v2
#SBATCH --partition=batch
# The AI gateway allow-lists by IP: jobs on gcp-eu1-* get "403 Forbidden: IP not
# allowed" on EVERY call (they exit in <1 min having captioned nothing), while
# sof1-* and hala work. Pin to zone-sof1.
#SBATCH --constraint=zone-sof1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -uo pipefail
# /scratch is NODE-LOCAL: bootstrap the env on whatever node we land on, else
# `python` does not exist there (the first attempt died in 1s on a gcp node)
bash ~/Qwen3-VL/ensure_env.sh || exit 1
export PATH=/scratch/$USER/micromamba/envs/qwenvl/bin:$PATH
cd ~/Qwen3-VL
python -c "import openai" 2>/dev/null || pip install -q openai

TYPE=${TYPE:?set TYPE}
SRC=${SRC:-output/plausibility_v2}
OUT=training_jsons/qa_v2_${TYPE}.json
mkdir -p training_jsons

for V in CF_USER_ID CF_PROJECT_ID OPENAI_API_KEY MODEL_ID; do
  [ -z "${!V:-}" ] && { echo "MISSING env $V — submit with --export=ALL after exporting it"; exit 1; }
done

N=$(ls -d $SRC/$TYPE/[0-9]* 2>/dev/null | wc -l)
echo "[$(date)] type=$TYPE scenes=$N -> $OUT   model=$MODEL_ID"
PYTHONUNBUFFERED=1 python -u generate_kubric_qa.py --scenes_dir "$SRC/$TYPE" --output "$OUT"
echo "[$(date)] $TYPE done: $(python -c "import json;print(len(json.load(open('$OUT'))))" 2>/dev/null) QA entries"
