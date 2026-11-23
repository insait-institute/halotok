#!/bin/bash
# Zero-shot base Qwen3-VL-8B on the dataset_tasks2 pilot. Resumable: re-running appends
# only the (scene, question, condition) triples not yet in the results file.
#   sbatch --export=ALL,ENSURE_ENV_SRC=sof1-h200-0 eval_pilot.sbatch
#SBATCH --job-name=t2-eval
#SBATCH --partition=batch,no-preempt,non-reserved
#SBATCH --constraint=region-eu
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
bash ~/Qwen3-VL/ensure_env.sh || exit 1
export PATH=/scratch/$USER/micromamba/envs/qwenvl/bin:$PATH HF_HOME=/scratch/$USER/hf_cache
export HF_HUB_OFFLINE=1
cd ~/Qwen3-VL/dataset_tasks2_code
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python eval_pilot.py --split ${SPLIT:-test} --conditions ${CONDS:-full,t6,t4,text} \
    --out ${OUT:-$HOME/Qwen3-VL/dataset_tasks2_results/test_base.jsonl} ${EXTRA:-}
