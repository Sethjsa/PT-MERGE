#!/bin/bash
#SBATCH --job-name=merge_linear10
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

export HUGGING_FACE_HUB_TOKEN=$(cat token)
export HF_HOME=/fnwi_fs/ivi/irlab/personal/saycock/hf
CONFIG_DIR="merging"
LOG_DIR="merging/logs"
mkdir -p "$LOG_DIR"

MERGEKIT_CMD="python -m mergekit.scripts.run_yaml"

# ── Alternative merge methods (10-way, final checkpoint) ─────────────────────
$MERGEKIT_CMD merging/task-10-checkpoint_0047684.yaml models/task-10-checkpoints/checkpoint_0047684 --lazy-unpickle --allow-crimes --cuda
$MERGEKIT_CMD merging/dareties-10-checkpoint_0047684.yaml models/dareties-10-checkpoints/checkpoint_0047684 --lazy-unpickle --allow-crimes
$MERGEKIT_CMD merging/ties-10-checkpoint_0047684.yaml models/ties-10-checkpoints/checkpoint_0047684 --lazy-unpickle --allow-crimes
$MERGEKIT_CMD merging/widen-10-checkpoint_0047684.yaml models/widen-10-checkpoints/checkpoint_0047684 --lazy-unpickle --allow-crimes

# ── Aya merges ────────────────────────────────────────────────────────────────
$MERGEKIT_CMD merging/task-aya.yaml models/task-aya-checkpoints/checkpoint_0047684 --lazy-unpickle --allow-crimes --cuda
$MERGEKIT_CMD merging/linear-aya.yaml models/linear-aya-checkpoints/checkpoint_0047684 --lazy-unpickle --allow-crimes --cuda

# ── N-way linear merges (spectrum) ───────────────────────────────────────────
for n in 2 3 4 5 6 7 8 9; do
  $MERGEKIT_CMD merging/linear-${n}-checkpoint_0047684.yaml models/merged-${n}-checkpoints/checkpoint_0047684 --lazy-unpickle --allow-crimes --cuda
done

# ── eng-fra ratio merges ──────────────────────────────────────────────────────
for ratio in en1fr9 en3fr7 en5fr5 en7fr3 en9fr1; do
  $MERGEKIT_CMD merging/linear-${ratio}-checkpoint_0047684.yaml models/merged-${ratio}-checkpoints/checkpoint_0047684 --lazy-unpickle --allow-crimes
done

# ── All bilateral lang-pair merges (45 pairs) ────────────────────────────────
langs=("eng" "nld" "spa" "fra" "rus" "ita" "tur" "ara" "deu" "zhos")
num_langs=${#langs[@]}
for ((i=0; i<num_langs-1; i++)); do
  for ((j=i+1; j<num_langs; j++)); do
    lang1=${langs[$i]}
    lang2=${langs[$j]}
    echo "Running: merging/linear-${lang1}${lang2}-checkpoint_0047684.yaml"
    $MERGEKIT_CMD merging/linear-${lang1}${lang2}-checkpoint_0047684.yaml models/merged-${lang1}${lang2}-checkpoints/checkpoint_0047684 --lazy-unpickle --allow-crimes --cuda
  done
done
