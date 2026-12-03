#!/bin/bash
#SBATCH --job-name=tweet-lora
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --output=slurm-tweet-lora-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
VENV_DIR="${VENV_DIR:-$PWD/.venv}"
INPUT_PATH="${INPUT_PATH:-$PWD/part3/data/tweet_eval_folds.pkl}"
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/part3/results/lora-${SLURM_JOB_ID}}"
FOLD="${FOLD:-0}"
SEED="${SEED:-0}"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "Python environment not found at $VENV_DIR/bin/python. Set VENV_DIR." >&2
    exit 1
fi
if [[ ! -f "$INPUT_PATH" ]]; then
    echo "Folds not found at $INPUT_PATH. Prepare them before submitting the job." >&2
    exit 1
fi

echo "Fold: $FOLD; input: $INPUT_PATH; output: $OUTPUT_DIR"
"$VENV_DIR/bin/python" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else "CUDA GPU is not available")'
srun "$VENV_DIR/bin/python" -u -m part3.utils.fine_tuning_tweet_eval \
    --model_name qwen-0.5b-instruct \
    --input_path "$INPUT_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --fold "$FOLD" \
    --seed "$SEED" \
    --use_bf16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --learning_rate 2e-4 \
    "$@"
