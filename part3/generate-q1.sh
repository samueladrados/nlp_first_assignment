#!/bin/bash
#SBATCH --time=06:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1

set -euo pipefail

date '+[%H:%M:%S-%d/%m/%y]'

PROJECT_HOME=""
VENV_PATH=""

cd "${PROJECT_HOME}"
INPUT_ID_PATH="part3/data/tweet_eval_folds.pkl"
OUT="part3/predictions/q1"

echo "Activating environment"
source "${VENV_PATH}/bin/activate"

mkdir -p ${OUT}
echo "experiment,seconds" > ${OUT}/times.csv

run () {
  name=$1; shift
  echo ">>> ${name}: $*"
  SECONDS=0
  python3 -m part3.utils.generate --tweet-eval-compat --input_path "${INPUT_ID_PATH}" --output_path "${OUT}/${name}" "$@"
  echo "${name},${SECONDS}" >> ${OUT}/times.csv
}

run qwen_zero_shot_basic --instruction_type 0-shot --instruction_id 0
run qwen_zero_shot_definitions --instruction_type 0-shot --instruction_id 1
run qwen_zero_shot_minimal --instruction_type 0-shot --instruction_id 2

run qwen_few_shot_1_per_class --instruction_type few-shot --num_examples_per_class 1
run qwen_few_shot_2_per_class --instruction_type few-shot --num_examples_per_class 2
run qwen_few_shot_4_per_class --instruction_type few-shot --num_examples_per_class 4

run qwen_few_shot_1_per_class_draw_1 --instruction_type few-shot --num_examples_per_class 1 --seed 1
run qwen_few_shot_1_per_class_draw_2 --instruction_type few-shot --num_examples_per_class 1 --seed 2

run qwen_few_shot_2_per_class_shuffled --instruction_type few-shot --num_examples_per_class 2 --shuffle_examples

run qwen_zero_shot_temperature_0.5 --instruction_type 0-shot --do_sample --temperature 0.5
run qwen_zero_shot_temperature_1.0 --instruction_type 0-shot --do_sample --temperature 1.0
run qwen_zero_shot_temperature_1.0_seed_1 --instruction_type 0-shot --do_sample --temperature 1.0 --seed 1
run qwen_zero_shot_temperature_1.0_seed_2 --instruction_type 0-shot --do_sample --temperature 1.0 --seed 2
run qwen_zero_shot_temperature_1.5 --instruction_type 0-shot --do_sample --temperature 1.5
run qwen_zero_shot_temperature_1.0_top_p_0.9 --instruction_type 0-shot --do_sample --temperature 1.0 --top_p 0.9

run llama1b_zero_shot --instruction_type 0-shot --model_name llama-1b-instruct
run llama1b_few_shot_1_per_class --instruction_type few-shot --model_name llama-1b-instruct
run llama3b_zero_shot --instruction_type 0-shot --model_name llama-3b-instruct
run llama3b_few_shot_1_per_class --instruction_type few-shot --model_name llama-3b-instruct

date '+[%H:%M:%S-%d/%m/%y]'
