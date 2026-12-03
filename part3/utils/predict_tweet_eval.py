import argparse
import json
import pickle
import random
import re
import sys
from collections.abc import Mapping
from pathlib import Path

import torch
from huggingface_hub.utils import disable_progress_bars
from transformers.utils.logging import disable_progress_bar

from part3.utils.fine_tuning_tweet_eval import EMOTION_INSTRUCTION
from part3.utils.generate import Generation


class TweetEvalGeneration(Generation):
    def _prompt_ids(self, question, instruction):
        ids = super()._prompt_ids(question, instruction)
        if isinstance(ids, Mapping):
            ids = ids["input_ids"]
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return ids


def parse_emotion(text):
    match = re.fullmatch(r"\s*([ABCD])\s*[.)]?\s*", text)
    return ord(match.group(1)) - ord("A") if match else -1


def few_shot_instruction(training, seed):
    rng = random.Random(seed)
    examples = []
    for label, letter in enumerate("ABCD"):
        candidates = [i for i, (_, gold) in enumerate(training) if gold == label]
        if not candidates:
            raise ValueError(f"No training examples for class {label}")
        index = rng.choice(candidates)
        sentence, _ = training[index]
        examples.append((index, sentence, letter))
    instruction = EMOTION_INSTRUCTION + "Examples:\n" + "\n".join(
        f"Input: {sentence}\nAnswer: {letter}" for _, sentence, letter in examples
    )
    return instruction, [index for index, _, _ in examples]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--experiment_dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model_type", choices=["adapter", "zero-shot", "few-shot"], default="adapter")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")

    fold_dir = args.experiment_dir / f"qwen-0.5b-instruct-fold-{args.fold}"
    adapter = fold_dir / "lora-adapter"
    output = fold_dir / "validation_predictions.json"
    metadata_path = fold_dir / "prediction_run.json"
    if output.exists() or metadata_path.exists():
        raise FileExistsError(f"Prediction output already exists in: {fold_dir}")
    if args.model_type == "adapter" and (
        not adapter.is_dir() or not (fold_dir / "tweet_eval_run.json").is_file()
    ):
        raise FileNotFoundError(f"Completed training run not found: {fold_dir}")
    with args.input_path.open("rb") as file:
        data = pickle.load(file)
    folds = data[0] if isinstance(data, list) else data
    if args.fold not in folds:
        parser.error(f"fold {args.fold} not found in {args.input_path}")
    validation = folds[args.fold]["validation"]
    if not validation:
        raise ValueError(f"Validation fold {args.fold} is empty")
    instruction = EMOTION_INSTRUCTION
    example_indices = []
    if args.model_type == "few-shot":
        instruction, example_indices = few_shot_instruction(
            folds[args.fold]["training"], args.seed
        )

    disable_progress_bars()
    disable_progress_bar()
    gen = TweetEvalGeneration(
        "qwen-0.5b-instruct-ft-lora" if args.model_type == "adapter" else "qwen-0.5b-instruct",
        device=args.device,
        adapter_path=str(adapter) if args.model_type == "adapter" else None,
        max_new_tokens=4,
    )
    if sys.platform == "win32":
        gen.model.set_use_kernels(False)
    predictions = {}
    for start in range(0, len(validation), args.batch_size):
        batch = validation[start : start + args.batch_size]
        _, texts = gen.generate_greedy_batch(
            [sentence for sentence, _ in batch], instruction
        )
        if len(texts) != len(batch):
            raise RuntimeError("The model returned an unexpected number of predictions.")
        for offset, ((sentence, label), text) in enumerate(zip(batch, texts)):
            predictions[str(start + offset)] = {
                "sentence": sentence,
                "label": label,
                "generated_string": text,
                "predicted_label": parse_emotion(text),
            }
        if start == 0 or start + args.batch_size >= len(validation) or (start // args.batch_size) % 20 == 0:
            print(f"Predicted {min(start + args.batch_size, len(validation))}/{len(validation)}", flush=True)

    fold_dir.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(predictions, file, indent=2, ensure_ascii=False)
    with metadata_path.open("x", encoding="utf-8") as file:
        json.dump({
            "model_type": args.model_type,
            "fold": args.fold,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "max_new_tokens": 4,
            "few_shot_training_indices": example_indices,
            "instruction": instruction,
        }, file, indent=2, ensure_ascii=False)
    invalid = sum(record["predicted_label"] == -1 for record in predictions.values())
    print(f"Saved predictions: {output}; invalid responses: {invalid}/{len(validation)}")


if __name__ == "__main__":
    main()
