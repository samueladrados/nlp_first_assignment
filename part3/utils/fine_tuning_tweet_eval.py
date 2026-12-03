import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import torch
from transformers import set_seed

from part3.utils.fine_tuning import FineTuning


EMOTION_INSTRUCTION = (
    "Classify the emotion expressed in the tweet. "
    "The options are: (A) anger, (B) joy, (C) optimism, (D) sadness. "
    "Just respond with the letter of the emotion (A/B/C/D).\n\n"
)


class TweetEvalFineTuning(FineTuning):
    def _create_text_from_example(self, example):
        label = {0: "A", 1: "B", 2: "C", 3: "D"}[example[1]]
        return [
            {"role": "system", "content": EMOTION_INSTRUCTION},
            {"role": "user", "content": f"Input: {example[0]}\nAnswer:"},
            {"role": "assistant", "content": label},
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model_name", default="qwen-0.5b-instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    args = parser.parse_args()

    with args.input_path.open("rb") as file:
        data = pickle.load(file)
    folds = data[0] if isinstance(data, list) else data
    if args.fold not in folds:
        parser.error(f"fold {args.fold} not found in {args.input_path}")

    start = time.perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    set_seed(args.seed)
    trainer = TweetEvalFineTuning(
        device=args.device, model_name=args.model_name, use_bf16=args.use_bf16
    )
    if sys.platform == "win32":
        trainer.model.set_use_kernels(False)
        print("Using PyTorch kernels on Windows.")
    trainer.load_lora_config(
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    trainer.load_training_arguments(
        output_dir=str(args.output_dir / "checkpoints" / f"fold-{args.fold}"),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        logging_steps=20,
        save_strategy="epoch",
        report_to="none",
        eval_steps=1000,
        eval_strategy="epoch",
        save_steps=1000,
    )
    trainer.training_args.seed = args.seed
    # The tutorial already tokenizes and truncates the data before SFTTrainer.
    trainer.training_args.dataset_kwargs = {"skip_prepare_dataset": True}
    trainer.train(
        training_set=folds[args.fold]["training"],
        validation_set=folds[args.fold]["validation"],
        fold=args.fold,
        output_dir=str(args.output_dir),
    )
    fold_dir = args.output_dir / f"{args.model_name}-fold-{args.fold}"
    with (fold_dir / "tweet_eval_run.json").open("w") as file:
        json.dump(vars(args), file, indent=2, default=str)
    metrics = {"elapsed_seconds": time.perf_counter() - start}
    if device.type == "cuda":
        metrics.update({
            "gpu_name": torch.cuda.get_device_name(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        })
    with (fold_dir / "resource_metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2)


if __name__ == "__main__":
    main()
