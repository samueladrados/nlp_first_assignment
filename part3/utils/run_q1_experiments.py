import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import re
import shlex
import subprocess
import sys
import uuid
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from sklearn.metrics import f1_score

from part3.utils.generate import build_q1_instruction
from part3.utils.predict_tweet_eval import parse_emotion


def load_experiments(script_path):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model_name", default="qwen-0.5b-instruct",
                        choices=["qwen-0.5b-instruct", "llama-1b-instruct", "llama-3b-instruct"])
    parser.add_argument("--instruction_type", required=True, choices=["0-shot", "few-shot"])
    parser.add_argument("--instruction_id", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--num_examples_per_class", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shuffle_examples", action="store_true")
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    experiments = {}
    for line in script_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("run ") or line.startswith("run ()"):
            continue
        parts = shlex.split(line)
        name = parts[1]
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) or name.endswith(".") or name in experiments:
            raise ValueError(f"Invalid or duplicate experiment name: {name}")
        experiments[name] = (parts[2:], parser.parse_args(parts[2:]))
    if not experiments:
        raise ValueError(f"No experiments found in {script_path}")
    return experiments


def output_directory(results, name):
    if name == "qwen_zero_shot_basic":
        return results / "q1-baselines" / "zero-shot"
    if name == "qwen_few_shot_1_per_class":
        return results / "q1-baselines" / "few-shot"
    return results / "q1-experiments" / name


def validate_fold(directory, fold, data, config, batch_size):
    fold_dir = directory / f"{config.model_name}-fold-{fold}"
    prediction_path = fold_dir / "validation_predictions.json"
    metadata_path = fold_dir / "prediction_run.json"
    if not prediction_path.exists() and not metadata_path.exists():
        return None
    if not prediction_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Incomplete prediction output; inspect {fold_dir}")
    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)
    instruction, indices = build_q1_instruction(
        data["training"], config.instruction_type, config.instruction_id, config.seed,
        config.num_examples_per_class, config.shuffle_examples,
    )
    expected = {
        "model_type": config.instruction_type, "model_name": config.model_name,
        "fold": fold, "seed": config.seed, "batch_size": batch_size,
        "max_new_tokens": 4, "instruction": instruction, "instruction_id": config.instruction_id,
        "few_shot_training_indices": indices, "num_examples_per_class": config.num_examples_per_class,
        "shuffle_examples": config.shuffle_examples, "do_sample": config.do_sample,
        "temperature": config.temperature, "top_p": config.top_p, "parser": "strict", "retries": 0,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Prediction settings do not match: {metadata_path}")
    with prediction_path.open(encoding="utf-8") as file:
        predictions = json.load(file)
    examples = data["validation"]
    if not isinstance(predictions, dict) or set(predictions) != {str(i) for i in range(len(examples))}:
        raise ValueError(f"Incorrect number or indices of predictions: {prediction_path}")
    gold, predicted = [], []
    for index, (text, label) in enumerate(examples):
        record = predictions[str(index)]
        if record["sentence"] != text or record["label"] != label:
            raise ValueError(f"Validation example mismatch at {index}: {prediction_path}")
        pred = record["predicted_label"]
        if type(pred) is not int or pred not in (-1, 0, 1, 2, 3):
            raise ValueError(f"Invalid class at {index}: {prediction_path}")
        if parse_emotion(record["generated_string"]) != pred:
            raise ValueError(f"Generated response and class disagree at {index}: {prediction_path}")
        gold.append(label)
        predicted.append(pred)
    return {
        "fold": fold, "macro_f1": f1_score(gold, predicted, labels=[0, 1, 2, 3],
                                           average="macro", zero_division=0),
        "invalid": predicted.count(-1), "count": len(gold),
    }


def export_predictions(results, folds_path, experiments, folds, batch_size, llama_batch_size,
                       allow_partial=False):
    summaries = []
    files = []
    missing = []
    for name, (_, config) in experiments.items():
        directory = output_directory(results, name)
        fold_batch_size = llama_batch_size if config.model_name.startswith("llama-") else batch_size
        for fold in range(5):
            summary = validate_fold(directory, fold, folds[fold], config, fold_batch_size)
            if summary is None:
                if not allow_partial:
                    raise FileNotFoundError(f"Missing {name}, fold {fold}; cannot export an incomplete comparison")
                missing.append({"experiment": name, "fold": fold})
                continue
            summaries.append({"experiment": name, "model": config.model_name, **summary})
            folder = directory / f"{config.model_name}-fold-{fold}"
            for filename in ("validation_predictions.json", "prediction_run.json"):
                files.append((folder / filename, f"{name}/fold-{fold}/{filename}"))

    if not summaries:
        raise ValueError("No completed predictions are available to export.")
    manifest = {
        "folds_sha256": hashlib.sha256(folds_path.read_bytes()).hexdigest(),
        "folds": 5, "experiments": len(experiments),
        "complete": not missing, "completed_folds": len(summaries), "missing": missing,
        "qwen_batch_size": batch_size, "llama_batch_size": llama_batch_size,
        "labels": {"0": "anger", "1": "joy", "2": "optimism", "3": "sadness", "-1": "invalid"},
        "source": "TweetEval training split; validation examples are out-of-fold predictions.",
        "protocol": "Strict parser, no retries, maximum four new tokens; sampling settings are in each metadata file.",
    }
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=["experiment", "model", "fold", "macro_f1", "invalid", "count"])
    writer.writeheader()
    writer.writerows(summaries)
    export_dir = results / "q1-export"
    export_dir.mkdir(parents=True, exist_ok=True)
    archive_path = export_dir / f"q1-predictions-{uuid.uuid4().hex[:12]}.zip"
    with archive_path.open("xb") as file:
        with ZipFile(file, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, indent=2))
            archive.writestr("fold_scores.csv", table.getvalue())
            for source, target in files:
                archive.write(source, arcname=target)
    with ZipFile(archive_path) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Corrupt archive member: {corrupt}")
    print(f"Shareable predictions: {archive_path}", flush=True)
    if missing:
        print(f"Partial export: {len(summaries)} completed, {len(missing)} missing experiment/fold pairs.", flush=True)
    return archive_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--llama_batch_size", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1 or args.llama_batch_size < 1:
        parser.error("--batch_size and --llama_batch_size must be positive")
    folds_path = args.input_path.resolve()
    with folds_path.open("rb") as file:
        data = pickle.load(file)
    folds = data[0] if isinstance(data, list) else data
    if set(folds) != set(range(5)):
        raise ValueError("Expected exactly folds 0 through 4.")
    results = args.results_dir.resolve()
    results.mkdir(parents=True, exist_ok=True)
    experiments = load_experiments(Path(__file__).resolve().parents[1] / "generate-q1.sh")
    lock = results / ".tweet-eval-cv.lock"
    cancel = results / ".tweet-eval-q1-cancel"
    if cancel.exists():
        raise FileExistsError(f"Cancellation marker already exists: {cancel}")
    with lock.open("x", encoding="utf-8") as file:
        file.write(str(os.getpid()))
    try:
        total = len(experiments) * 5
        step = 0
        for name, (options, config) in experiments.items():
            directory = output_directory(results, name)
            fold_batch_size = args.llama_batch_size if config.model_name.startswith("llama-") else args.batch_size
            for fold in range(5):
                step += 1
                if cancel.exists():
                    print("Cancelled after the current fold.", flush=True)
                    return 130
                existing = validate_fold(directory, fold, folds[fold], config, fold_batch_size)
                if existing is not None:
                    print(f"[{step}/{total}] {name}, fold {fold}: reusing predictions.", flush=True)
                    continue
                print(f"[{step}/{total}] {name}, fold {fold}: generating predictions.", flush=True)
                command = [
                    sys.executable, "-u", "-m", "part3.utils.generate", "--tweet-eval-compat",
                    "--input_path", str(folds_path), "--output_path", str(directory),
                    "--fold", str(fold), "--batch_size", str(fold_batch_size), *options,
                ]
                subprocess.run(command, check=True)
                if validate_fold(directory, fold, folds[fold], config, fold_batch_size) is None:
                    raise RuntimeError(f"Prediction output was not created: {name}, fold {fold}")
        if cancel.exists():
            print("Cancelled after the current fold.", flush=True)
            return 130
        export_predictions(results, folds_path, experiments, folds, args.batch_size, args.llama_batch_size)
        return 0
    finally:
        lock.unlink()
        if cancel.exists():
            cancel.unlink()


if __name__ == "__main__":
    sys.exit(main())
