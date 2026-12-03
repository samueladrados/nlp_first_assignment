import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


CONFIGURATIONS = {
    "base": {"num_train_epochs": 1, "learning_rate": 2e-4, "r": 8, "lora_alpha": 16},
    "epochs2": {"num_train_epochs": 2, "learning_rate": 2e-4, "r": 8, "lora_alpha": 16},
    "lr1e-4": {"num_train_epochs": 1, "learning_rate": 1e-4, "r": 8, "lora_alpha": 16},
    "rank16": {"num_train_epochs": 1, "learning_rate": 2e-4, "r": 16, "lora_alpha": 32},
}


def candidate_experiments(results, name, fold):
    candidates = []
    if fold == 0:
        candidates.append(results / name)
    if name == "epochs2" and fold != 0:
        candidates.append(results / "cv-epochs2")
    candidates.append(results / "cv-all" / name)
    return candidates


def find_completed_run(results, name, fold, folds_path, batch_size):
    expected = {
        **CONFIGURATIONS[name], "model_name": "qwen-0.5b-instruct",
        "fold": fold, "seed": 0, "use_bf16": True, "lora_dropout": 0.05,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
    }
    for experiment in candidate_experiments(results, name, fold):
        fold_dir = experiment / f"qwen-0.5b-instruct-fold-{fold}"
        config_path = fold_dir / "tweet_eval_run.json"
        if not config_path.is_file():
            continue
        with config_path.open(encoding="utf-8") as file:
            config = json.load(file)
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Existing training configuration does not match: {config_path}")
        if Path(config["input_path"]).resolve() != folds_path.resolve():
            raise ValueError(f"Existing training used a different folds path: {config_path}")
        if not (fold_dir / "lora-adapter" / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing adapter: {fold_dir}")
        if not (fold_dir / "trainer_log_history.json").is_file():
            raise FileNotFoundError(f"Missing training history: {fold_dir}")
        return experiment
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--configurations", nargs="+", choices=list(CONFIGURATIONS),
                        default=list(CONFIGURATIONS))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if len(set(args.configurations)) != len(args.configurations):
        parser.error("--configurations must not contain duplicates")

    folds_path = args.input_path.resolve()
    if not folds_path.is_file():
        raise FileNotFoundError(f"Folds not found: {folds_path}")
    results = args.results_dir.resolve()
    results.mkdir(parents=True, exist_ok=True)
    lock = results / ".tweet-eval-cv.lock"
    cancel = results / ".tweet-eval-cv-cancel"
    if cancel.exists():
        raise FileExistsError(f"Cancellation marker already exists: {cancel}")
    with lock.open("x", encoding="utf-8") as file:
        file.write(str(os.getpid()))

    def run(command):
        if cancel.exists():
            return False
        subprocess.run(command, check=True)
        return not cancel.exists()

    try:
        for fold in range(5):
            for name in args.configurations:
                experiment = find_completed_run(results, name, fold, folds_path, args.batch_size)
                if experiment is None:
                    experiment = results / "cv-all" / name
                    fold_dir = experiment / f"qwen-0.5b-instruct-fold-{fold}"
                    checkpoint = experiment / "checkpoints" / f"fold-{fold}"
                    if fold_dir.exists() or checkpoint.exists():
                        raise FileExistsError(
                            f"Incomplete {name} fold {fold}; inspect {experiment} before retrying."
                        )
                    config = CONFIGURATIONS[name]
                    print(f"Fold {fold}, {name}: training.", flush=True)
                    command = [
                        sys.executable, "-u", "-m", "part3.utils.fine_tuning_tweet_eval",
                        "--input_path", str(folds_path), "--output_dir", str(experiment),
                        "--fold", str(fold), "--seed", "0",
                        "--per_device_train_batch_size", str(args.batch_size),
                        "--per_device_eval_batch_size", str(args.batch_size),
                    ]
                    for key, value in config.items():
                        command.extend([f"--{key}", str(value)])
                    if not run(command):
                        print("Cancelled after the current stage.", flush=True)
                        return 130
                else:
                    print(f"Fold {fold}, {name}: using existing training run.", flush=True)

                prediction_dir = experiment / f"qwen-0.5b-instruct-fold-{fold}"
                prediction_path = prediction_dir / "validation_predictions.json"
                if prediction_path.is_file():
                    if not (prediction_dir / "prediction_run.json").is_file():
                        raise FileNotFoundError(f"Missing prediction metadata: {prediction_dir}")
                    print(f"Fold {fold}, {name}: using existing predictions.", flush=True)
                else:
                    print(f"Fold {fold}, {name}: generating predictions.", flush=True)
                    if not run([
                        sys.executable, "-u", "-m", "part3.utils.predict_tweet_eval",
                        "--input_path", str(folds_path), "--experiment_dir", str(experiment),
                        "--fold", str(fold), "--batch_size", str(args.batch_size),
                        "--model_type", "adapter", "--seed", "0",
                    ]):
                        print("Cancelled after the current stage.", flush=True)
                        return 130

            for model_type in ("zero-shot", "few-shot"):
                directory = results / "q1-baselines" / model_type
                prediction_dir = directory / f"qwen-0.5b-instruct-fold-{fold}"
                prediction_path = prediction_dir / "validation_predictions.json"
                if prediction_path.is_file():
                    if not (prediction_dir / "prediction_run.json").is_file():
                        raise FileNotFoundError(f"Missing prediction metadata: {prediction_dir}")
                    print(f"Fold {fold}, {model_type}: using existing predictions.", flush=True)
                else:
                    print(f"Fold {fold}: generating Question 1 {model_type} predictions.", flush=True)
                    if not run([
                        sys.executable, "-u", "-m", "part3.utils.generate",
                        "--tweet-eval-compat", "--input_path", str(folds_path),
                        "--output_path", str(directory),
                        "--fold", str(fold), "--batch_size", str(args.batch_size),
                        "--instruction_type", "0-shot" if model_type == "zero-shot" else "few-shot",
                        "--instruction_id", "0", "--num_examples_per_class", "1",
                        "--model_name", "qwen-0.5b-instruct", "--seed", "0",
                    ]):
                        print("Cancelled after the current stage.", flush=True)
                        return 130
        print("All requested configurations and five folds completed.", flush=True)
        return 0
    finally:
        lock.unlink()
        if cancel.exists():
            cancel.unlink()


if __name__ == "__main__":
    sys.exit(main())
