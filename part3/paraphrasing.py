"""
Generates paraphrases of TweetEval test examples using DIPPER
to investigate paraphrastic robustness (Question 4b).

Multiple paraphrases are generated per tweet so that we can
also investigate majority voting and prediction agreement
in Question 5.
"""

import time
import argparse
import pickle
import json
import os
import random
from pathlib import Path

import nltk
from nltk.tokenize import sent_tokenize

import torch
import pandas as pd

from datasets import load_dataset
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    set_seed
)
from tqdm.auto import tqdm


# Paths and configuration
BASE_DIR = Path(__file__).resolve().parent

# Support placing the script in either part3/ or part3/utils/
if BASE_DIR.name == "utils":
    BASE_DIR = BASE_DIR.parent

DATA_DIR = BASE_DIR / "data"
ROBUSTNESS_DIR = DATA_DIR / "robustness"

SEED = 42

MODEL_NAME = "kalpeshk2011/dipper-paraphraser-xxl"

_NLTK_DATA = os.environ.get(
    "NLTK_DATA",
    str(BASE_DIR / "nltk_data")
)

if _NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DATA)


def setup_nltk():
    """Check that the required NLTK resources are available."""

    resources = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab"
    }

    for package, resource in resources.items():

        try:
            nltk.data.find(resource)

        except LookupError:
            nltk.download(
                package,
                download_dir=_NLTK_DATA,
                raise_on_error=True
            )


# DIPPER implementation adapted from Tutorial 3 and
# the implementation provided by the original authors:
# https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl

class DipperParaphraser:

    def __init__(self, model=MODEL_NAME, verbose=True):

        time1 = time.time()

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Run this script on a GPU node."
            )

        self.tokenizer = T5Tokenizer.from_pretrained(
            "google/t5-v1_1-xxl"
        )

        self.model = T5ForConditionalGeneration.from_pretrained(
            model,
            device_map="auto",
            torch_dtype=torch.float16
        )

        self.model.eval()

        if verbose:
            print(
                f"{model} loaded in "
                f"{time.time() - time1:.2f} seconds"
            )

    def paraphrase(
        self,
        input_text,
        lex_diversity,
        order_diversity,
        prefix="",
        sent_interval=3,
        **kwargs
    ):

        """Generate a paraphrase using DIPPER."""

        assert lex_diversity in [0, 20, 40, 60, 80, 100]
        assert order_diversity in [0, 20, 40, 60, 80, 100]

        lex_code = 100 - lex_diversity
        order_code = 100 - order_diversity

        input_text = " ".join(input_text.split())

        sentences = sent_tokenize(input_text)

        prefix = " ".join(
            prefix.replace("\n", " ").split()
        )

        output_text = ""

        for sent_idx in range(
            0, len(sentences), sent_interval
        ):

            curr_sent_window = " ".join(
                sentences[sent_idx:sent_idx + sent_interval]
            )

            final_input_text = (
                f"lexical = {lex_code}, "
                f"order = {order_code}"
            )

            if prefix:
                final_input_text += f" {prefix}"

            final_input_text += (
                f" <sent> {curr_sent_window} </sent>"
            )

            final_input = self.tokenizer(
                [final_input_text],
                return_tensors="pt"
            )

            device = (
                self.model.get_input_embeddings().weight.device
            )

            final_input = {
                k: v.to(device)
                for k, v in final_input.items()
            }

            with torch.inference_mode():

                outputs = self.model.generate(
                    **final_input,
                    **kwargs
                )

            outputs = self.tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True
            )

            prefix += " " + outputs[0]
            output_text += " " + outputs[0]

        return output_text.strip()


def prepare_paraphrases(
    num_samples_per_class=5,
    num_paraphrases=3,
    lex_diversity=40,
    order_diversity=20,
    top_p=0.75,
    max_length=512,
    seed=SEED,
    generation_seed=SEED,
    experiment_name="pilot"
):

    setup_nltk()

    # Separate randomness for sampling and generation
    rng = random.Random(seed)
    set_seed(generation_seed)

    # Load official TweetEval test set
    dataset = load_dataset(
        "cardiffnlp/tweet_eval", "emotion"
    )

    test_data = dataset["test"]

    label_names = test_data.features["label"].names

    assert label_names == [
        "anger", "joy", "optimism", "sadness"
    ]

    # Sample original tweets
    sampled_indices = []

    for label in range(len(label_names)):

        indices = [
            idx
            for idx, example in enumerate(test_data)
            if example["label"] == label
        ]

        rng.shuffle(indices)

        sampled_indices.extend(
            indices[:num_samples_per_class]
        )

    print("Selected original tweets:", len(sampled_indices))

    print(
        "Paraphrases to generate:",
        len(sampled_indices) * num_paraphrases
    )

    # Load paraphrasing model
    dp = DipperParaphraser()

    records = []

    output_dir = (
        ROBUSTNESS_DIR / "paraphrases" / experiment_name
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate paraphrases
    for idx in tqdm(
        sampled_indices,
        desc="Paraphrasing tweets"
    ):

        original_text = test_data[idx]["text"]
        label = test_data[idx]["label"]

        for paraphrase_id in range(num_paraphrases):

            paraphrased_text = dp.paraphrase(
                original_text,
                lex_diversity=lex_diversity,
                order_diversity=order_diversity,
                do_sample=True,
                top_p=top_p,
                max_length=max_length
            )

            records.append({
                "example_id": f"id_{idx}",
                "original_order_idx": idx,
                "paraphrase_id": paraphrase_id,
                "original_text": original_text,
                "paraphrased_text": paraphrased_text,
                "label": label,
                "emotion": label_names[label]
            })

        # Save intermediate results after each original tweet
        with open(
            output_dir / "checkpoint.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                records,
                f,
                indent=4,
                ensure_ascii=False
            )

    return records


def save_paraphrases(records, experiment_name="pilot"):

    output_dir = (
        ROBUSTNESS_DIR / "paraphrases" / experiment_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    paraphrase_df = pd.DataFrame(records)

    # Save CSV for notebook analysis
    paraphrase_df.to_csv(
        output_dir / "paraphrases.csv",
        index=False
    )

    # Save JSON
    with open(
        output_dir / "paraphrases.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            records,
            f,
            indent=4,
            ensure_ascii=False
        )

    # Save text-label pairs for classification
    generation_pairs = [
        (record["paraphrased_text"], record["label"])
        for record in records
    ]

    with open(
        output_dir / "paraphrases_for_generation.pkl",
        "wb"
    ) as f:

        pickle.dump(generation_pairs, f)

    print("\nParaphrases saved to:", output_dir)

    return paraphrase_df


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--num_samples_per_class",
        type=int,
        default=5
    )

    parser.add_argument(
        "--num_paraphrases",
        type=int,
        default=3
    )

    parser.add_argument(
        "--lex_diversity",
        type=int,
        default=40,
        choices=[0, 20, 40, 60, 80, 100]
    )

    parser.add_argument(
        "--order_diversity",
        type=int,
        default=20,
        choices=[0, 20, 40, 60, 80, 100]
    )

    parser.add_argument(
        "--top_p",
        type=float,
        default=0.75
    )

    parser.add_argument(
        "--max_length",
        type=int,
        default=512
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED
    )

    parser.add_argument(
        "--generation_seed",
        type=int,
        default=SEED
    )

    parser.add_argument(
        "--experiment_name",
        type=str,
        default="pilot"
    )

    args = parser.parse_args()

    if args.num_samples_per_class < 1:
        parser.error("num_samples_per_class must be positive")

    if args.num_paraphrases < 1:
        parser.error("num_paraphrases must be positive")

    output_dir = (
        ROBUSTNESS_DIR / "paraphrases" / args.experiment_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save experimental settings
    metadata = vars(args).copy()

    metadata["model"] = MODEL_NAME
    metadata["dataset"] = "cardiffnlp/tweet_eval"
    metadata["dataset_config"] = "emotion"
    metadata["split"] = "test"
    metadata["do_sample"] = True

    with open(output_dir / "metadata.json", "w") as f:

        json.dump(metadata, f, indent=4)

    start_time = time.time()

    records = prepare_paraphrases(
        num_samples_per_class=args.num_samples_per_class,
        num_paraphrases=args.num_paraphrases,
        lex_diversity=args.lex_diversity,
        order_diversity=args.order_diversity,
        top_p=args.top_p,
        max_length=args.max_length,
        seed=args.seed,
        generation_seed=args.generation_seed,
        experiment_name=args.experiment_name
    )

    paraphrase_df = save_paraphrases(
        records,
        experiment_name=args.experiment_name
    )

    # Save experiment information
    metadata["runtime_seconds"] = time.time() - start_time

    metadata["num_original_examples"] = int(
        paraphrase_df["example_id"].nunique()
    )

    metadata["total_paraphrases"] = len(paraphrase_df)

    with open(output_dir / "metadata.json", "w") as f:

        json.dump(metadata, f, indent=4)

    print("\nNumber of original examples:")
    print(paraphrase_df["example_id"].nunique())

    print("\nTotal paraphrases:")
    print(len(paraphrase_df))

    print("\nClass distribution:")
    print(paraphrase_df["emotion"].value_counts())

    print(
        "\nTotal runtime:",
        round(metadata["runtime_seconds"], 2),
        "seconds"
    )


if __name__ == "__main__":
    main()