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

import nltk
from nltk.tokenize import sent_tokenize
import torch
import pandas as pd
from transformers import T5Tokenizer, T5ForConditionalGeneration
from pathlib import Path
from datasets import load_dataset
from transformers import set_seed

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

ROBUSTNESS_DIR = DATA_DIR / "robustness"

SEED = 42

_NLTK_DATA = os.environ.get(
    "NLTK_DATA",
    str(BASE_DIR / "nltk_data")
)

if _NLTK_DATA not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DATA)

#This coding block for the DipperParaphraser class is borrowed by the authors of the original paper as the suggested
#method to use their model. See https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl for more details.
class DipperParaphraser(object):
    def __init__(self, model="kalpeshk2011/dipper-paraphraser-xxl", verbose=True):
        time1 = time.time()
        self.tokenizer = T5Tokenizer.from_pretrained('google/t5-v1_1-xxl')
        self.model = T5ForConditionalGeneration.from_pretrained(model, device_map="auto", torch_dtype=torch.float16)
        if verbose:
            print(f"{model} model loaded in {time.time() - time1}")
        self.model.eval()

    def paraphrase(self, input_text, lex_diversity, order_diversity, prefix="", sent_interval=3, **kwargs):
        """Paraphrase a text using the DIPPER model.

        Args:
            input_text (str): The text to paraphrase. Make sure to mark the sentence to be paraphrased between <sent> and </sent> blocks, keeping space on either side.
            lex_diversity (int): The lexical diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
            order_diversity (int): The order diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
            **kwargs: Additional keyword arguments like top_p, top_k, max_length.
        """
        assert lex_diversity in [0, 20, 40, 60, 80, 100], "Lexical diversity must be one of 0, 20, 40, 60, 80, 100."
        assert order_diversity in [0, 20, 40, 60, 80, 100], "Order diversity must be one of 0, 20, 40, 60, 80, 100."

        lex_code = int(100 - lex_diversity)
        order_code = int(100 - order_diversity)

        input_text = " ".join(input_text.split())
        sentences = sent_tokenize(input_text)
        prefix = " ".join(prefix.replace("\n", " ").split())
        output_text = ""

        for sent_idx in range(0, len(sentences), sent_interval):
            curr_sent_window = " ".join(sentences[sent_idx:sent_idx + sent_interval])
            final_input_text = f"lexical = {lex_code}, order = {order_code}"
            if prefix:
                final_input_text += f" {prefix}"
            final_input_text += f" <sent> {curr_sent_window} </sent>"

            final_input = self.tokenizer([final_input_text], return_tensors="pt")
            final_input = {k: v.to(self.model.device) for k, v in final_input.items()}

            with torch.inference_mode():
                outputs = self.model.generate(**final_input, **kwargs)
            outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            prefix += " " + outputs[0]
            output_text += " " + outputs[0]

        return output_text

def prepare_paraphrases(
    num_samples_per_class=5,
    num_paraphrases=3,
    lex_diversity=40,
    order_diversity=20,
    top_p=0.75,
    seed=42
):

    set_seed(seed)

    # Load TweetEval test set
    dataset = load_dataset(
        "cardiffnlp/tweet_eval", "emotion"
    )

    test_data = dataset["test"]

    label_names = test_data.features["label"].names

    # Load paraphrasing model
    dp = DipperParaphraser()

    records = []

    for label in range(len(label_names)):

        # Find examples belonging to this emotion
        indices = [
            idx
            for idx, example in enumerate(test_data)
            if example["label"] == label
        ]

        # Sample original tweets
        sampled_indices = random.sample(
            indices,
            min(num_samples_per_class, len(indices))
        )

        for idx in sampled_indices:

            original_text = test_data[idx]["text"]

            # Generate multiple paraphrases
            for paraphrase_id in range(num_paraphrases):

                paraphrased_text = dp.paraphrase(
                    original_text,
                    lex_diversity=lex_diversity,
                    order_diversity=order_diversity,
                    do_sample=True,
                    top_p=top_p,
                    max_length=512
                ).strip()

                records.append({
                    "example_id": f"id_{idx}",
                    "original_order_idx": idx,
                    "paraphrase_id": paraphrase_id,
                    "original_text": original_text,
                    "paraphrased_text": paraphrased_text,
                    "label": label,
                    "emotion": label_names[label]
                })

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

    # Save CSV for analysis
    paraphrase_df.to_csv(
        output_dir / "paraphrases.csv",
        index=False
    )

    # Save JSON
    with open(output_dir / "paraphrases.json", "w") as f:
        json.dump(records, f, indent=4, ensure_ascii=False)

    # Save text-label pairs for classification
    generation_pairs = list(
        zip(
            paraphrase_df["paraphrased_text"],
            paraphrase_df["label"]
        )
    )

    with open(
        output_dir / "paraphrases_for_generation.pkl",
        "wb"
    ) as f:
        pickle.dump(generation_pairs, f)

    print("Paraphrases saved to:", output_dir)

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
        default=40
    )

    parser.add_argument(
        "--order_diversity",
        type=int,
        default=20
    )

    parser.add_argument(
        "--top_p",
        type=float,
        default=0.75
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--experiment_name",
        type=str,
        default="pilot"
    )

    args = parser.parse_args()

    records = prepare_paraphrases(
        num_samples_per_class=args.num_samples_per_class,
        num_paraphrases=args.num_paraphrases,
        lex_diversity=args.lex_diversity,
        order_diversity=args.order_diversity,
        top_p=args.top_p,
        seed=args.seed
    )

    paraphrase_df = save_paraphrases(
        records,
        experiment_name=args.experiment_name
    )
    

    print("\nNumber of original examples:")
    print(paraphrase_df["example_id"].nunique())

    print("\nTotal paraphrases:")
    print(len(paraphrase_df))

    print("\nClass distribution:")
    print(paraphrase_df["emotion"].value_counts())


if __name__ == "__main__":
    main()
