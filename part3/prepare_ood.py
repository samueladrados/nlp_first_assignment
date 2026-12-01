"""
Loads GoEmotions, filters the relevant single-label examples,
maps its labels to TweetEval, and saves all eligible examples
for out-of-domain evaluation.

"""

import pickle
from pathlib import Path

import pandas as pd
from datasets import load_dataset


BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
ROBUSTNESS_DIR = DATA_DIR / "robustness"

SEED = 42


def prepare_ood_data():

    # Original dataset
    dataset = load_dataset(
        "cardiffnlp/tweet_eval", "emotion"
    )

    train_data = dataset["train"]
    test_data = dataset["test"]

    label_names = train_data.features["label"].names

    label2id = {
        name: i
        for i, name in enumerate(label_names)
    }

    # OOD dataset
    ood_dataset = load_dataset(
        "google-research-datasets/go_emotions",
        "simplified"
    )

    ood_test = ood_dataset["test"]

    ood_label_names = (
        ood_test.features["labels"].feature.names
    )

    records = []

    for idx, example in enumerate(ood_test):

        # Keep single-label examples
        if len(example["labels"]) != 1:
            continue

        emotion = ood_label_names[
            example["labels"][0]
        ]

        # Keep only TweetEval emotions
        if emotion not in label2id:
            continue

        records.append({
            "example_id": f"ood_{idx}",
            "text": example["text"],
            "label": label2id[emotion],
            "emotion": emotion
        })

    ood_df = pd.DataFrame(records)

    print("Filtered class distribution:")
    print(ood_df["emotion"].value_counts())

   # Retain all eligible examples and shuffle
    ood_df = ood_df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    return ood_df, train_data, test_data

def save_ood_data(ood_df, train_data):

    ROBUSTNESS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # General CSV format
    ood_df.to_csv(
        ROBUSTNESS_DIR / "ood.csv",
        index=False
    )

    # Tutorial-compatible dataset format
    training_pairs = list(
        zip(
            train_data["text"],
            train_data["label"]
        )
    )

    evaluation_pairs = list(
        zip(
            ood_df["text"],
            ood_df["label"]
        )
    )

    ood_data = [{
        0: {
            "training": training_pairs,
            "validation": evaluation_pairs
        }
    }]

    with open(DATA_DIR / "ood_set.pkl", "wb") as f:
        pickle.dump(ood_data, f)


def main():

    ood_df, train_data, test_data = prepare_ood_data()

    save_ood_data(ood_df, train_data)

    print("\nFinal OOD dataset:")
    print(ood_df["emotion"].value_counts())

    print("\nDataset size:", len(ood_df))
    print("\nOOD dataset saved successfully.")


if __name__ == "__main__":
    main()