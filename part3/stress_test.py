"""
Creates a stress-test dataset with distracting emotional
cues for Question 4.3
"""

import pickle
from pathlib import Path

import pandas as pd
from datasets import load_dataset


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ROBUSTNESS_DIR = DATA_DIR / "robustness"

SEED = 42
N_PER_CLASS = 100

DISTRACTORS = {
    "anger": "Some people are feeling angry and frustrated.",
    "joy": "Some people are feeling happy and excited.",
    "optimism": "Some people are hopeful about the future.",
    "sadness": "Some people are feeling sad and miserable."
}

def prepare_stress_test():

    dataset = load_dataset(
        "cardiffnlp/tweet_eval", "emotion"
    )

    train_data = dataset["train"]
    test_data = dataset["test"]

    label_names = test_data.features["label"].names

    test_df = test_data.to_pandas()

    test_df["original_order_idx"] = test_df.index

    test_df["emotion"] = test_df["label"].map(
        dict(enumerate(label_names))
    )

    # Sample examples from each emotion
    sampled_df = pd.concat([
        group.sample(
            n=min(N_PER_CLASS, len(group)),
            random_state=SEED
        )
        for _, group in test_df.groupby("emotion")
    ], ignore_index=True)

    records = []

    for _, row in sampled_df.iterrows():

        original_emotion = row["emotion"]
        original_text = row["text"]
        idx = row["original_order_idx"]

        for distractor_emotion, prefix in DISTRACTORS.items():

            # Skip distractors matching the original emotion
            if distractor_emotion == original_emotion:
                continue

            modified_text = f"{prefix} {original_text}"

            records.append({
                "example_id": f"id_{idx}",
                "original_order_idx": idx,
                "original_text": original_text,
                "modified_text": modified_text,
                "label": row["label"],
                "emotion": original_emotion,
                "distractor_emotion": distractor_emotion
            })

    stress_df = pd.DataFrame(records)

    return stress_df, train_data

def save_stress_test(stress_df, train_data):

    output_dir = ROBUSTNESS_DIR / "stress_test"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    stress_df.to_csv(
        output_dir / "stress_test.csv",
        index=False
    )

    training_pairs = list(zip(
        train_data["text"],
        train_data["label"]
    ))

    evaluation_pairs = list(zip(
        stress_df["modified_text"],
        stress_df["label"]
    ))

    stress_data = [{
        0: {
            "training": training_pairs,
            "validation": evaluation_pairs
        }
    }]

    with open(DATA_DIR / "stress_test.pkl", "wb") as f:
        pickle.dump(stress_data, f)

    print("Stress-test dataset saved successfully.")

def main():

    stress_df, train_data = prepare_stress_test()

    save_stress_test(stress_df, train_data)

    print("Original examples:",
          stress_df["example_id"].nunique())

    print("Modified examples:", len(stress_df))

    print("\nClass distribution:")
    print(stress_df["emotion"].value_counts())


if __name__ == "__main__":
    main()
