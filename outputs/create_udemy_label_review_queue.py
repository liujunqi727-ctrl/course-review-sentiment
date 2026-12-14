"""Create a stratified manual audit queue from the Udemy training partition only."""
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "training_data_local_only" / "udemy_20261112"
OUTPUT = DATA / "manual_label_review_queue.csv"
LABELS = ["negative", "neutral", "positive"]
SAMPLE_PER_CLASS = 50
SEED = 20261211


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Review queue already exists: {OUTPUT}")
    train = pd.read_csv(DATA / "train.csv")
    required = {"text", "sentiment", "rating", "course"}
    missing = required.difference(train.columns)
    if missing:
        raise ValueError(f"Training split is missing columns: {sorted(missing)}")
    if not set(LABELS).issubset(set(train.sentiment)):
        raise ValueError("All three mapped labels must be present in the training split.")

    sampled = []
    for label in LABELS:
        group = train.loc[train.sentiment.eq(label)]
        if len(group) < SAMPLE_PER_CLASS:
            raise ValueError(f"Not enough training examples for {label}.")
        sampled.append(group.sample(n=SAMPLE_PER_CLASS, random_state=SEED))
    queue = pd.concat(sampled, ignore_index=True).sample(
        frac=1, random_state=SEED
    )
    queue = queue[["text", "course", "rating", "sentiment"]].rename(
        columns={"sentiment": "rating_derived_label"}
    )
    queue["reviewed_sentiment"] = ""
    queue["reviewer_notes"] = ""
    queue.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(
        f"Created {len(queue)} training-only audit rows: "
        f"{SAMPLE_PER_CLASS} per rating-derived class."
    )
    print(OUTPUT)
    print("Fill reviewed_sentiment using the review text, not the star rating.")


if __name__ == "__main__":
    main()
