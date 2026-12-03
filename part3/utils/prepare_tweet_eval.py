import argparse
import pickle
from pathlib import Path

from part2.classification import load_folds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    if args.folds < 2:
        parser.error("--folds must be at least 2")
    folds, _ = load_folds(k=args.folds, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        pickle.dump([folds], file)
    print(f"Saved {len(folds)} folds to {args.output}")


if __name__ == "__main__":
    main()
