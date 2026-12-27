"""Compare topic classifier models on eval/topics.csv: accuracy and speed.

    python eval/compare_classifiers.py
    python eval/compare_classifiers.py --save eval/RESULTS.md
"""

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from toolkit import tasks  # noqa: E402
from toolkit.config import MODELS  # noqa: E402

CANDIDATES = [MODELS["classify"], "cross-encoder/nli-MiniLM2-L6-H768"]


def read_examples():
    with open(ROOT / "eval" / "topics.csv", encoding="utf-8", newline="") as file:
        return [(row["text"], row["label"]) for row in csv.DictReader(file)]


def evaluate(examples, classify):
    """Return (accuracy, seconds per text, mistakes)."""
    labels = sorted({label for _, label in examples})
    mistakes = []
    started = time.perf_counter()
    for text, expected in examples:
        guess = classify(text, labels)
        if guess != expected:
            mistakes.append((text, expected, guess))
    seconds = (time.perf_counter() - started) / len(examples)
    return 1 - len(mistakes) / len(examples), seconds, mistakes


def main():
    parser = argparse.ArgumentParser(description="Compare topic classifier models.")
    parser.add_argument("--save", metavar="FILE", help="add the results to a Markdown file")
    args = parser.parse_args()

    examples = read_examples()
    table = ["| Model | Accuracy | Seconds per text |", "|---|---|---|"]
    details = []
    for name in CANDIDATES:
        def classify(text, labels, name=name):
            return tasks.classify_topic(text, labels, model=name)[0]["label"]

        classify("Warm up.", ["yes", "no"])  # load the model before the clock starts
        accuracy, seconds, mistakes = evaluate(examples, classify)
        table.append(f"| {name} | {accuracy:.0%} | {seconds:.2f} |")
        details += ["", f"Mistakes by {name}:", ""]
        details += [f"- {text} (expected {want}, got {got})" for text, want, got in mistakes] or ["- none"]

    report = "\n".join([f"# Topic classifier on {len(examples)} examples", "", *table, *details, ""])
    print(report)
    if args.save:
        with open(args.save, "a", encoding="utf-8") as file:
            file.write(report + "\n")


if __name__ == "__main__":
    main()
