"""Run every tool once with the real models and print the results.

    python scripts/check_models.py                    print only
    python scripts/check_models.py --save RESULTS.md  also write a Markdown file

The first run downloads about 2 GB of models.
"""

import argparse
import sys
import time
from pathlib import Path

# Let Python find the toolkit folder when this file is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolkit import samples, tasks  # noqa: E402

CHECKS = [
    ("Sentiment", samples.SENTIMENT, lambda: tasks.analyze_sentiment(samples.SENTIMENT)),
    ("Summarizer", "The Library of Alexandria sample", lambda: tasks.summarize(samples.ARTICLE, "Short")),
    ("Name finder", samples.ENTITIES, lambda: [(e["text"], e["type"]) for e in tasks.find_entities(samples.ENTITIES)]),
    ("Question answering", samples.QUESTION, lambda: tasks.answer_question(samples.QUESTION, samples.ARTICLE)["answer"]),
    ("Topic classifier", samples.TOPIC, lambda: tasks.classify_topic(samples.TOPIC, samples.LABELS.split(","))[0]),
    ("Translator (Hindi)", samples.TRANSLATE, lambda: tasks.translate(samples.TRANSLATE, "Hindi")),
    ("Semantic search", samples.QUERY, lambda: tasks.semantic_search(samples.QUERY, samples.DOCUMENTS.splitlines())[0]),
    ("Text generator", samples.PROMPT, lambda: tasks.generate_text(samples.PROMPT, 80, temperature=0)),
]


def main():
    parser = argparse.ArgumentParser(description="Run every tool once with the real models.")
    parser.add_argument("--save", metavar="FILE", help="write the results to a Markdown file")
    args = parser.parse_args()

    # Windows terminals may not use UTF-8, which Hindi text needs.
    sys.stdout.reconfigure(encoding="utf-8")

    report, failures = ["# Results from the real models", ""], 0
    for name, sample, check in CHECKS:
        started = time.perf_counter()
        try:
            result = check()
            status = "OK"
        except Exception as error:  # keep going, so one failure shows all the others
            result, status = f"{type(error).__name__}: {error}", "FAILED"
            failures += 1
        seconds = time.perf_counter() - started
        print(f"[{status}] {name} ({seconds:.1f}s, including loading)\n    {result}\n")
        report += [f"## {name}", "", f"**Input:** {sample}", "", f"**Output:** {result}", ""]

    if args.save:
        Path(args.save).write_text("\n".join(report), encoding="utf-8")
        print(f"Saved to {args.save}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
