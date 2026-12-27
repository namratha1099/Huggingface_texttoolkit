from collections import Counter

from eval.compare_classifiers import evaluate, read_examples


def test_examples_are_balanced_and_unique():
    examples = read_examples()
    assert len({text for text, _ in examples}) == len(examples) == 40
    assert set(Counter(label for _, label in examples).values()) == {10}


def test_evaluate_counts_correct_answers():
    examples = [("a", "sports"), ("b", "cooking"), ("c", "sports"), ("d", "sports")]
    accuracy, _, mistakes = evaluate(examples, lambda text, labels: "sports")
    assert accuracy == 0.75
    assert mistakes == [("b", "cooking", "sports")]
