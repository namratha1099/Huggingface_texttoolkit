import pytest
import torch

from toolkit import config, samples, tasks
from toolkit.models import load

LONG_TEXT = " ".join([samples.ARTICLE] * 4)


def test_split_sentences():
    assert tasks.split_sentences("Hi there. How are you?\nFine!") == [
        "Hi there.", "How are you?", "Fine!"]


def test_chunks_fit_and_lose_nothing(tiny_models):
    tokenizer, _ = load("seq2seq", tiny_models[0]["summarize"])
    chunks = tasks.make_chunks(LONG_TEXT, tokenizer, max_tokens=450)
    assert len(chunks) > 1
    assert " ".join(chunks) == LONG_TEXT
    for chunk in chunks:
        assert len(tokenizer(chunk, add_special_tokens=False)["input_ids"]) <= 450


@pytest.mark.parametrize("text", [samples.SENTIMENT, LONG_TEXT])
def test_sentiment(text):
    results = tasks.analyze_sentiment(text)
    assert {r["label"] for r in results} == {"POSITIVE", "NEGATIVE"}
    assert results[0]["score"] >= results[1]["score"]
    assert sum(r["score"] for r in results) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("text", [samples.ENTITIES, LONG_TEXT])
def test_entities_point_at_the_right_text(text):
    for entity in tasks.find_entities(text):
        assert text[entity["start"]:entity["end"]] == entity["text"]


def test_classify():
    results = tasks.classify_topic(samples.TOPIC, ["sports", " cooking ", "sports", ""])
    assert {r["label"] for r in results} == {"sports", "cooking"}
    with pytest.raises(ValueError):
        tasks.classify_topic(samples.TOPIC, ["sports", "sports"])


@pytest.mark.parametrize("text", [samples.ARTICLE, LONG_TEXT, "Hi."])
@pytest.mark.parametrize("length", ["Short", "Long"])
def test_summarize(text, length):
    assert isinstance(tasks.summarize(text, length), str)


def test_translate_keeps_lines():
    assert tasks.translate("Good morning.\n\nHow are you?", "Hindi").count("\n") == 2
    with pytest.raises(ValueError):
        tasks.translate("Hello", "Klingon")


@pytest.mark.parametrize("context", [samples.ARTICLE, LONG_TEXT, "Paris."])
def test_answer_comes_from_context(context):
    result = tasks.answer_question(samples.QUESTION, context)
    assert result["answer"]
    assert context[result["start"]:result["end"]] == result["answer"]
    assert 0 < result["score"] <= 1


def test_answer_picks_the_highest_scoring_span(tiny_models, monkeypatch):
    """Force the model to favor one word and check that we return that word."""
    tokenizer, model = load("question-answering", tiny_models[0]["answer"])
    context = "The librarian was Eratosthenes of Cyrene."
    start_char = context.index("Eratosthenes")
    end_char = start_char + len("Eratosthenes")
    encoded = tokenizer("Who?", context, return_offsets_mapping=True)
    start_logits = torch.zeros(1, len(encoded["input_ids"]))
    end_logits = start_logits.clone()
    start_logits[0, encoded.char_to_token(start_char, sequence_index=1)] = 20
    end_logits[0, encoded.char_to_token(end_char - 1, sequence_index=1)] = 20
    start_logits[0, 0] = end_logits[0, 0] = 99  # [CLS] must never win

    class Output:
        pass

    Output.start_logits, Output.end_logits = start_logits, end_logits
    monkeypatch.setattr(tasks, "load", lambda *_: (tokenizer, lambda **_: Output))
    result = tasks.answer_question("Who?", context)
    assert result["answer"] == "Eratosthenes"
    assert result["score"] > 0.99


def test_embeddings_ignore_padding():
    alone = tasks.embed(["short text"])[0]
    padded = tasks.embed(["short text", "a much longer text " * 5])[0]
    assert torch.allclose(alone, padded, atol=1e-5)
    assert alone.norm().item() == pytest.approx(1, abs=1e-5)


def test_search_puts_exact_match_first():
    documents = samples.DOCUMENTS.splitlines()
    results = tasks.semantic_search(documents[2], documents, top_k=2)
    assert len(results) == 2
    assert results[0]["text"] == documents[2]
    assert results[0]["score"] == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("temperature", [0, 0.7])
def test_generate(temperature):
    assert isinstance(tasks.generate_text("Hello", 10, temperature), str)


@pytest.mark.parametrize("tool", list(config.MODELS))
def test_show_tokens(tool):
    tokens = tasks.show_tokens("Hi", tool)
    # The tiny tokenizer cuts words into letters and adds a start and an end token.
    assert [t["token"] for t in tokens] == ["[CLS]", "h", "##i", "[SEP]"]
    assert all(isinstance(t["id"], int) for t in tokens)


@pytest.mark.parametrize("call", [
    lambda: tasks.analyze_sentiment("  "),
    lambda: tasks.summarize(""),
    lambda: tasks.find_entities(None),
    lambda: tasks.answer_question("", "context"),
    lambda: tasks.translate("", "Hindi"),
    lambda: tasks.semantic_search("query", ["", " "]),
    lambda: tasks.generate_text(""),
    lambda: tasks.show_tokens("", "search"),
])
def test_empty_input_is_rejected(call):
    with pytest.raises(ValueError):
        call()
