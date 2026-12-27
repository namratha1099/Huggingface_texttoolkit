"""The tools. Each one is a plain function: text in, Python data out.

Nothing here knows about the web page, so these functions can also be used from
a script, a notebook or a test.
"""

import re

import torch

from .config import MODELS, SUMMARY_LENGTHS, TRANSLATION_MODELS
from .models import load


# ---------------------------------------------------------------- helpers

def _require(text, name="Text"):
    """Clean up the input, and stop early with a clear message if it is empty."""
    text = (text or "").strip()
    if not text:
        raise ValueError(f"{name} is empty.")
    return text


def split_sentences(text):
    """Split after . ! or ? followed by a space, and at line breaks."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def make_chunks(text, tokenizer, max_tokens):
    """Group sentences into chunks that fit in the model's input limit."""
    chunks, current, current_size = [], [], 0
    for sentence in split_sentences(text):
        size = len(tokenizer(sentence, add_special_tokens=False)["input_ids"])
        if current and current_size + size > max_tokens:
            chunks.append(" ".join(current))
            current, current_size = [], 0
        current.append(sentence)
        current_size += size
    if current:
        chunks.append(" ".join(current))
    return chunks


# ------------------------------------------------- tools built on pipelines

def analyze_sentiment(text):
    """Return [{'label': 'POSITIVE', 'score': 0.99}, ...], best label first."""
    text = _require(text)
    classifier = load("text-classification", MODELS["sentiment"])
    results = classifier([text], top_k=None, truncation=True)[0]
    return sorted(results, key=lambda item: item["score"], reverse=True)


def find_entities(text):
    """Find people (PER), organizations (ORG), locations (LOC) and other (MISC)."""
    text = _require(text)
    tagger = load("token-classification", MODELS["entities"])
    # Long text is read in overlapping windows (stride), so nothing is cut off.
    tagger.tokenizer.model_max_length = min(tagger.tokenizer.model_max_length, 512)
    found = tagger(text, aggregation_strategy="first", stride=64)
    return [
        {
            "text": text[item["start"] : item["end"]],
            "type": item["entity_group"],
            "score": float(item["score"]),
            "start": int(item["start"]),
            "end": int(item["end"]),
        }
        for item in found
    ]


def classify_topic(text, labels, model=None):
    """Score the text against labels you invent, with no training needed."""
    text = _require(text)
    # dict.fromkeys removes duplicates but keeps the order.
    labels = list(dict.fromkeys(label.strip() for label in labels if label.strip()))
    if len(labels) < 2:
        raise ValueError("Give at least two different labels.")
    classifier = load("zero-shot-classification", model or MODELS["classify"])
    result = classifier(text, candidate_labels=labels)
    return [
        {"label": label, "score": float(score)}
        for label, score in zip(result["labels"], result["scores"])
    ]


def generate_text(prompt, max_new_tokens=150, temperature=0.7):
    """Send one message to a small chat model and return its reply."""
    prompt = _require(prompt, "Prompt")
    generator = load("text-generation", MODELS["generate"])
    # Temperature 0 means "always take the most likely word" (no randomness).
    sampling = (
        {"do_sample": True, "temperature": temperature, "top_p": 0.9}
        if temperature > 0
        else {"do_sample": False}
    )
    result = generator(
        [{"role": "user", "content": prompt}],
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.1,
        **sampling,
    )
    # The result is the whole conversation. The last message is the reply.
    return result[0]["generated_text"][-1]["content"].strip()


# ------------------------- tools that use the tokenizer and model directly
# Transformers v5 has no ready-made pipeline for these, so we do each step
# ourselves: text -> tokens -> model -> tokens or scores -> text.

@torch.inference_mode()
def summarize(text, length="Medium"):
    """Summarize text. Long text is summarized chunk by chunk."""
    text = _require(text)
    min_tokens, max_tokens = SUMMARY_LENGTHS[length]
    tokenizer, model = load("seq2seq", MODELS["summarize"])

    summaries = []
    for chunk in make_chunks(text, tokenizer, max_tokens=450):
        # T5 models learned many tasks, so the prefix says which one we want.
        inputs = tokenizer(
            "summarize: " + chunk, return_tensors="pt", truncation=True, max_length=512
        )
        input_size = inputs["input_ids"].shape[1]
        output = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            # Do not force a long summary out of a short text.
            min_new_tokens=min(min_tokens, input_size // 3),
            num_beams=4,
            no_repeat_ngram_size=3,
        )
        summaries.append(tokenizer.decode(output[0], skip_special_tokens=True).strip())
    return " ".join(summaries)


@torch.inference_mode()
def translate(text, language):
    """Translate English into one of the TRANSLATION_MODELS languages."""
    text = _require(text)
    if language not in TRANSLATION_MODELS:
        raise ValueError(f"Unsupported language: {language}")
    tokenizer, model = load("seq2seq", TRANSLATION_MODELS[language])

    # These models were trained on single sentences, so translate one at a time
    # and keep the original line breaks.
    lines = []
    for line in text.splitlines():
        translated = []
        for sentence in split_sentences(line):
            inputs = tokenizer(
                sentence, return_tensors="pt", truncation=True, max_length=512
            )
            output = model.generate(**inputs, max_new_tokens=256)
            translated.append(tokenizer.decode(output[0], skip_special_tokens=True))
        lines.append(" ".join(translated))
    return "\n".join(lines)


@torch.inference_mode()
def answer_question(question, context, max_answer_tokens=30):
    """Find the part of the context that answers the question.

    The model does not write an answer. It scores every token as a possible
    start and end of the answer, and we pick the best valid pair.
    """
    question = _require(question, "Question")
    context = _require(context, "Context")
    tokenizer, model = load("question-answering", MODELS["answer"])

    # Long context becomes several overlapping windows.
    inputs = tokenizer(
        question,
        context,
        truncation="only_second",
        max_length=384,
        stride=128,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=True,
        return_tensors="pt",
    )
    offsets = inputs.pop("offset_mapping")
    inputs.pop("overflow_to_sample_mapping")
    output = model(**inputs)

    best = {"answer": "", "score": 0.0, "start": 0, "end": 0}
    for window in range(len(offsets)):
        # sequence_ids: 0 = question, 1 = context, None = special tokens.
        in_context = torch.tensor(
            [part == 1 for part in inputs.sequence_ids(window)]
        )
        # Tokens outside the context get minus infinity, so they cannot win.
        start = output.start_logits[window].masked_fill(~in_context, -torch.inf)
        end = output.end_logits[window].masked_fill(~in_context, -torch.inf)
        # pairs[i, j] = probability that the answer starts at i and ends at j.
        pairs = start.softmax(0).unsqueeze(1) * end.softmax(0).unsqueeze(0)
        # Keep only pairs where end >= start and the answer is not too long.
        pairs = pairs.triu().tril(max_answer_tokens - 1)
        score, position = pairs.flatten().max(0)
        if score.item() > best["score"]:
            first, last = divmod(position.item(), pairs.shape[1])
            start_char = offsets[window][first][0].item()
            end_char = offsets[window][last][1].item()
            best = {
                "answer": context[start_char:end_char],
                "score": score.item(),
                "start": start_char,
                "end": end_char,
            }
    return best


@torch.inference_mode()
def embed(texts):
    """Turn each text into a vector. Similar meanings give similar vectors."""
    tokenizer, model = load("embeddings", MODELS["search"])
    inputs = tokenizer(
        texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
    )
    token_vectors = model(**inputs).last_hidden_state
    # Mean pooling: average the token vectors, ignoring the padding.
    mask = inputs["attention_mask"].unsqueeze(-1)
    vectors = (token_vectors * mask).sum(1) / mask.sum(1)
    # With length-1 vectors, a dot product is the cosine similarity.
    return torch.nn.functional.normalize(vectors, dim=1)


def semantic_search(query, documents, top_k=3):
    """Rank documents by meaning. This is the "retrieval" step of RAG."""
    query = _require(query, "Query")
    documents = [doc.strip() for doc in documents if doc.strip()]
    if not documents:
        raise ValueError("Add at least one line to search.")
    vectors = embed([query] + documents)
    scores = vectors[1:] @ vectors[0]
    best = scores.topk(min(top_k, len(documents)))
    return [
        {"text": documents[index], "score": score}
        for score, index in zip(best.values.tolist(), best.indices.tolist())
    ]


def show_tokens(text, tool):
    """Show how the model behind a tool cuts the text into tokens."""
    text = _require(text)
    tokenizer = load("tokenizer", MODELS[tool])
    ids = tokenizer(text)["input_ids"]
    return [
        {"token": token, "id": token_id}
        for token, token_id in zip(tokenizer.convert_ids_to_tokens(ids), ids)
    ]
