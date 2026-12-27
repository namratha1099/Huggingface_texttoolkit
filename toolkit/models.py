"""Download, load and cache models.

A model is downloaded from the Hugging Face Hub the first time it is used, then
read from disk. Only the most recently used models are kept in memory.
"""

from functools import lru_cache
from threading import Lock

import torch
from transformers import (
    AutoModel,
    AutoModelForQuestionAnswering,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    pipeline,
)

from .config import MODEL_REVISIONS, MODELS_IN_MEMORY

MODEL_CLASSES = {
    "seq2seq": AutoModelForSeq2SeqLM,  # summarization and translation
    "question-answering": AutoModelForQuestionAnswering,
    "embeddings": AutoModel,
}

# Streamlit serves each visitor in a separate thread. The lock stops two
# visitors from loading the same model at the same moment.
_lock = Lock()


@lru_cache(maxsize=MODELS_IN_MEMORY)
def _load(kind, name):
    if kind == "tokenizer":
        return AutoTokenizer.from_pretrained(name)

    if kind in MODEL_CLASSES:
        tokenizer = AutoTokenizer.from_pretrained(name)
        # float32 is the safe, fast number format on an ordinary CPU.
        model = MODEL_CLASSES[kind].from_pretrained(
            name, revision=MODEL_REVISIONS.get(name, "main"), dtype=torch.float32
        )
        model.eval()  # switch off training-only behaviour such as dropout
        return tokenizer, model

    # Everything else is a task that transformers has a ready-made pipeline for.
    return pipeline(kind, model=name, dtype=torch.float32, device="cpu")


def load(kind, name):
    """Return a pipeline, or a (tokenizer, model) pair for MODEL_CLASSES."""
    with _lock:
        return _load(kind, name)
