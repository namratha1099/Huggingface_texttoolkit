"""Build tiny, untrained copies of each model type.

They give meaningless answers, but they run the real transformers code in
seconds and need no downloads. That is enough to catch broken code.
Quality is checked separately, with scripts/check_models.py.
"""

import json
import sys
from pathlib import Path

import pytest
import sentencepiece as spm
import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import (
    BertConfig,
    BertModel,
    DistilBertConfig,
    DistilBertForQuestionAnswering,
    DistilBertForSequenceClassification,
    DistilBertForTokenClassification,
    LlamaConfig,
    LlamaForCausalLM,
    MarianConfig,
    MarianMTModel,
    MarianTokenizer,
    PreTrainedTokenizerFast,
    T5Config,
    T5ForConditionalGeneration,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from toolkit import config, models as toolkit_models, samples  # noqa: E402

LETTERS = "abcdefghijklmnopqrstuvwxyz0123456789.,!?'\"-:()<>/"
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
SMALL = {"dim": 32, "n_layers": 1, "n_heads": 2, "hidden_dim": 64}


def make_tokenizer():
    """A tokenizer that splits every word into single letters."""
    vocab = SPECIAL + list(LETTERS) + ["##" + letter for letter in LETTERS]
    tokenizer = Tokenizer(
        models.WordPiece({t: i for i, t in enumerate(vocab)}, unk_token="[UNK]")
    )
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=512,
        model_input_names=["input_ids", "attention_mask"],
    )


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory):
    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("models")
    tokenizer = make_tokenizer()
    size = len(tokenizer)

    def save(name, model, tok=tokenizer):
        model.save_pretrained(root / name)
        tok.save_pretrained(root / name)
        return str(root / name)

    def distilbert(cls, labels=None):
        extra = {"id2label": dict(enumerate(labels)),
                 "label2id": {l: i for i, l in enumerate(labels)}} if labels else {}
        return cls(DistilBertConfig(vocab_size=size, **SMALL, **extra))

    paths = {
        "sentiment": save("sentiment", distilbert(
            DistilBertForSequenceClassification, ["NEGATIVE", "POSITIVE"])),
        "classify": save("classify", distilbert(
            DistilBertForSequenceClassification, ["contradiction", "entailment", "neutral"])),
        "entities": save("entities", distilbert(
            DistilBertForTokenClassification, ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"])),
        "answer": save("answer", distilbert(DistilBertForQuestionAnswering)),
        "search": save("search", BertModel(BertConfig(
            vocab_size=size, hidden_size=32, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=64))),
    }

    chat = make_tokenizer()
    chat.chat_template = (
        "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }} {% endfor %}"
    )
    paths["generate"] = save("generate", LlamaForCausalLM(LlamaConfig(
        vocab_size=size, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, bos_token_id=2, eos_token_id=3, pad_token_id=0)), chat)

    paths["summarize"] = save("summarize", T5ForConditionalGeneration(T5Config(
        vocab_size=size, d_model=32, d_kv=16, d_ff=64, num_layers=1, num_heads=2,
        pad_token_id=0, eos_token_id=3, decoder_start_token_id=0)))

    # Marian (translation) needs real SentencePiece files, so train tiny ones.
    corpus = root / "corpus.txt"
    corpus.write_text((samples.ARTICLE + "\n" + samples.TRANSLATE + "\n") * 5, encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(root / "spm"), vocab_size=60, minloglevel=2)
    pieces = spm.SentencePieceProcessor(model_file=str(root / "spm.model"))
    names = [pieces.id_to_piece(i) for i in range(pieces.get_piece_size())]
    vocab = ["</s>", "<unk>"] + [n for n in names if n not in ("<s>", "</s>", "<unk>")] + ["<pad>"]
    (root / "vocab.json").write_text(json.dumps({p: i for i, p in enumerate(vocab)}))
    marian_tokenizer = MarianTokenizer(
        source_spm=str(root / "spm.model"), target_spm=str(root / "spm.model"),
        vocab=str(root / "vocab.json"), source_lang="en", target_lang="hi")
    pad = len(vocab) - 1
    marian = save("marian", MarianMTModel(MarianConfig(
        vocab_size=len(vocab), d_model=32, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
        decoder_ffn_dim=64, pad_token_id=pad, eos_token_id=0,
        decoder_start_token_id=pad, forced_eos_token_id=0)), marian_tokenizer)
    return paths, marian


@pytest.fixture(autouse=True)
def use_tiny_models(tiny_models, monkeypatch):
    """Make every test use the tiny models in place of the real ones."""
    paths, marian = tiny_models
    for task, path in paths.items():
        monkeypatch.setitem(config.MODELS, task, path)
    for language in config.TRANSLATION_MODELS:
        monkeypatch.setitem(config.TRANSLATION_MODELS, language, marian)
    toolkit_models._load.cache_clear()
