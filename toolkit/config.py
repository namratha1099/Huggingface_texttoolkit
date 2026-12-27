"""All model names live here, so swapping a model is a one-line change."""

MODELS = {
    "sentiment": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "summarize": "Falconsai/text_summarization",
    "entities": "dslim/distilbert-NER",
    "answer": "distilbert/distilbert-base-cased-distilled-squad",
    "classify": "cross-encoder/nli-distilroberta-base",
    "search": "sentence-transformers/all-MiniLM-L6-v2",
    # Bigger and better, but slower: "HuggingFaceTB/SmolLM2-360M-Instruct"
    "generate": "HuggingFaceTB/SmolLM2-135M-Instruct",
}

# Each language pair is its own small model.
TRANSLATION_MODELS = {
    "Hindi": "Helsinki-NLP/opus-mt-en-hi",
    "French": "Helsinki-NLP/opus-mt-en-fr",
    "Spanish": "Helsinki-NLP/opus-mt-en-es",
    "German": "Helsinki-NLP/opus-mt-en-de",
}

# The main version of these models is stored in an old file format that current
# PyTorch refuses to open. Hugging Face's converter bot added a safe copy of each
# (model.safetensors) as a pull request, so we load the model from there.
MODEL_REVISIONS = {
    "Helsinki-NLP/opus-mt-en-hi": "refs/pr/3",
    "Helsinki-NLP/opus-mt-en-fr": "refs/pr/5",
    "Helsinki-NLP/opus-mt-en-es": "refs/pr/4",
    "Helsinki-NLP/opus-mt-en-de": "refs/pr/4",
}

# Summary size -> (minimum, maximum) number of new tokens for each chunk.
SUMMARY_LENGTHS = {
    "Short": (10, 50),
    "Medium": (30, 100),
    "Long": (60, 180),
}

# How many models stay in memory at once. Keep this low on free hosting.
MODELS_IN_MEMORY = 2
