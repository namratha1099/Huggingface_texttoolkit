# Technical design

## Architecture

```
app.py                    web page (Streamlit)
  │  calls plain functions
  ▼
toolkit/tasks.py          the tools: text in, Python data out
  │
  ▼
toolkit/models.py         downloads, loads and caches models
  │
  ▼
toolkit/config.py         model names and settings
```

`tasks.py` knows nothing about the web page. The same functions work from a script, a notebook or a test.

## Function contracts

| Function | Returns |
|---|---|
| `analyze_sentiment(text)` | List of `{label, score}`, best first |
| `summarize(text, length)` | Text |
| `translate(text, language)` | Text |
| `semantic_search(query, documents, top_k)` | List of `{text, score}`, best first |
| `find_entities(text)` | List of `{text, type, score, start, end}` |
| `answer_question(question, context)` | `{answer, score, start, end}` |
| `classify_topic(text, labels)` | List of `{label, score}`, best first |
| `generate_text(prompt, max_new_tokens, temperature)` | Text |
| `show_tokens(text, tool)` | List of `{token, id}` |

Every function raises `ValueError` with a readable message when the input is empty or not valid. The page shows that message as a warning.

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Models | Small open models from the Hugging Face Hub | Free, private, and fast enough on a normal computer |
| Summarizer, translator, question answering | Tokenizer and model used directly | Transformers v5 removed the ready-made pipelines for these |
| Web page | Streamlit | Free hosting. Gradio apps on Hugging Face Spaces now need a paid plan |
| Memory | Keep only two models loaded | Free hosting has little memory |
| Tests | Tiny untrained models with the same structure | Tests finish in seconds, with nothing to download |
| Quality | A labeled test set and a comparison of two models | Evidence, not guesswork |
