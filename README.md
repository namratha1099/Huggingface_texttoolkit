# 🤗 Hugging Face Text Toolkit

Nine text AI tools in one web app. Everything runs on free, open models from the Hugging Face Hub, on an ordinary CPU, with no API key and no GPU.

![The app, open on the question answering tool](images/app.png)
Below is link- https://namshuggingface-texttoolkit.streamlit.app/ 
## The tools

| Tool | What it does | Model |
|---|---|---|
| Sentiment | Decides if a text is positive or negative | [distilbert-sst-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) |
| Summarizer | Shortens a text of any length | [Falconsai/text_summarization](https://huggingface.co/Falconsai/text_summarization) |
| Name finder | Highlights people, places and organizations | [dslim/distilbert-NER](https://huggingface.co/dslim/distilbert-NER) |
| Question answering | Finds the answer inside a text | [distilbert-squad](https://huggingface.co/distilbert/distilbert-base-cased-distilled-squad) |
| Topic classifier | Sorts text into labels you invent | [nli-distilroberta-base](https://huggingface.co/cross-encoder/nli-distilroberta-base) |
| Translator | English to Hindi, French, Spanish or German | [Helsinki-NLP/opus-mt](https://huggingface.co/Helsinki-NLP) |
| Semantic search | Finds lines by meaning, not exact words | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Text generator | Replies to a prompt | [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |
| Token viewer | Shows how a model cuts text into tokens | The tokenizer of any model above |

## Run it

You need Python 3.11 or newer, and about 5 GB of free disk space (more on Linux, see the [guide](GUIDE.md#6-troubleshooting)).

```bash
git clone https://github.com/YOUR-USERNAME/huggingface_texttoolkit.git
cd huggingface_texttoolkit
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first use of each tool downloads its model, which is 90 to 330 MB. After that it is read from disk.

## Use it from Python

The tools are plain functions, so they work without the web app:

```python
from toolkit.tasks import answer_question, semantic_search, summarize

summarize(long_text, length="Short")
answer_question("Who was the head librarian?", context=long_text)
semantic_search("How do I get my money back?", ["Refunds take five days.", "We open at 9 am."])
```

## How it works

```
app.py               the web page (Streamlit)
  └─ toolkit/tasks.py     the tools: text in, Python data out
       └─ toolkit/models.py    downloads, loads and caches models
            └─ toolkit/config.py    model names and settings
```

- **Four tools use the Transformers `pipeline()`**: sentiment, name finder, topic classifier and text generator.
- **Four tools use the tokenizer and model directly**, because Transformers v5 has no text pipeline for them: summarizer, translator, question answering and semantic search.
- **The token viewer** uses only a tokenizer.
- **Long text is handled.** The summarizer splits it into chunks at sentence ends. The name finder and question answering read it in overlapping windows. The exception is sentiment, which reads only the first 512 tokens.
- **Memory stays low.** Only the two most recently used models are kept in memory.

[GUIDE.md](GUIDE.md) explains the code and hosting in detail. The requirements and design are in [docs/PRD.md](docs/PRD.md) and [docs/DESIGN.md](docs/DESIGN.md).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest                  # seconds, no downloads: tiny untrained models
python scripts/check_models.py    # the real models, downloads about 2 GB
```

GitHub Actions runs the first command on every push. The second one runs when you press **Run workflow** on the Actions tab.

## Quality check

`eval/topics.csv` holds 40 labeled sentences, 10 for each of 4 topics. This compares two topic classifier models on them, for accuracy and speed:

```bash
python eval/compare_classifiers.py --save eval/RESULTS.md
```

## Limitations

- These are small models, chosen to run for free on a CPU. They make mistakes.
- The text generator can state wrong facts with confidence.
- Sentiment has no "neutral" option.
- Question answering always picks a span from the text, even if the answer is not there. Low confidence is the warning sign.
- All tools expect English input.

## License

The code is under the [MIT License](LICENSE). The models are not part of this repository and have their own licenses, shown on their Hugging Face pages.
