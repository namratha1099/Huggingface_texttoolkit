# Step-by-step guide

1. [Set up your computer](#1-set-up-your-computer)
2. [Understand the ideas](#2-understand-the-ideas)
3. [Walk through the code](#3-walk-through-the-code)
4. [Upload to GitHub](#4-upload-to-github)
5. [Put it online for free](#5-put-it-online-for-free)
6. [Troubleshooting](#6-troubleshooting)
7. [Ideas for making it your own](#7-ideas-for-making-it-your-own)
8. [Questions you may be asked about it](#8-questions-you-may-be-asked-about-it)

## Tools used, and what they cost

| Tool | Used for | Cost |
|---|---|---|
| Python 3.11+ | The language | Free |
| Transformers | Loading and running the models | Free, open source |
| PyTorch | The math underneath | Free, open source |
| Streamlit | The web page | Free, open source |
| Hugging Face Hub | Downloading the models | Free, no account needed |
| pytest | Tests | Free, open source |
| GitHub and GitHub Actions | Code hosting and automatic tests | Free for public repositories |
| Streamlit Community Cloud | Hosting the live demo | Free |

## 1. Set up your computer

**Step 1.** Install [Python](https://www.python.org/downloads/) 3.12 or 3.13, and [Git](https://git-scm.com/downloads). On Windows, tick **Add Python to PATH** in the installer.

**Step 2.** Open a terminal in the project folder. In VS Code, use File > Open Folder, then Terminal > New Terminal.

**Step 3.** Create a virtual environment. This keeps the project's libraries separate from everything else.

```bash
python -m venv .venv
```

Activate it with the line for your system:

```bash
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # macOS or Linux
```

**Step 4.** Install the libraries. PyTorch is large, so this can take a few minutes.

```bash
pip install -r requirements.txt
```

**Step 5.** Start the app.

```bash
streamlit run app.py
```

Your browser opens http://localhost:8501. Try every tool. The first run of each one is slow because the model is being downloaded. Press Ctrl+C in the terminal to stop.

## 2. Understand the ideas

**Token.** Models do not read words. A tokenizer cuts text into pieces called tokens and turns each one into a number. "unbelievable" might become `un`, `##believ`, `##able`.

**Token limit.** Each model can read only so many tokens at once, often 512. That is why long text has to be split.

**Three kinds of transformer.** This project uses all three:

| Kind | Good at | Used here for |
|---|---|---|
| Encoder (BERT family) | Understanding text | Sentiment, name finder, question answering, topic classifier, semantic search |
| Encoder-decoder (T5, Marian) | Turning one text into another | Summarizer, translator |
| Decoder (GPT and Llama family) | Writing the next word, again and again | Text generator |

**Logits and softmax.** A model gives raw scores called logits. Softmax turns them into probabilities that add up to 1.

**Embedding.** A list of numbers that stands for the meaning of a text. Texts with similar meanings get similar numbers. This is the base of semantic search and RAG.

**Distilled model.** A small model trained to copy a bigger one. It is faster and nearly as good. Several models here are "Distil" versions.

## 3. Walk through the code

Read the files in this order.

### `toolkit/config.py`: settings

All model names are here. To try a different model, change one line.

### `toolkit/models.py`: loading

Loading a model takes seconds, so we do it once and remember it:

```python
@lru_cache(maxsize=MODELS_IN_MEMORY)
def _load(kind, name):
```

`lru_cache` keeps the most recent results. With a size of 2, loading a third model drops the least recently used one, which keeps memory low.

### `toolkit/tasks.py`: the tools

**The pipeline way.** `pipeline()` does tokenizing, running the model and reading the scores in one call:

```python
classifier = load("text-classification", MODELS["sentiment"])
results = classifier([text], top_k=None, truncation=True)[0]
```

**The direct way.** Transformers v5 removed the summarization, translation and question answering pipelines. Many older tutorials use them and now fail. We do the steps ourselves:

```python
inputs = tokenizer("summarize: " + chunk, return_tensors="pt", ...)   # text -> tokens
output = model.generate(**inputs, num_beams=4, ...)                   # tokens -> new tokens
summary = tokenizer.decode(output[0], skip_special_tokens=True)       # new tokens -> text
```

`num_beams=4` means the model explores four possible summaries at once and keeps the best.

**Name finder.** The model labels each token as the beginning of a name, inside a name, or outside. `aggregation_strategy="first"` joins the tokens back into whole names.

**Question answering.** The model does not write anything. It scores each token as a possible start and a possible end of the answer. The code multiplies the two probabilities for every pair, removes impossible pairs where the end comes before the start, and takes the best one.

**Topic classifier.** This is called zero-shot because the model never trained on your labels. It was trained to judge if one sentence follows from another. The pipeline asks it "This example is sports", "This example is cooking" and so on, and compares the scores.

**Semantic search.** Each text becomes one vector, by averaging the vectors of its tokens. The search returns the documents whose vectors are closest to the query. In a RAG system, those documents would then be given to a language model.

**Text generator.** Temperature controls the randomness. 0 always takes the most likely next token. Higher values give more variety and more mistakes.

**Token viewer.** This loads only the tokenizer, not the model. Try the same sentence with two tokenizers and compare the pieces.

### `app.py`: the web page

Each tool has a small function that draws its inputs and shows its result. The `PAGES` dictionary connects the menu to those functions. Streamlit runs the file again from top to bottom after every click.

### `tests/`: the tests

Downloading 2 GB for every test would be slow. `conftest.py` builds tiny untrained models with the same structure as the real ones. Their answers are nonsense, but all the real code runs, so broken code is caught in seconds. Try it:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

### `scripts/check_models.py`: the real check

This runs every tool with the real models and prints the answers:

```bash
python scripts/check_models.py --save RESULTS.md
```

Read the answers and judge them yourself. `RESULTS.md` is also a good file to add to your repository, because it shows real output.

### `eval/`: measuring quality

`topics.csv` holds 40 sentences with the correct topic. `compare_classifiers.py` runs two models on them and reports accuracy, speed and every mistake:

```bash
python eval/compare_classifiers.py --save eval/RESULTS.md
```

Keep the better model in `config.py`. Add your own sentences to the CSV, especially difficult ones, because 40 easy examples say little about hard text. If you add some, keep the number per topic equal and update the count in `tests/test_eval.py`.

## 4. Upload to GitHub

**Step 1.** In `README.md`, replace `YOUR-USERNAME` with your GitHub username. In `LICENSE`, check the name.

**Step 2.** On GitHub, click **+** > **New repository**. Name it `hf-text-toolkit` and choose **Public**. Do not add a README, .gitignore or license, because the project already has them.

**Step 3.** If you have not used Git on this computer before, tell it who you are:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

**Step 4.** In the project folder, run these with your username:

```bash
git init
git add .
git commit -m "Add Hugging Face text toolkit"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/hf-text-toolkit.git
git push -u origin main
```

A browser window may ask you to sign in to GitHub.

**Step 5.** Open the **Actions** tab. The tests start by themselves, and a green tick means they passed. To run the real models there too, choose **Tests** > **Run workflow**. The answers appear on the summary page of that run.

**Step 6.** On the repository page, click the gear next to **About**. Add a description, such as "Nine text AI tools on free Hugging Face models", and topics: `huggingface`, `transformers`, `nlp`, `generative-ai`, `streamlit`, `python`.

## 5. Put it online for free

Streamlit Community Cloud hosts the app from your GitHub repository.

**Step 1.** Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.

**Step 2.** Click **Create app** and pick your repository, the branch `main` and the file `app.py`.

**Step 3.** In **Advanced settings**, choose Python 3.12.

**Step 4.** Click **Deploy**. The first build takes several minutes.

**Step 5.** Add the link to the top of your README and to the **About** box.

Good to know:

- The app goes to sleep after 12 hours without visitors. The next visitor can wake it with a button.
- Memory is limited. If the app crashes, set `MODELS_IN_MEMORY = 1` in `toolkit/config.py`.
- Hugging Face Spaces used to be the usual free choice. Gradio and Docker Spaces on its CPU hardware now need a paid plan.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not found | Try `py` on Windows or `python3` on macOS and Linux |
| Windows will not run `activate` | In PowerShell, run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| `No module named 'toolkit'` | Run commands from the project folder, the one that contains `app.py` |
| `No module named 'streamlit'` | The virtual environment is not active. Repeat the activate step |
| "Could not load the model" | Check your internet connection. Office and college networks sometimes block huggingface.co |
| `Unknown task summarization` in code from a tutorial | That code is for Transformers v4. Use the direct way from section 3 |
| `UnpicklingError: Cannot use weights_only=True` | The model is stored in an old file format. On its Hugging Face page, look under **Community** for a pull request named "Adding `safetensors` variant", and add its number to `MODEL_REVISIONS` in `toolkit/config.py` |
| The computer runs out of memory | Set `MODELS_IN_MEMORY = 1` in `toolkit/config.py` |
| The text generator writes nonsense | It is a very small model. Try `SmolLM2-360M-Instruct` in `toolkit/config.py` |

**Large install on Linux.** On Linux, pip installs PyTorch with GPU support, and the libraries take about 6 GB. To get the much smaller CPU version, run this *before* `pip install -r requirements.txt`:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Streamlit Cloud runs out of space while building.** Add this as the first line of `requirements.txt`, which asks for the CPU version there:

```
--extra-index-url https://download.pytorch.org/whl/cpu
```

**Where are the models?** In `.cache/huggingface` in your home folder. Delete that folder to free the space.

## 7. Ideas for making it your own

From easy to hard:

1. Add a language: find another `Helsinki-NLP/opus-mt-en-..` model and add one line to `config.py`. If it fails with an `UnpicklingError`, see Troubleshooting.
2. Add a file upload box to the summarizer, for `.txt` files.
3. Add a button that downloads the result.
4. Compare two sentiment models side by side.
5. Analyze a whole CSV file of reviews and chart the results.
6. Combine semantic search and the text generator into a small RAG app. That would make a good next project.

## 8. Questions you may be asked about it

**Why not just use the ChatGPT API?** Small task-specific models are free, private and run offline. A large model writes better, but costs money and sends data to another company.

**Why did you not use a pipeline for summarization?** Transformers v5 removed it. Using the tokenizer and model directly also gives more control over chunks and length.

**How do you handle text longer than the token limit?** The summarizer splits at sentence ends and summarizes each chunk. Question answering uses overlapping windows, so an answer on a border is not cut in half.

**What is the weak point of summarizing by chunks?** Each chunk is summarized without seeing the others, so a summary of a very long text can repeat itself or miss the main thread. One fix is to summarize the summaries.

**How do you test something whose output is random?** I test what must always be true: scores add up to 1, answers come from the context, and empty input is rejected. Quality is a separate check with the real models.

**What would you improve?** Give your own answer here. Good ones are a larger and harder test set, processing many texts at once, or fine-tuning a model on your own data.
