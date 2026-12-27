"""The web page. Run it with:  streamlit run app.py"""

import html

import streamlit as st

from toolkit import samples, tasks
from toolkit.config import MODELS, SUMMARY_LENGTHS, TRANSLATION_MODELS

st.set_page_config(page_title="HF Text Toolkit", page_icon="🤗", layout="centered")

ENTITY_COLORS = {"PER": "#f9c9d4", "ORG": "#c7dcfa", "LOC": "#c9ecd0", "MISC": "#f8e3ae"}
ENTITY_NAMES = {"PER": "Person", "ORG": "Organization", "LOC": "Location", "MISC": "Other"}


def run(function, *args, **kwargs):
    """Call a tool with a spinner. Show a friendly message if it fails."""
    try:
        with st.spinner("Working... the first run also downloads the model."):
            return function(*args, **kwargs)
    except ValueError as error:  # bad input, such as an empty box
        st.warning(str(error))
    except OSError as error:  # the model could not be downloaded or read
        st.error("Could not load the model. Check your internet connection and try again.")
        st.caption(str(error)[:300])
    return None


def show_scores(results):
    for item in results:
        st.progress(item["score"], text=f"{item['label']}: {item['score']:.1%}")


def highlight(text, entities):
    """Build HTML with every entity colored. User text is always escaped."""
    parts, position = [], 0
    for entity in entities:
        color = ENTITY_COLORS.get(entity["type"], "#dddddd")
        name = ENTITY_NAMES.get(entity["type"], entity["type"])
        parts.append(html.escape(text[position : entity["start"]]))
        parts.append(
            f'<mark style="background:{color};color:#1a1a1a;padding:2px 6px;'
            f'border-radius:6px;display:inline-block;line-height:1.5">{html.escape(entity["text"])} '
            f"<small>{html.escape(name)}</small></mark>"
        )
        position = entity["end"]
    parts.append(html.escape(text[position:]))
    return '<div style="line-height:2.2">' + "".join(parts).replace("\n", "<br>") + "</div>"


def sentiment_page():
    text = st.text_area("Text", samples.SENTIMENT)
    if st.button("Analyze", type="primary"):
        if results := run(tasks.analyze_sentiment, text):
            show_scores(results)
            st.caption("This model only knows positive and negative. It has no neutral.")


def summarize_page():
    text = st.text_area("Text to summarize", samples.ARTICLE, height=220)
    length = st.radio("Length", list(SUMMARY_LENGTHS), index=1, horizontal=True)
    if st.button("Summarize", type="primary"):
        if summary := run(tasks.summarize, text, length):
            st.success(summary)
            st.caption(f"{len(text.split())} words in, {len(summary.split())} words out")


def entities_page():
    text = st.text_area("Text", samples.ENTITIES).strip()
    if st.button("Find names", type="primary"):
        entities = run(tasks.find_entities, text)
        if entities:
            st.html(highlight(text, entities))
        elif entities is not None:
            st.info("No names found.")


def answer_page():
    context = st.text_area("Context (the answer must be in here)", samples.ARTICLE, height=220)
    question = st.text_input("Question", samples.QUESTION)
    if st.button("Answer", type="primary"):
        if result := run(tasks.answer_question, question, context):
            st.success(result["answer"] or "No answer found.")
            st.caption(f"Confidence: {result['score']:.1%}")


def classify_page():
    text = st.text_area("Text", samples.TOPIC)
    labels = st.text_input("Your labels, separated by commas", samples.LABELS)
    if st.button("Classify", type="primary"):
        if results := run(tasks.classify_topic, text, labels.split(",")):
            show_scores(results)


def translate_page():
    text = st.text_area("English text", samples.TRANSLATE)
    language = st.selectbox("Translate to", list(TRANSLATION_MODELS))
    if st.button("Translate", type="primary"):
        if translation := run(tasks.translate, text, language):
            st.text(translation)


def search_page():
    query = st.text_input("Search for", samples.QUERY)
    documents = st.text_area("Documents, one per line", samples.DOCUMENTS, height=160)
    if st.button("Search", type="primary"):
        for item in run(tasks.semantic_search, query, documents.splitlines()) or []:
            st.text(f"{item['score']:.2f}   {item['text']}")


def generate_page():
    prompt = st.text_area("Prompt", samples.PROMPT)
    temperature = st.slider("Temperature (higher = more random)", 0.0, 1.5, 0.7, 0.1)
    max_tokens = st.slider("Maximum length in tokens", 20, 300, 150, 10)
    if st.button("Generate", type="primary"):
        if reply := run(tasks.generate_text, prompt, max_tokens, temperature):
            st.markdown(reply)
            st.caption("This is a very small model, so check anything it states as fact.")


def tokens_page():
    text = st.text_area("Text", samples.SENTIMENT)
    tool = st.selectbox("Use the tokenizer of", list(MODELS))
    if st.button("Show tokens", type="primary"):
        if tokens := run(tasks.show_tokens, text, tool):
            st.metric("Tokens", len(tokens))
            st.dataframe(tokens, hide_index=True)
            st.caption("Marks such as ##, ▁ and Ġ show where a word starts or continues.")


# Name in the menu -> (function that draws it, one-line description, model)
PAGES = {
    "Sentiment": (sentiment_page, "Is the text positive or negative?", MODELS["sentiment"]),
    "Summarizer": (summarize_page, "Make a long text short.", MODELS["summarize"]),
    "Name finder": (entities_page, "Find people, places and organizations.", MODELS["entities"]),
    "Question answering": (answer_page, "Find the answer inside a text.", MODELS["answer"]),
    "Topic classifier": (classify_page, "Sort text into labels that you invent.", MODELS["classify"]),
    "Translator": (translate_page, "English to four languages.", "Helsinki-NLP/opus-mt-*"),
    "Semantic search": (search_page, "Search by meaning, not by exact words.", MODELS["search"]),
    "Text generator": (generate_page, "Chat with a small language model.", MODELS["generate"]),
    "Token viewer": (tokens_page, "See how a model cuts up your text.", "the tokenizer you choose"),
}

with st.sidebar:
    st.header("🤗 HF Text Toolkit")
    choice = st.radio("Choose a tool", list(PAGES))
    st.caption("Runs on free, open models. No API key needed.")

draw_page, description, model_name = PAGES[choice]
st.title(choice)
st.write(description)
draw_page()
st.divider()
st.caption(f"Model: `{model_name}`")
