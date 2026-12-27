from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TOOLS = [
    "Sentiment",
    "Summarizer",
    "Name finder",
    "Question answering",
    "Topic classifier",
    "Translator",
    "Semantic search",
    "Text generator",
    "Token viewer",
]


@pytest.mark.parametrize("tool", TOOLS)
def test_every_tool_opens_and_runs(tool):
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.radio[0].set_value(tool).run()
    assert app.title[0].value == tool
    app.button[0].click().run()
    assert not app.exception
    assert not app.error


def test_empty_box_shows_a_warning():
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.text_area[0].set_value("").run()
    app.button[0].click().run()
    assert app.warning[0].value == "Text is empty."
    assert not app.exception
