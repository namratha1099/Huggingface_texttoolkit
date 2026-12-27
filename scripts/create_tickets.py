"""Create the labels, sprints and 14 tickets on GitHub, using the free GitHub CLI.

Run it inside your cloned repository, once you have signed in with "gh auth login":

    python scripts/create_tickets.py --dry-run   show the tickets, change nothing
    python scripts/create_tickets.py             create labels, sprints and tickets
    python scripts/create_tickets.py --board     the same, plus a project board

It is safe to run again: tickets that already exist are skipped.
"""

import argparse
import json
import subprocess
import sys
from datetime import date, timedelta

BOARD_TITLE = "HF Text Toolkit"

LABELS = {
    "setup": "c5def5",
    "docs": "d4c5f9",
    "feature": "0e8a16",
    "testing": "fbca04",
    "release": "d93f0b",
}

SPRINTS = {
    1: "A writer can check sentiment, summarize, translate and search in one app.",
    2: "All nine tools work, are measured with real models, and are live.",
}

# (title, label, sprint, points, why, tasks, accepted when)
TICKETS = [
    ("Set up the repo, settings and CI", "setup", 1, 2,
     "Every later ticket needs a project that installs and tests itself.",
     ["Add requirements, .gitignore and license", "Add toolkit/config.py with all model names",
      "Add a GitHub Actions workflow that runs the tests"],
     ["`python -m pytest` passes on my computer", "The Actions tab shows a green run"]),
    ("Write the requirements and design documents", "docs", 1, 2,
     "Agree what \"done\" means before writing features.",
     ["Write docs/PRD.md with user stories and targets", "Write docs/DESIGN.md with architecture and decisions"],
     ["Every user story has a clear \"accepted when\"", "Every design decision has a reason"]),
    ("Load models and analyze sentiment", "feature", 1, 5,
     "US-1. The first tool also brings the model loader and the test setup that all other tools use.",
     ["Add toolkit/models.py, which loads and caches models", "Add analyze_sentiment to toolkit/tasks.py",
      "Add tiny test models in tests/conftest.py"],
     ["Both labels are returned with scores that add up to 1", "Empty text gives a clear error",
      "Tests run without downloading a model"]),
    ("Build the web page with the sentiment tool", "feature", 1, 3,
     "US-1. Writers need a page, not Python functions.",
     ["Add app.py with a menu, a text box and score bars", "Show friendly messages for empty input and failed downloads"],
     ["`streamlit run app.py` opens the page", "The sample text gets a result", "An empty box shows a warning, not a crash"]),
    ("Add the summarizer", "feature", 1, 5,
     "US-2. Transformers v5 has no summarization pipeline, so the steps are written by hand.",
     ["Split long text into chunks at sentence ends", "Summarize each chunk with the T5 model",
      "Add the page with three lengths"],
     ["Chunks never go over the token limit", "No sentence is lost when splitting", "Short, Medium and Long all work"]),
    ("Add the translator", "feature", 1, 3,
     "US-3. Clients want captions in Hindi, French, Spanish and German.",
     ["Translate one sentence at a time", "Keep the line breaks", "Add the page with a language menu"],
     ["All four languages give a result", "The output has the same number of lines as the input"]),
    ("Add semantic search", "feature", 1, 3,
     "US-4. This is the retrieval step of RAG, which Project 3 builds on.",
     ["Turn text into vectors with all-MiniLM-L6-v2", "Rank lines by cosine similarity", "Add the page"],
     ["A line searched for by its exact text comes first with a score of 1",
      "\"How do I get my money back?\" finds the line about refunds"]),
    ("Add the name finder", "feature", 2, 3,
     "US-5. Writers must spot every person and brand before publishing.",
     ["Find people, places and organizations", "Read long text in overlapping windows", "Highlight the names in color"],
     ["Each name points at the right place in the text", "HTML typed by a user is shown as text, never run"]),
    ("Add question answering", "feature", 2, 5,
     "US-6. The hardest ticket: the best answer is picked from the model's raw scores.",
     ["Split long context into overlapping windows", "Pick the start and end with the highest combined score", "Add the page"],
     ["The answer is always an exact quote from the text", "The answer never ends before it starts",
      "A low confidence score is visible to the user"]),
    ("Add the topic classifier", "feature", 2, 2,
     "US-7. Writers sort feedback into labels that change for every client.",
     ["Add classify_topic with labels chosen by the user", "Add the page"],
     ["Any two or more labels work", "Duplicate and empty labels are ignored", "Fewer than two labels gives a clear message"]),
    ("Add the text generator", "feature", 2, 3,
     "US-8. A small chat model for first drafts.",
     ["Add generate_text with temperature and maximum length", "Add the page with two sliders and a warning"],
     ["Temperature 0 gives the same reply every time", "The page warns that the model can be wrong"]),
    ("Add the token viewer", "feature", 2, 2,
     "US-9. It shows how a model reads text, and why token limits matter.",
     ["Load only the tokenizer, not the model", "Show each token, its ID and the total"],
     ["The same text can be compared between tokenizers"]),
    ("Test with the real models and compare two of them", "testing", 2, 5,
     "Unit tests prove that the code runs. This proves how good the answers are.",
     ["Add scripts/check_models.py, which runs the tools for real", "Add 40 labeled sentences in eval/topics.csv",
      "Compare two classifiers on accuracy and speed", "Read every answer and note the mistakes"],
     ["RESULTS.md and eval/RESULTS.md hold real output from my own run",
      "The better classifier is set in config.py", "The PRD target of 80% is met, or a bug ticket explains why not"]),
    ("Write the README, deploy and release v1.0.0", "release", 2, 3,
     "A project nobody can run or see does not count as finished.",
     ["Finish README.md and GUIDE.md", "Deploy to Streamlit Community Cloud", "Publish a GitHub release"],
     ["A friend can run it using only the README", "The live link works", "v1.0.0 is on the Releases page"]),
]


def ticket_title(number):
    return f"HFT-{number}: {TICKETS[number - 1][0]}"


def ticket_body(number):
    _, _, sprint, points, why, tasks, accepted = TICKETS[number - 1]
    lines = [f"**Why:** {why}", "", f"**Sprint:** {sprint}  |  **Story points:** {points}", "", "### Tasks", ""]
    lines += [f"- [ ] {task}" for task in tasks]
    lines += ["", "### Accepted when", ""]
    lines += [f"- [ ] {item}" for item in accepted]
    return "\n".join(lines)


def gh(*args, stdin=None):
    """Run one GitHub CLI command and return its output. Stop if it fails."""
    try:
        done = subprocess.run(["gh", *args], input=stdin, capture_output=True, text=True, encoding="utf-8")
    except FileNotFoundError:
        sys.exit("The GitHub CLI is not installed. Get it from https://cli.github.com")
    if done.returncode:
        sys.exit(f"This command failed: gh {' '.join(args[:3])}\n{done.stderr.strip()}")
    return done.stdout.strip()


def create_sprints():
    """Sprints are GitHub milestones: two weeks each, starting today."""
    existing = json.loads(gh("api", "repos/{owner}/{repo}/milestones?state=all&per_page=100"))
    names = {item["title"] for item in existing}
    for number, goal in SPRINTS.items():
        if f"Sprint {number}" not in names:
            due = date.today() + timedelta(weeks=2 * number)
            gh("api", "repos/{owner}/{repo}/milestones", "-f", f"title=Sprint {number}",
               "-f", f"description={goal}", "-f", f"due_on={due}T12:00:00Z")
            print(f"Created Sprint {number}, due {due}")


def create_tickets():
    """Create the missing tickets and return the web address of each one."""
    found = json.loads(gh("issue", "list", "--state", "all", "--limit", "500", "--json", "number,title,url"))
    existing = {item["title"]: item["url"] for item in found}
    urls = []
    for number, (_, label, sprint, *_rest) in enumerate(TICKETS, start=1):
        title = ticket_title(number)
        url = existing.get(title)
        if url:
            print(f"Already there: {title}")
        else:
            url = gh("issue", "create", "--title", title, "--label", label, "--milestone", f"Sprint {sprint}",
                     "--assignee", "@me", "--body-file", "-", stdin=ticket_body(number)).splitlines()[-1]
            print(f"Created: {title}")
        issue_number = url.rstrip("/").split("/")[-1]
        if issue_number != str(number):
            print(f"   Note: GitHub gave this ticket #{issue_number}. "
                  f"Write \"Closes #{issue_number}\" in its pull request.")
        urls.append(url)
    return urls


def create_board(urls):
    boards = json.loads(gh("project", "list", "--owner", "@me", "--format", "json"))["projects"]
    board = next((item for item in boards if item["title"] == BOARD_TITLE), None)
    if board is None:
        board = json.loads(gh("project", "create", "--owner", "@me", "--title", BOARD_TITLE, "--format", "json"))
    repo = gh("repo", "view", "--json", "name", "--jq", ".name")
    gh("project", "link", str(board["number"]), "--owner", "@me", "--repo", repo)
    for url in urls:
        gh("project", "item-add", str(board["number"]), "--owner", "@me", "--url", url)
    print(f"Board ready: {board['url']}")


def main():
    parser = argparse.ArgumentParser(description="Create the project tickets on GitHub.")
    parser.add_argument("--dry-run", action="store_true", help="print the tickets and change nothing")
    parser.add_argument("--board", action="store_true", help="also create a project board")
    args = parser.parse_args()

    if args.dry_run:
        for number in range(1, len(TICKETS) + 1):
            print(f"{'=' * 70}\n{ticket_title(number)}\n\n{ticket_body(number)}\n")
        return
    for name, color in LABELS.items():
        gh("label", "create", name, "--color", color, "--force")
    create_sprints()
    urls = create_tickets()
    if args.board:
        create_board(urls)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()