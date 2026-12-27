# Product requirements: Hugging Face Text Toolkit

> This is a practice project. Inkwell, the company in the brief, is made up.

## Problem

Inkwell's content writers paste client text into several websites to summarize, translate and sort it. This is slow, and nobody knows where the text goes.

## Goal

One internal tool that does these jobs on our own machines, with free open models and no paid API.

## User stories

| ID | As a writer, I can... | Accepted when | Tickets |
|---|---|---|---|
| US-1 | See if feedback is positive or negative | Both labels show a score, and the scores add up to 100% | HFT-3, HFT-4 |
| US-2 | Shorten a long article | Three lengths work, and long text is not cut off | HFT-5 |
| US-3 | Translate English into four languages | Hindi, French, Spanish and German work, and line breaks are kept | HFT-6 |
| US-4 | Search notes by meaning | The best matches come first, each with a score | HFT-7 |
| US-5 | Find names in a text | People, places and organizations are highlighted | HFT-8 |
| US-6 | Ask a question about a text | The answer is always a quote from that text | HFT-9 |
| US-7 | Sort text into my own labels | Any two or more labels work without training | HFT-10 |
| US-8 | Draft text from a prompt | Length and randomness can be changed | HFT-11 |
| US-9 | See how a model reads my text | Tokens, their IDs and the count are shown | HFT-12 |

## Success targets

- The topic classifier gets at least 80% right on `eval/topics.csv`.
- Each tool answers the sample text in under 10 seconds, once its model is loaded.
- Running cost is zero, and no text is sent to an outside AI service.

## Risks

| Risk | What we do |
|---|---|
| Small models make mistakes | Show confidence scores, and list the limits in the README |
| The text generator invents facts | Show a warning next to every reply |
| Memory runs out on free hosting | Keep only two models loaded |

## Out of scope

User accounts, file upload, input in languages other than English, training our own models.
