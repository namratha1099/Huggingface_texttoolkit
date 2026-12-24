# Results from the real models

## Sentiment

**Input:** The songs were wonderful and I loved every minute of the film.

**Output:** [{'label': 'POSITIVE', 'score': 0.9998867511749268}, {'label': 'NEGATIVE', 'score': 0.00011324301885906607}]

## Summarizer

**Input:** The Library of Alexandria sample

**Output:** The Library of Alexandria in Egypt was probably built in the third century BC. It did not disappear in a single night. Historians believe it declined slowly over several centuries.

## Name finder

**Input:** Sundar Pichai studied in Kharagpur before he joined Google in California.

**Output:** [('Sundar Pichai', 'PER'), ('Kharagpur', 'LOC'), ('Google', 'ORG'), ('California', 'LOC')]

## Question answering

**Input:** Who was the head librarian?

**Output:** Eratosthenes

## Topic classifier

**Input:** The batter hit a six on the last ball and the stadium went wild.

**Output:** {'label': 'sports', 'score': 0.9225022196769714}

## Translator (Hindi)

**Input:** Good morning. How are you today?

**Output:** सुप्रभात. आज आप कैसे हैं?

## Semantic search

**Input:** How do I get my money back?

**Output:** {'text': 'Refunds are paid within five working days.', 'score': 0.45744723081588745}

## Text generator

**Input:** Explain what a neural network is in two simple sentences.

**Output:** A neural network is a type of machine learning model inspired by the structure and function of the human brain. It's composed of interconnected nodes or "neurons" that process information and make predictions based on patterns learned from data.
