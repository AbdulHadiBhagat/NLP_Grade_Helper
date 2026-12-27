# Anti-Gravity

Semantic assessment of free-text exam answers against a weighted rubric.

## Setup

Needs Python 3.10 or newer. Run these from the project folder:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -t .
.venv\Scripts\python -m antigravity.evaluate
```

On Windows with Smart App Control on, libraries the embedding baseline needs
are blocked. The evaluation then reports the TF-IDF baseline only.

## Core grader

`antigravity/grader.py` picks the sentences closest to each concept, asks an NLI
model (`cross-encoder/nli-deberta-v3-small`) whether they support or contradict
it, and adds up the weights of the supported concepts. It has not been run with
the real model yet. Use `notebooks/phase2_grader.ipynb`.

## Running on Google Colab

1. Build the upload file: `python scripts/make_colab_zip.py`
2. In Colab, choose File > Upload notebook and pick `notebooks/phase1_baselines.ipynb`.
3. Run the cells in order, uploading `antigravity-colab.zip` when asked.

Rebuild the zip after changing code. Do not upload real student answers.

## Baselines

A concept counts as present when its most similar sentence reaches a threshold.
Each question's threshold is tuned on the other questions.

| Grader | MAE | Pearson | QWK | Contradicted concepts accepted |
|---|---|---|---|---|
| TF-IDF | 0.18 | 0.62 | 0.65 | 3 of 5 |
| Embedding (`all-MiniLM-L6-v2`, run on Colab) | 0.32 | 0.31 | 0.32 | 3 of 5 |

These numbers come from the 12 hand-written sample answers. They show the code
works, not how accurate a grader is. MAE is on scores scaled to 0 to 1.

## Layout

| Path | Contents |
|---|---|
| `antigravity/models.py` | Shared data types, including the grader's output |
| `antigravity/loader.py` | Reads and validates input files |
| `antigravity/text.py` | Sentence splitting |
| `antigravity/baselines.py` | TF-IDF and embedding graders |
| `antigravity/grader.py` | NLI grader |
| `antigravity/evaluate.py` | Scores graders against human marks |
| `data/sample/` | Small hand-written dataset |
| `tests/` | Unit tests |

## Input formats

**Questions (JSON):** see `data/sample/questions.json`. Each concept is one
checkable statement with a weight in marks. A question's maximum score is the
sum of its weights.

**Answers (CSV):**

| Column | Required | Meaning |
|---|---|---|
| `question_id` | yes | Matches an id in the questions file |
| `student_id` | yes | One answer per student per question |
| `answer` | yes | Free text, may be empty |
| `human_score` | no | Marks given by a person |
| `concept_labels` | no | e.g. `c1=present;c2=contradicted` |

Verdicts are `present`, `missing` or `contradicted`. Only `present` earns marks.

## About the sample data

The sample answers and their scores were written for development. They are not
real student work or independent human grades, so do not report accuracy on
them. Use a human-graded dataset for evaluation.

## Phases

- [ ] 0. Setup and data
- [ ] 1. Baselines
- [ ] 2. Core grader
- [ ] 3. Feedback
- [ ] 4. Confidence
- [ ] 5. Dashboard
- [ ] 6. Evaluation and report
