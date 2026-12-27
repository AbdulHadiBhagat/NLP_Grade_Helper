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

## NLI verdicts

`antigravity/grader.py` picks the sentences closest to each concept, asks an NLI
model (`cross-encoder/nli-deberta-v3-base`) whether they support or contradict
it. Run it with `notebooks/phase2_grader.ipynb`.

First version, with the smaller `nli-deberta-v3-small`, on the 12 sample answers:

| Grader | MAE | Pearson | QWK | Verdicts correct | Contradicted concepts accepted |
|---|---|---|---|---|---|
| TF-IDF | 0.18 | 0.62 | 0.65 | 21 of 28 | 3 of 5 |
| Embedding | 0.32 | 0.31 | 0.32 | 18 of 28 | 3 of 5 |
| NLI | 0.13 | 0.88 | 0.73 | 21 of 28 | 0 of 5 |

Known NLI errors: it misses some paraphrases ("UDP is lighter" for lower
overhead) and sometimes reports a contradiction where the answer is correct or
does not address the concept. Fix this before feedback quotes these verdicts.

## Mohler dataset

Human-graded computer science short answers (Mohler, Bunescu and Mihalcea,
ACL 2011). It is not stored in this repository.

1. Download `ShortAnswerGrading_v2.0.zip` from
   <https://web.eecs.umich.edu/~mihalcea/downloads.html> and unpack it into
   `data/private/mohler/extracted/`.
2. Run `python -m antigravity.mohler`. It writes
   `data/private/mohler/rubric_reference.txt` (20 questions with reference
   answers).
3. Fill in `data/rubrics/mohler.csv`: one row per concept, with weights adding
   up to 5 for each question. Add rows as needed. Write rubrics from the
   question and reference answer only, not from student answers.
4. Run `python -m antigravity.mohler` again. It writes `dev/` and `test/` under
   `data/private/mohler/converted/`.

Improve the grader on `dev` only. Run `test` once, for the final results.

To run on Colab, pack a split with `python -m antigravity.mohler --zip dev` and
upload it in the last cell of `notebooks/phase2_grader.ipynb`. Each split needs
rubrics for at least 2 questions.

```
python -m antigravity.evaluate --questions data/private/mohler/converted/dev/questions.json --answers data/private/mohler/converted/dev/answers.csv
```

### First results on Mohler `dev`

283 answers to 10 questions, with rubrics drafted by AI and
reviewed by a team member.

| Grader | MAE | Pearson | QWK |
|---|---|---|---|
| Same score for everyone (median) | 0.18 | n/a | 0.00 |
| TF-IDF | 0.19 | 0.45 | 0.41 |
| Embedding | 0.22 | 0.20 | 0.17 |
| NLI | 0.61 | 0.33 | 0.10 |

The NLI grader is much too strict: human scores average 0.79 of full marks, and
its error is close to that of giving everyone zero (0.79). No grader yet has a
lower mean error than giving everyone the same score.

### Changes after those results

- The NLI model now sees the question, because many answers are fragments such
  as "push".
- Repeating words from the question earns nothing.
- `combined` gives partial credit from word overlap, embeddings and NLI
  together, calibrated to human marks. A score is therefore no longer the sum
  of concept weights. The calibration includes base marks, because these
  graders were generous.

| Grader on `dev` | MAE | Pearson | QWK |
|---|---|---|---|
| Median of the other questions | 0.207 | -0.41 | -0.23 |
| TF-IDF | 0.186 | 0.45 | 0.41 |
| Words (`combined` without models) | 0.161 | 0.51 | 0.49 |
| NLI verdicts only, small model | 0.570 | 0.41 | 0.15 |
| NLI verdicts only, base model | 0.418 | 0.64 | 0.32 |
| Combined, small model | 0.121 | 0.67 | 0.59 |
| **Combined, base model** | **0.116** | **0.70** | **0.62** |

The base model is now the default. The model, features and rules were chosen
using `dev`, so expect somewhat worse results on `test`. Concept verdicts are
still too strict to quote in student feedback.

Without models, an answer that shares no words with the question or rubric gets
zero, which is wrong for some paraphrases.

### Final test

Everything tuned on `dev` is saved in `data/calibration/mohler.json`. The test
run applies that file unchanged, so test marks cannot influence the scores.
After changing the grader or a rubric, make the file again:

```
python -m antigravity.evaluate --questions data/private/mohler/converted/dev/questions.json --answers data/private/mohler/converted/dev/answers.csv --evidence data/private/mohler/evidence-dev-base.json --save-settings data/calibration/mohler.json
```

To compare graders on a PC that cannot run the models, add
`--evidence data/private/mohler/evidence-dev-base.json` to the evaluation.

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
| `antigravity/grader.py` | NLI verdicts per concept |
| `antigravity/overlap.py` | Word overlap that ignores question words |
| `antigravity/evidence.py` | Saves and reloads model outputs |
| `antigravity/combined.py` | Partial-credit scoring |
| `antigravity/mohler.py` | Converts the Mohler dataset |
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
