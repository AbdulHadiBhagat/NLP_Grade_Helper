# NLP_Grade_Helper

Semantic assessment of free-text exam answers against a weighted rubric. This
project was called Anti-Gravity in its proposal and in commits up to `7b0062c`.

**Group members:** Abdul Hadi Bhagat (24K-8069), Kashan Munaf (24K-8064),
Shahryar Anwer (24K-8077)

| Start here | |
|---|---|
| [Code walkthrough](WALKTHROUGH.md) | Follows one answer through the code |
| [Report](NLP_Grade_Helper_Report.docx) | Approach, experiments, results and limits |
| [Slides](NLP_Grade_Helper_Slides.pptx) | Presentation |
| [Demo run book](NLP_Grade_Helper_Demo_Runbook.docx) | The dashboard, step by step |

In short: on 285 answers to 10 unseen questions, the grader had the highest
correlation with human marks (0.59) but not the lowest average error. Its flags
caught 55 of the 78 marks that were more than 1 mark out of 5 off. It is meant
to help a teacher choose what to check, not to mark alone.

An AI coding assistant (Claude Code) wrote most of the code and drafted the
rubrics and documents. See "Use of AI tools" in the report.

## Setup

Needs Python 3.10 or newer. Run these from the project folder:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -t .
.venv\Scripts\python -m nlp_grade_helper.evaluate
```

On macOS or Linux, use `.venv/bin/python` in place of `.venv\Scripts\python`.

| File | Installs |
|---|---|
| `requirements.txt` | Everything for the graders, feedback, labelling sheets and most tests |
| `requirements-dashboard.txt` | Streamlit, for the dashboard and its test |

The last command grades 12 sample answers. The models it needs download from
Hugging Face on the first run.

On Windows with Smart App Control on, libraries the embedding baseline needs
are blocked. The evaluation then reports the TF-IDF baseline only.

## NLI verdicts

`nlp_grade_helper/grader.py` picks the sentences closest to each concept, asks an NLI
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
2. Run `python -m nlp_grade_helper.mohler`. It writes
   `data/private/mohler/rubric_reference.txt` (20 questions with reference
   answers).
3. Fill in `data/rubrics/mohler.csv`: one row per concept, with weights adding
   up to 5 for each question. Add rows as needed. Write rubrics from the
   question and reference answer only, not from student answers.
4. Run `python -m nlp_grade_helper.mohler` again. It writes `dev/` and `test/` under
   `data/private/mohler/converted/`.

Improve the grader on `dev` only. Run `test` once, for the final results.

To run on Colab, pack a split with `python -m nlp_grade_helper.mohler --zip dev` and
upload it in the last cell of `notebooks/phase2_grader.ipynb`. Each split needs
rubrics for at least 2 questions.

```
python -m nlp_grade_helper.evaluate --questions data/private/mohler/converted/dev/questions.json --answers data/private/mohler/converted/dev/answers.csv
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
using `dev`, so expect somewhat worse results on `test`. Verdicts in the
NLI-only rows use a 50% cutoff.

Without models, an answer that shares no words with the question or rubric gets
zero, which is wrong for some paraphrases.

### Labelling concept verdicts

`python -m nlp_grade_helper.labels` writes `data/private/mohler/verdict_labels.xlsx`
with 40 `dev` answers. Each row shows the question, reference answer, student
answer and concept. Fill in `label` for each concept, reading the answer as a
reply to the question:

- `present`: the answer says it or clearly implies it, in any wording.
- `missing`: the answer does not address it, or is too vague to tell.
- `contradicted`: the answer says something that cannot be true if the concept is.

Where `second_labeller` is set, that person fills in `second_label` without
looking at the first one. Do not look up human marks or the grader's verdicts.

The first 40 answers were labelled by an AI tool, so they were used only to pick
the cutoff for `present`: 1% instead of 50%. On questions left out of that
choice, present-or-not agreed with the AI labels for 58 of 64 concepts, up from
51. This is not an accuracy figure.

`python -m nlp_grade_helper.labels --check` makes a sheet of 20 other answers, which
one team member labelled by hand. Nothing was tuned on these labels. One of the
32 concepts was left blank. Present or not, compared with that person:

| | Agreement | Kappa |
|---|---|---|
| **Grader** | **21 of 31 (68%)** | **0.36** |
| AI labels for the same concepts | 19 of 31 (61%) | 0.20 |
| Always `present` | 21 of 31 (68%) | 0.00 |

- The person agreed with 13 of the 15 concepts the grader called `present`, but
  with only 8 of the 16 it did not. Feedback therefore asks students to check a
  point and never says they missed it.
- The sample is small: the 95% interval is roughly 50% to 81%.
- There was one labeller, who was unsure of some labels, so agreement between
  people is not known. No labels were changed after seeing the grader's verdicts.
- `contradicted` is unreliable and should not be quoted to students.

### Final test

Everything tuned on `dev` is saved in `data/calibration/mohler.json`. The test
run applies that file unchanged, so test marks cannot influence the scores.
After changing the grader or a rubric, make the file again:

```
python -m nlp_grade_helper.evaluate --questions data/private/mohler/converted/dev/questions.json --answers data/private/mohler/converted/dev/answers.csv --evidence data/private/mohler/evidence-dev-base.json --save-settings data/calibration/mohler.json
```

To compare graders on a PC that cannot run the models, add
`--evidence data/private/mohler/evidence-dev-base.json` to the evaluation.

### Final results on `test`

Run once, with the grader frozen at commit `8b9858a`: 285 answers to 10
questions that were never used for tuning. Do not tune on these results.

| Grader | MAE | Pearson | QWK | Within 1 mark of 5 |
|---|---|---|---|---|
| Same score for everyone (`dev` median) | 0.138 | n/a | 0.00 | 87% |
| TF-IDF | 0.160 | 0.21 | 0.16 | |
| Embedding | **0.101** | 0.43 | 0.38 | 82% |
| Words | 0.186 | 0.53 | 0.35 | |
| NLI verdicts only | 0.426 | 0.48 | 0.19 | |
| **Combined** (the grader) | 0.139 | **0.59** | **0.50** | 73% |

- The combined grader does **not** have the lowest error. It is level with
  giving everyone the same score, and the embedding baseline is lower. On `dev`
  its MAE was 0.116.
- It has the highest Pearson and QWK, but its lead in Pearson over plain word
  overlap could be chance (95% interval -0.13 to 0.24).
- The test answers were marked higher: 66% got full marks, against 38% on `dev`.
  The embedding baseline gives full marks to 95% of answers, which suits that.
  On the 37 answers with 3 marks or fewer, its MAE is 0.438, against 0.208 for
  the combined grader.
- The combined grader marks too low, by 0.095 of full marks on average.
- 95% intervals, resampling questions and answers: combined MAE 0.102 to 0.177;
  combined minus embedding MAE -0.003 to 0.077; combined Pearson 0.33 to 0.77;
  combined minus embedding Pearson 0.03 to 0.39.

Review flags covered 88 answers (31%) and 55 of the 78 marks that were more than
1 mark off:

| Group | Answers | Predicted within 1 mark | Actual |
|---|---|---|---|
| No clear link to the question | 10 | 38% | 30% |
| Low score | 63 | 62% | 40% |
| Good score but no rubric point found | 15 | 66% | 33% |
| Not flagged | 197 | 90% | 88% |

The confidence of unflagged marks held up. Flagged marks were less reliable than
predicted.

## Feedback

`nlp_grade_helper/feedback.py` turns verdicts into feedback: what the student did
well, with a quote from their answer, and which points to check. An LLM words
two sentences per rubric concept with `notebooks/phase3_feedback.ipynb`, which
tries two models so the better one can be chosen. They never see student
answers. Sentences that break a rule get one retry, then plain wording. The
sentences are saved in `data/feedback/`, where a person must review them before
use.

```
python -m nlp_grade_helper.feedback --questions data/private/mohler/converted/dev/questions.json --answers data/private/mohler/converted/dev/answers.csv --evidence data/private/mohler/evidence-dev-base.json --settings data/calibration/mohler.json --out data/private/mohler/feedback-dev.csv
```

Add `--bank` with a reviewed file, such as
`data/feedback/mohler-dev-phi-4-mini.json`, to use the LLM's wording. Without it,
plain wording is used. Feedback never tells a student they were wrong, because
the verdicts are not reliable enough. Answers with no visible link to the
question get a note that a teacher should look at them.

## Review flags

`nlp_grade_helper/review.py` flags marks a teacher should check. Confidence is the
share of similar `dev` answers whose mark was within 1 of 5 of the human mark.
Results on `dev`, with scores and confidence tuned without each question:

| Group | Answers | Within 1 mark | MAE |
|---|---|---|---|
| No clear link to the question | 11 | 36% | 0.327 |
| Low score (under 70%) | 77 | 62% | 0.158 |
| Good score but no rubric point found | 51 | 67% | 0.151 |
| **Not flagged** | **144** | **91%** | **0.065** |

Flags cover 49% of the answers and 53 of the 66 marks that are further off. The
groups and the 70% cutoff were chosen on `dev`, so expect somewhat worse results
on `test`. `contradicted` verdicts and the NLI model's own certainty did not
predict wrong marks, so they are not used.

The evaluation prints this table. The feedback CSV has `needs_review`,
`review_reason` and `confidence` columns for the teacher. Add
`--review-below 0.65` to flag only low scores and answers with no clear link.

## Dashboard

```
.venv\Scripts\python -m pip install -r requirements-dashboard.txt
.venv\Scripts\python -m streamlit run dashboard.py
```

A teacher goes through the flagged answers, accepts or corrects each mark, edits
the feedback and exports a CSV. It shows answers that were already graded; new
answers need a Colab run first. Only this PC can open it.

- Decisions are saved in `data/private/mohler/decisions-dev.json`. The grader's
  marks are never changed.
- The human marks in the dataset are not shown, so they cannot influence the
  teacher.
- In the export, flagged answers nobody has reviewed have no mark or feedback.
- Edits are kept only after Save. Moving to another answer drops them.
- A decision is ignored, with a warning, if the answer or rubric changes later.

To open other files, add options after `--`, for example
`streamlit run dashboard.py -- --answers a.csv --decisions decisions.json`.

## Running on Google Colab

1. Build the upload file: `python scripts/make_colab_zip.py`
2. In Colab, choose File > Upload notebook and pick `notebooks/phase1_baselines.ipynb`.
3. Run the cells in order, uploading `nlp_grade_helper-colab.zip` when asked.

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
| `nlp_grade_helper/models.py` | Shared data types, including the grader's output |
| `nlp_grade_helper/loader.py` | Reads and validates input files |
| `nlp_grade_helper/text.py` | Sentence splitting |
| `nlp_grade_helper/baselines.py` | TF-IDF and embedding graders |
| `nlp_grade_helper/grader.py` | NLI verdicts per concept |
| `nlp_grade_helper/overlap.py` | Word overlap that ignores question words |
| `nlp_grade_helper/evidence.py` | Saves and reloads model outputs |
| `nlp_grade_helper/combined.py` | Partial-credit scoring |
| `nlp_grade_helper/feedback.py` | Student feedback |
| `nlp_grade_helper/review.py` | Confidence and flags for teacher review |
| `nlp_grade_helper/teacher.py` | Saves teacher decisions and exports final marks |
| `dashboard.py` | Teacher dashboard (Streamlit) |
| `nlp_grade_helper/labels.py` | Sheets for labelling verdicts by hand |
| `nlp_grade_helper/mohler.py` | Converts the Mohler dataset |
| `nlp_grade_helper/evaluate.py` | Scores graders against human marks |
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

- [x] 0. Setup and data
- [x] 1. Baselines
- [x] 2. Core grader
- [x] 3. Feedback
- [x] 4. Confidence
- [x] 5. Dashboard (reviews answers that were already graded)
- [x] 6. Evaluation and report
