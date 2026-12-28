# Code walkthrough

This guide follows one student answer through the code, from the input file to
the teacher's final mark. Read it next to the files it links to. For setup and
all results, see the [README](README.md).

## The big picture

```
questions.json + answers.csv
        |
   loader.py          read and check the files
        |
   evidence.py        measure each answer (this is where the models run)
     |- overlap.py      shared words
     |- baselines.py    embedding similarity (all-MiniLM-L6-v2)
     |- grader.py       NLI support for each rubric point (nli-deberta-v3-base)
        |
   combined.py        turn the measures into a mark with partial credit
        |
   review.py          confidence, and whether a teacher should check the mark
        |
   feedback.py        build the feedback text
        |
   dashboard.py       the teacher accepts or corrects, then exports a CSV
   (teacher.py)
```

The models run only in the `evidence.py` step, and their outputs are saved to a
file. Everything after that is plain Python, so experiments are quick and
repeatable, and the dashboard needs no models or GPU.

## Follow one answer

The question is "What is the main advantage of linked lists over arrays?" The
rubric point is "The length of a linked list can change." A student writes
"its resizeable".

### 1. Read the input: [`loader.py`](nlp_grade_helper/loader.py), [`models.py`](nlp_grade_helper/models.py)

`load_questions` and `load_answers` read the files into the small data classes
in `models.py` (`Question`, `Concept`, `Answer`). A "concept" in the code is a
rubric point in the report. Mistakes such as a missing column or an unknown
question stop the program with a clear `DataError`.

### 2. Measure the answer: [`evidence.py`](nlp_grade_helper/evidence.py)

`collect` gathers these measures for each answer:

| Measure | Where | What it asks |
|---|---|---|
| Word overlap | `overlap` in [`overlap.py`](nlp_grade_helper/overlap.py) | How many of the expected words appear? Words from the question do not count. |
| Embedding similarity | `embedding_similarity` in [`baselines.py`](nlp_grade_helper/baselines.py) | Does it mean something similar? |
| NLI support | `nli_evidence` in [`grader.py`](nlp_grade_helper/grader.py) | Does it support or contradict the rubric point? |

`nli_evidence` puts the question in front of the answer, because a fragment such
as "push" means nothing alone. `save` and `load` store the results with a
fingerprint of the input, so old results cannot be used with changed files.

"its resizeable" shares no words with the question or rubric, and the models see
no clear link either.

### 3. Give a mark: [`combined.py`](nlp_grade_helper/combined.py)

```
share of marks = base + sum(weight * feature)
```

- `features` prepares the four measures as numbers between 0 and 1.
- `fit` finds the base and weights from human marks. Weights cannot be negative,
  so more evidence never lowers a mark.
- `combined_grade` applies them. It also decides which rubric points were found
  (`PRESENT_AT`, a 1% cutoff).
- `is_unrelated` finds answers with no visible link to the question. They get 0.

Our example is treated as unrelated and gets **0**. That is wrong: the human
marker gave it 5. The next step is why this does not go unnoticed.

### 4. Decide whether to flag it: [`review.py`](nlp_grade_helper/review.py)

`group` puts every mark into one of four groups: no clear link to the question,
low score, good score but no rubric point found, or clear. `fit_confidence`
measures how often marks in each group were within 1 mark of a human's on the
development data. `with_review` flags the mark if that share is too low.

Our example is flagged as "no clear link to the question", with 38% confidence.

### 5. Write the feedback: [`feedback.py`](nlp_grade_helper/feedback.py)

An LLM words two sentences per rubric point in advance (`make_bank`): one for
students who covered it and one asking them to check it. It never sees student
answers. `problem` refuses sentences that break a rule, and `plain_wording` is
used instead. `feedback_body` then picks the sentences for each student.

### 6. The teacher decides: [`dashboard.py`](dashboard.py), [`teacher.py`](nlp_grade_helper/teacher.py)

`dashboard.py` is the Streamlit page. `teacher.py` holds the logic behind it:
`save_decision` stores the teacher's mark separately from the grader's, and
`export_csv` leaves flagged answers blank until someone has reviewed them. Here
the teacher changes the 0 to a 5.

## How the experiments work: [`evaluate.py`](nlp_grade_helper/evaluate.py)

- `constant_grades`, `threshold_grades` and `combined_grades` run the simple
  graders and ours on the same answers.
- On development data, `cross_validated_grades` and its helpers grade each
  question with settings tuned on the other questions.
- `Settings` saves the tuned values to
  [`data/calibration/mohler.json`](data/calibration/mohler.json). The final test
  used that file unchanged.
- `metrics` calculates MAE, Pearson correlation and quadratic weighted kappa.
- `print_review` prints the review-flag table.

## Other files

| File | Purpose |
|---|---|
| [`mohler.py`](nlp_grade_helper/mohler.py) | Converts the public Mohler dataset and splits it by question |
| [`labels.py`](nlp_grade_helper/labels.py) | Makes the Excel sheets for labelling rubric points by hand |
| [`text.py`](nlp_grade_helper/text.py) | Splits answers into sentences |
| [`make_colab_zip.py`](scripts/make_colab_zip.py) | Packs the code for Google Colab |
| [`phase1_baselines.ipynb`](notebooks/phase1_baselines.ipynb) | Runs the first similarity graders |
| [`phase2_grader.ipynb`](notebooks/phase2_grader.ipynb) | Runs the NLI and combined graders |
| [`phase3_feedback.ipynb`](notebooks/phase3_feedback.ipynb) | Words the feedback with two LLMs |
| [`tests/`](tests) | 62 unit tests, which need no models |

## What you can run

| Goal | What you need |
|---|---|
| Run the tests | Only the installed packages |
| Grade the 12 sample answers | The packages. The models download on the first run. |
| Repeat the results in the report | The Mohler dataset, and Google Colab or a PC that can run the models. See "Mohler dataset" in the README. |
| Open the dashboard | The Mohler dataset and the model outputs from the Colab run |

The dataset and model outputs are not in this repository, because they contain
student answers. The [demo run book](NLP_Grade_Helper_Demo_Runbook.docx) shows
what the dashboard looks like.
