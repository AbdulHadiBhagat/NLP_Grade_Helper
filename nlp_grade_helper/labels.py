"""Make a blank sheet for labelling concept verdicts by hand.

    python -m nlp_grade_helper.labels           # 40 answers
    python -m nlp_grade_helper.labels --check   # 20 other answers, to check the first

Uses dev answers only. The sheet leaves out human marks and the grader's own
verdicts, so neither can influence the person labelling.
"""

import argparse
import hashlib
import math
from collections.abc import Sequence
from pathlib import Path

from .loader import load_answers, load_questions
from .mohler import OUTPUT
from .models import Answer, Question, Verdict

SHEET = OUTPUT.parent / "verdict_labels.xlsx"
CHECK_SHEET = OUTPUT.parent / "verdict_labels_check.xlsx"
PER_QUESTION = 4
LABELLERS = "ABC"
# One answer in this many is also labelled by a second person.
SECOND_EVERY = 5


def _order(answer: Answer) -> str:
    """Fixed pseudo-random order, the same on every machine."""
    return hashlib.sha256(f"{answer.question_id}/{answer.student_id}".encode()).hexdigest()


def choose(answers: Sequence[Answer], count: int = PER_QUESTION) -> list[Answer]:
    """Answers to one question, spread from the lowest marks to the highest.

    A plain random pick would be mostly full-mark answers, with few missing or
    contradicted concepts to learn from.
    """
    unique = {a.text.lower(): a for a in sorted(answers, key=_order) if a.text}
    ranked = sorted(unique.values(), key=lambda a: (a.human_score, _order(a)))
    count = min(count, len(ranked))
    bands = [
        ranked[len(ranked) * i // count : len(ranked) * (i + 1) // count]
        for i in range(count)
    ]
    # Sorting by hash hides which band an answer came from.
    return sorted((min(band, key=_order) for band in bands), key=_order)


def unused(answers: Sequence[Answer]) -> list[Answer]:
    """Answers whose text is not in the first sheet."""
    taken = {
        (a.question_id, a.text.lower())
        for question_id in {a.question_id for a in answers}
        for a in choose([a for a in answers if a.question_id == question_id])
    }
    return [a for a in answers if (a.question_id, a.text.lower()) not in taken]


def rows(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    count: int = PER_QUESTION,
) -> list[dict]:
    result = []
    number = 0
    for question in questions.values():
        for answer in choose(
            [a for a in answers if a.question_id == question.id], count
        ):
            first = LABELLERS[number % len(LABELLERS)]
            second = LABELLERS[(number + 1) % len(LABELLERS)]
            for concept in question.concepts:
                result.append(
                    {
                        # Text ids, because Excel can turn "8.3" into a date.
                        "id": f"q{question.id}-{answer.student_id}-{concept.id}",
                        "labeller": first,
                        "question": question.text,
                        "reference_answer": question.model_answer,
                        "student_answer": answer.text,
                        "concept": concept.text,
                        "label": "",
                        "second_labeller": second if number % SECOND_EVERY == 0 else "",
                        "second_label": "",
                    }
                )
            number += 1
    return result


GUIDE = [
    ("What to do", ""),
    ("1", "Agree who is A, B and C. Your letter is in the 'labeller' column."),
    ("2", "On the Labels sheet, filter 'labeller' to your letter."),
    ("3", "For each row: does the student answer express the concept? Pick a label in the yellow cell."),
    ("4", "Then filter 'second_labeller' to your letter and fill in 'second_label'. "
          "Do not look at the first label or discuss it before both are done."),
    ("", ""),
    ("Labels", ""),
    ("present", "The answer says it or clearly implies it, in any wording. "
                "Read the answer as a reply to the question."),
    ("missing", "The answer does not mention it, or is too vague to tell."),
    ("contradicted", "The answer says something that cannot be true if the concept is."),
    ("", ""),
    ("Example (made up)", ""),
    ("question", "What is the capital of France?"),
    ("concept", "The capital of France is Paris."),
    ("present", "Student answer: 'paris'"),
    ("missing", "Student answer: 'a big city'"),
    ("contradicted", "Student answer: 'Lyon'"),
    ("", ""),
    ("Please note", ""),
    ("", "The reference answer is only there for context. Judge the concept, not the whole answer."),
    ("", "Only edit yellow cells. Do not change the 'id' column."),
    ("", "Label by hand. Do not use an AI tool: these labels are there to check one."),
    ("", "Do not look up the human marks or the grader's verdicts."),
]

WIDTHS = {
    "id": 13, "labeller": 10, "question": 30, "reference_answer": 34,
    "student_answer": 48, "concept": 34, "label": 14, "second_labeller": 16,
    "second_label": 14,
}


def write_workbook(table: Sequence[dict], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    body, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    heading = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    wrap = Alignment(wrap_text=True, vertical="top")
    dark = PatternFill("solid", fgColor="305496")
    yellow = PatternFill("solid", fgColor="FFFF99")
    line = Border(top=Side(style="medium", color="808080"))

    book = Workbook()
    guide = book.active
    guide.title = "Instructions"
    guide.column_dimensions["A"].width = 20
    guide.column_dimensions["B"].width = 95
    for name, text in GUIDE:
        guide.append([name, text])
        is_title = bool(name) and not text
        for cell in guide[guide.max_row]:
            cell.font = bold if is_title or cell.column == 1 else body
            cell.alignment = wrap

    sheet = book.create_sheet("Labels")
    columns = list(table[0])
    sheet.append(columns)
    for cell in sheet[1]:
        cell.font, cell.fill, cell.alignment = heading, dark, wrap
    previous = None
    for row in table:
        sheet.append([row[c] for c in columns])
        number = sheet.max_row
        answer_id = row["id"].rsplit("-", 1)[0]
        for name, cell in zip(columns, sheet[number]):
            cell.font, cell.alignment = body, wrap
            # Text such as "= ..." must not turn into a formula.
            if cell.data_type == "f":
                cell.data_type = "s"
            if answer_id != previous:
                cell.border = line
            if name == "label" or (name == "second_label" and row["second_labeller"]):
                cell.fill = yellow
        previous = answer_id
        # Excel does not fit row heights by itself when a file is generated.
        lines = max(
            sum(math.ceil(len(part) / (WIDTHS[c] * 0.95)) or 1 for part in row[c].split("\n"))
            for c in columns
        )
        sheet.row_dimensions[number].height = 13.5 * lines + 4

    for number, name in enumerate(columns, start=1):
        sheet.column_dimensions[get_column_letter(number)].width = WIDTHS[name]
    options = DataValidation(
        type="list", formula1='"' + ",".join(v.value for v in Verdict) + '"',
        allow_blank=True, showErrorMessage=True, errorTitle="Label",
        error="Choose present, missing or contradicted.",
    )
    sheet.add_data_validation(options)
    for name in ("label", "second_label"):
        letter = get_column_letter(columns.index(name) + 1)
        options.add(f"{letter}2:{letter}{sheet.max_row}")
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToHeight = 0
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.print_title_rows = "1:1"
    book.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="answers not in the first sheet")
    args = parser.parse_args()
    target = CHECK_SHEET if args.check else SHEET
    if target.exists():
        raise SystemExit(f"already exists, not overwriting: {target}")
    questions = load_questions(OUTPUT / "dev" / "questions.json")
    answers = load_answers(OUTPUT / "dev" / "answers.csv", questions)
    if args.check:
        answers = unused(answers)
    table = rows(questions, answers, 2 if args.check else PER_QUESTION)
    write_workbook(table, target)
    print(f"wrote {len(table)} labels to fill in: {target}")


if __name__ == "__main__":
    main()
