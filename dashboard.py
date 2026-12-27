"""Teacher dashboard for marks the grader has already given.

    .venv\\Scripts\\python -m streamlit run dashboard.py

Other files can be opened with options after a `--`, for example
`-- --answers a.csv --decisions decisions.json`. No models run here.

Student text is always shown with st.text or a text box, never as Markdown,
so nothing in an answer can add links or images to the page.
"""

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

import streamlit as st

from nlp_grade_helper import teacher
from nlp_grade_helper.models import Verdict

ROOT = Path(__file__).resolve().parent
DEV = ROOT / "data" / "private" / "mohler"

SHOW_WAITING = "Waiting for review"
SHOW_REVIEWED = "Reviewed"
SHOW_UNFLAGGED = "Not flagged"
SHOW_ALL = "All answers"
ANY = "Any"


def options() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=DEV / "converted/dev/questions.json")
    parser.add_argument("--answers", default=DEV / "converted/dev/answers.csv")
    parser.add_argument("--evidence", default=DEV / "evidence-dev-base.json")
    parser.add_argument("--settings", default=ROOT / "data/calibration/mohler.json")
    parser.add_argument(
        "--bank", default=ROOT / "data/feedback/mohler-dev-phi-4-mini.json"
    )
    parser.add_argument("--decisions", default=DEV / "decisions-dev.json")
    return parser.parse_args()


@st.cache_resource(show_spinner="Loading answers")
def load_items(files: tuple[str, ...], changed: tuple[float, ...]):
    """Loaded again only when one of the files changes."""
    return teacher.load_items(*files)


def back_to_start() -> None:
    st.session_state.position = 0


def move(step: int) -> None:
    st.session_state.position += step


def save(path, item, leaves_list: bool) -> None:
    try:
        teacher.save_decision(
            path,
            item,
            st.session_state[f"mark {item.key}"],
            st.session_state[f"text {item.key}"],
        )
    except OSError as error:
        st.session_state.message = ("error", f"Not saved: {error}")
        return
    st.session_state.message = ("success", f"Saved {item.key}.")
    if not leaves_list:
        move(1)


def undo(path, item) -> None:
    teacher.remove_decision(path, item)
    # Show the grader's suggestions again.
    for name in ("mark", "text"):
        st.session_state.pop(f"{name} {item.key}", None)
    st.session_state.message = ("success", f"Removed your decision on {item.key}.")


def choose(items, decisions):
    left, middle, right = st.columns(3)
    show = left.selectbox(
        "Show",
        [SHOW_WAITING, SHOW_REVIEWED, SHOW_UNFLAGGED, SHOW_ALL],
        on_change=back_to_start,
    )
    question_ids = list(dict.fromkeys(i.question.id for i in items))
    question = middle.selectbox(
        "Question", [ANY, *sorted(question_ids)], on_change=back_to_start
    )
    reasons = sorted({i.result.review_reason for i in items if i.result.needs_review})
    reason = right.selectbox("Reason for flag", [ANY, *reasons], on_change=back_to_start)

    def wanted(item):
        decision = decisions.get(item.key)
        return (
            (question == ANY or item.question.id == question)
            and (reason == ANY or item.result.review_reason == reason)
            and {
                SHOW_WAITING: teacher.status(item, decision) == teacher.WAITING,
                SHOW_REVIEWED: decision is not None,
                SHOW_UNFLAGGED: not item.result.needs_review,
                SHOW_ALL: True,
            }[show]
        )

    return show, [i for i in items if wanted(i)]


def review_page(items, decisions, path) -> None:
    show, chosen = choose(items, decisions)
    kind, message = st.session_state.pop("message", (None, None))
    if message:
        getattr(st, kind)(message)
    if not chosen:
        st.info("No answers match these filters.")
        return
    position = min(max(st.session_state.setdefault("position", 0), 0), len(chosen) - 1)
    st.session_state.position = position
    item = chosen[position]
    decision = decisions.get(item.key)

    back, count, forward = st.columns([1, 2, 1], vertical_alignment="center")
    back.button("Previous", on_click=move, args=(-1,), disabled=position == 0, width="stretch")
    count.text(f"{position + 1} of {len(chosen)}: question {item.question.id}, "
               f"student {item.answer.student_id}")
    forward.button("Next", on_click=move, args=(1,), disabled=position == len(chosen) - 1,
                   width="stretch")

    text, marks = st.columns(2, gap="large")
    with text:
        st.subheader("Question")
        st.text(item.question.text)
        st.subheader("Student's answer")
        with st.container(border=True):
            st.text(item.answer.text or "(empty)")
        st.subheader("Reference answer")
        st.text(item.question.model_answer)
        st.subheader("Rubric points")
        for concept, found in zip(item.question.concepts, item.result.concepts):
            present = found.verdict is Verdict.PRESENT
            with st.container(border=True):
                (st.success if present else st.info)("Found" if present else "Not found")
                st.text(concept.text)
                if present and found.evidence:
                    st.text(f'From the answer: "{found.evidence}"')
    with marks:
        st.subheader("Grader's suggestion")
        if item.result.needs_review:
            st.warning(f"Please check: {item.result.review_reason}")
        score, sure = st.columns(2)
        score.metric("Mark", f"{item.suggested:g} / {item.question.max_score:g}")
        sure.metric(
            "Confidence",
            f"{item.result.confidence:.0%}",
            help="How often similar marks were within 1 mark of a human's.",
        )
        st.subheader("Your decision")
        if decision:
            st.success(f"You {teacher.status(item, decision)} this mark.")
        st.number_input(
            "Mark",
            min_value=0.0,
            max_value=float(item.question.max_score),
            value=float(decision.score if decision else item.suggested),
            step=0.5,
            key=f"mark {item.key}",
        )
        st.text_area(
            "Feedback for the student",
            value=decision.feedback if decision else item.feedback,
            height=300,
            key=f"text {item.key}",
            help="The mark is added above this text when you export.",
        )
        st.button(
            "Save",
            type="primary",
            on_click=save,
            args=(path, item, show == SHOW_WAITING),
            width="stretch",
        )
        if decision:
            st.button("Undo my decision", on_click=undo, args=(path, item), width="stretch")


def overview_page(items, decisions) -> None:
    counts = Counter(teacher.status(i, decisions.get(i.key)) for i in items)
    flagged = sum(i.result.needs_review for i in items)
    waiting = counts[teacher.WAITING]
    for column, (label, value) in zip(
        st.columns(4),
        [
            ("Waiting for review", waiting),
            ("Accepted", counts[teacher.ACCEPTED]),
            ("Corrected", counts[teacher.CORRECTED]),
            ("Not flagged or checked", counts[teacher.NOT_CHECKED]),
        ],
    ):
        column.metric(label, value)
    if flagged:
        st.progress((flagged - waiting) / flagged,
                    f"{flagged - waiting} of {flagged} flagged answers reviewed")

    st.subheader("By question")
    rows = []
    for question_id in sorted({i.question.id for i in items}):
        group = [i for i in items if i.question.id == question_id]
        finals = [teacher.final_score(i, decisions.get(i.key)) for i in group]
        known = [f for f in finals if f is not None]
        rows.append(
            {
                "Question": question_id,
                "Text": group[0].question.text,
                "Answers": len(group),
                "Waiting": finals.count(None),
                "Average suggested mark": round(fmean(i.suggested for i in group), 2),
                "Average final mark": round(fmean(known), 2) if known else None,
            }
        )
    st.dataframe(rows, hide_index=True)
    st.caption("The final average leaves out answers still waiting for review.")

    st.subheader("Export")
    if waiting:
        st.warning(f"{waiting} flagged answers have no final mark yet. "
                   "They will be blank in the file.")
    st.download_button(
        "Download marks and feedback (CSV)",
        teacher.export_csv(items, decisions),
        file_name="final-marks.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="NLP_Grade_Helper review", layout="wide")
    st.title("NLP_Grade_Helper")
    args = options()
    files = tuple(
        str(f) for f in (args.questions, args.answers, args.evidence, args.settings, args.bank)
    )
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        st.error("These files are missing. See the README for how to make them.")
        for name in missing:
            st.text(name)
        st.stop()
    items = load_items(files, tuple(Path(f).stat().st_mtime for f in files))
    saved = teacher.load_decisions(args.decisions)
    decisions = teacher.current(items, saved)
    if len(saved) > len(decisions):
        st.warning(f"{len(saved) - len(decisions)} saved decisions are not used, because "
                   "the answer or rubric has changed since.")
    page = st.segmented_control(
        "Page", ["Review", "Overview"], default="Review", label_visibility="collapsed"
    )
    if page == "Overview":
        overview_page(items, decisions)
    else:
        review_page(items, decisions, args.decisions)


main()
