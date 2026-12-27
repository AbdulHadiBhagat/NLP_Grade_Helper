"""Convert the Mohler short answer dataset into our input formats.

    python -m nlp_grade_helper.mohler

The first run writes a blank rubric file and a reference sheet to write it
from. Later runs convert every question whose rubric is filled in, into
separate dev and test folders.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

from .loader import DataError

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "private" / "mohler" / "extracted" / "data"
OUTPUT = ROOT / "data" / "private" / "mohler" / "converted"
RUBRICS = ROOT / "data" / "rubrics" / "mohler.csv"
MAX_SCORE = 5.0  # the dataset's grade scale
BATCH = 20  # questions offered for rubric writing


def assign_splits(ids: list[str]) -> dict[str, str]:
    """Fixed pseudo-random order, alternating dev and test.

    Ordering by hash keeps the split the same on every machine.
    """
    ordered = sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    return {qid: ("dev", "test")[n % 2] for n, qid in enumerate(ordered)}


def clean(line: str, question_id: str) -> str:
    """One sentence per line, without the id prefix or tokenizer artefacts."""
    line = re.sub(rf"^\s*{re.escape(question_id)}(\s+|$)", "", line)
    line = line.replace("-LRB-", "(").replace("-RRB-", ")")
    return "\n".join(s.strip() for s in line.split("<STOP>") if s.strip())


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _by_id(path: Path) -> dict[str, str]:
    """Read the questions or answers file, where each line starts with an id."""
    entries = {}
    for line in filter(str.strip, _lines(path)):
        question_id = line.split()[0]
        entries[question_id] = clean(line, question_id).replace("\n", " ")
    return entries


def used_ids(source: Path) -> list[str]:
    """Question ids, leaving out those the dataset marks with '#'."""
    lines = (line.strip() for line in _lines(source / "docs" / "files"))
    return [line for line in lines if line and not line.startswith("#")]


def read_answers(source: Path, question_id: str) -> list[tuple[str, float]]:
    """(answer text, average human score) for each student."""
    texts = _lines(source / "sent" / question_id)
    scores = [float(s) for s in _lines(source / "scores" / question_id / "ave") if s.strip()]
    if len(texts) != len(scores):
        raise DataError(
            f"{question_id}: {len(texts)} answers but {len(scores)} scores"
        )
    return [(clean(text, question_id), score) for text, score in zip(texts, scores)]


def write_template(source: Path, rubrics: Path, sheet: Path) -> None:
    splits = assign_splits(used_ids(source))
    chosen = list(splits)[:BATCH]  # already in hash order
    questions = _by_id(source / "sent" / "questions")
    references = _by_id(source / "sent" / "answers")

    rubrics.parent.mkdir(parents=True, exist_ok=True)
    with open(rubrics, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question_id", "weight", "concept"])
        writer.writerows([qid, "", ""] for qid in chosen)

    sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.write_text(
        "".join(
            f"{qid} ({splits[qid]})\nQuestion: {questions[qid]}\n"
            f"Reference answer: {references[qid]}\n\n"
            for qid in chosen
        ),
        encoding="utf-8",
    )


def read_rubrics(path: Path) -> dict[str, list[tuple[float, str]]]:
    """Completed rubrics only. Untouched questions are left out."""
    rows: dict[str, list[tuple[str, str]]] = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            entry = ((row["weight"] or "").strip(), (row["concept"] or "").strip())
            if any(entry):
                rows.setdefault(row["question_id"].strip(), []).append(entry)

    rubrics = {}
    for question_id, entries in rows.items():
        try:
            concepts = [(float(weight), text) for weight, text in entries]
        except ValueError:
            raise DataError(f"{question_id}: every concept needs a number as weight") from None
        if not all(text and weight > 0 for weight, text in concepts):
            raise DataError(f"{question_id}: needs concept text and a positive weight")
        if not math.isclose(sum(w for w, _ in concepts), MAX_SCORE):
            raise DataError(f"{question_id}: weights must add up to {MAX_SCORE:g}")
        rubrics[question_id] = concepts
    return rubrics


def convert(source: Path, rubrics_path: Path, output: Path) -> dict[str, int]:
    """Write dev and test folders. Returns the question count of each."""
    splits = assign_splits(used_ids(source))
    rubrics = read_rubrics(rubrics_path)
    unknown = sorted(set(rubrics) - set(splits))
    if unknown:
        raise DataError(f"unknown question ids in rubric file: {unknown}")
    questions = _by_id(source / "sent" / "questions")
    references = _by_id(source / "sent" / "answers")

    counts = {}
    for split in ("dev", "test"):
        ids = [qid for qid in splits if splits[qid] == split and qid in rubrics]
        counts[split] = len(ids)
        folder = output / split
        folder.mkdir(parents=True, exist_ok=True)
        items = [
            {
                "id": qid,
                "text": questions[qid],
                "model_answer": references[qid],
                "concepts": [
                    {"id": f"c{n}", "text": text, "weight": weight}
                    for n, (weight, text) in enumerate(rubrics[qid], start=1)
                ],
            }
            for qid in ids
        ]
        (folder / "questions.json").write_text(
            json.dumps({"questions": items}, indent=2), encoding="utf-8"
        )
        with open(folder / "answers.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["question_id", "student_id", "answer", "human_score"])
            for qid in ids:
                for n, (text, score) in enumerate(read_answers(source, qid)):
                    writer.writerow([qid, f"s{n:02d}", text, score])
    return counts


def pack(output: Path, split: str, target: Path) -> None:
    """Zip one converted split for upload to Colab."""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("questions.json", "answers.csv"):
            archive.write(output / split / name, f"mohler/{split}/{name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--rubrics", type=Path, default=RUBRICS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--zip", choices=["dev", "test"], help="also pack one split for Colab"
    )
    args = parser.parse_args()

    if not args.source.is_dir():
        raise SystemExit(f"dataset not found: {args.source} (see README)")
    sheet = args.output.parent / "rubric_reference.txt"
    if not args.rubrics.exists():
        write_template(args.source, args.rubrics, sheet)
        print(f"wrote blank rubrics: {args.rubrics}")
        print(f"write them from:     {sheet}")
        return
    counts = convert(args.source, args.rubrics, args.output)
    if not any(counts.values()):
        print(f"no rubrics filled in yet: {args.rubrics}")
    else:
        print(f"converted {counts['dev']} dev and {counts['test']} test questions to {args.output}")
    if args.zip:
        # The evaluation tunes baseline thresholds on other questions.
        if counts[args.zip] < 2:
            raise SystemExit(f"fill in rubrics for at least 2 {args.zip} questions first")
        target = ROOT / f"nlp_grade_helper-mohler-{args.zip}.zip"
        pack(args.output, args.zip, target)
        print(f"packed for Colab: {target}")


if __name__ == "__main__":
    main()
