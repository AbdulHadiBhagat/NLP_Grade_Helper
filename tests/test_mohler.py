"""Runs the converter on a tiny made-up dataset in the Mohler layout."""

import tempfile
import unittest
import zipfile
from pathlib import Path

from nlp_grade_helper.loader import DataError, load_answers, load_questions
from nlp_grade_helper.mohler import (
    assign_splits,
    clean,
    convert,
    pack,
    read_rubrics,
    write_template,
)

IDS = ["1.1", "1.2", "2.1", "2.2"]


def make_source(root: Path) -> Path:
    files = {
        "docs/files": "\n".join([*IDS, "#3.1"]),
        "sent/questions": "".join(f"{i} Why {i}? <STOP>\n" for i in IDS),
        "sent/answers": "".join(f"{i} Because {i}. <STOP>\n" for i in IDS),
    }
    for i in IDS:
        files[f"sent/{i}"] = f"{i} One -LRB- a -RRB- . <STOP> Two . <STOP>\n{i} <STOP>\n"
        files[f"scores/{i}/ave"] = "3.5\n0\n"
    for name, text in files.items():
        path = root / "source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root / "source"


class MohlerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = make_source(self.root)
        self.rubrics = self.root / "rubrics.csv"

    def write_rubrics(self, *rows):
        self.rubrics.write_text(
            "question_id,weight,concept\n" + "\n".join(rows) + "\n", encoding="utf-8"
        )

    def test_clean(self):
        self.assertEqual(clean("1.1 A -LRB- b -RRB- <STOP> C <STOP>", "1.1"), "A ( b )\nC")
        self.assertEqual(clean("1.1 <STOP>", "1.1"), "")

    def test_split_is_balanced_and_ignores_input_order(self):
        splits = assign_splits(IDS)
        self.assertEqual(splits, assign_splits(IDS[::-1]))
        self.assertEqual(sorted(splits.values()), ["dev", "dev", "test", "test"])

    def test_blank_template_converts_nothing(self):
        write_template(self.source, self.rubrics, self.root / "sheet.txt")
        self.assertEqual(read_rubrics(self.rubrics), {})
        self.assertIn("Reference answer: Because 1.1.", (self.root / "sheet.txt").read_text())

    def test_converted_files_load(self):
        self.write_rubrics("1.1,3,first", "1.1,2,second", "1.2,,")
        counts = convert(self.source, self.rubrics, self.root / "out")
        self.assertEqual(sum(counts.values()), 1)
        folder = self.root / "out" / assign_splits(IDS)["1.1"]
        questions = load_questions(folder / "questions.json")
        first, second = load_answers(folder / "answers.csv", questions)
        self.assertEqual(first.text, "One ( a ) .\nTwo .")
        self.assertEqual((first.human_score, second.text), (3.5, ""))

    def test_pack_holds_only_the_chosen_split(self):
        self.write_rubrics("1.1,5,text")
        convert(self.source, self.rubrics, self.root / "out")
        pack(self.root / "out", "dev", self.root / "dev.zip")
        with zipfile.ZipFile(self.root / "dev.zip") as archive:
            self.assertEqual(
                archive.namelist(),
                ["mohler/dev/questions.json", "mohler/dev/answers.csv"],
            )

    def test_bad_rubrics_are_rejected(self):
        for row in ["1.1,4,short of five", "1.1,five,text", "1.1,5,", "9.9,5,unknown"]:
            with self.subTest(row), self.assertRaises(DataError):
                self.write_rubrics(row)
                convert(self.source, self.rubrics, self.root / "out")


if __name__ == "__main__":
    unittest.main()
