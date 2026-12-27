"""Zip the code and sample data for upload to Google Colab.

Only the listed paths are packed, so private data is never included.
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = ["nlp_grade_helper/*.py", "tests/*.py", "data/sample/*", "data/calibration/*.json", "requirements.txt"]
TARGET = ROOT / "nlp_grade_helper-colab.zip"

with zipfile.ZipFile(TARGET, "w", zipfile.ZIP_DEFLATED) as archive:
    for pattern in INCLUDE:
        for path in sorted(ROOT.glob(pattern)):
            archive.write(path, path.relative_to(ROOT).as_posix())
    print(f"{TARGET.name}: {len(archive.namelist())} files")
