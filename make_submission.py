"""Package only the current experiment and report artifacts."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = [ROOT / name for name in (
    "README.md", "requirements.txt", "fts_experiment.py",
    "make_report.py", "make_english_report.py", "make_submission.py", "compare_ferrifuzz.py",
    "report/main.tex", "report/english.tex", "report/ferrifuzz_fa.tex", "report/ferrifuzz_en.tex",
)]
FILES.extend((ROOT / "results").glob("*/*.csv"))
FILES.extend((ROOT / "results").glob("*/*.json"))
FILES.extend((ROOT / "report/generated").glob("*.tex"))
FILES.extend((ROOT / "report/generated_english").glob("*.tex"))
FILES.extend((ROOT / "report/figures").glob("*.png"))
for filename in ("main.pdf", "english.pdf"):
    pdf = ROOT / "report" / filename
    if pdf.is_file():
        FILES.append(pdf)
    else:
        print(f"report/{filename} is missing. Packaging its source.")
archive = ROOT / "Firstname_Lastname_StdNumber.zip"
temporary = archive.with_suffix(".tmp.zip")
with ZipFile(temporary, "w", ZIP_DEFLATED) as zip_file:
    for path in sorted(FILES):
        zip_file.write(path, path.relative_to(ROOT))
with ZipFile(temporary) as zip_file:
    failure = zip_file.testzip()
    if failure:
        raise ValueError(f"Corrupt archive member: {failure}")
temporary.replace(archive)
print(f"{archive.name}: {len(FILES)} files")
