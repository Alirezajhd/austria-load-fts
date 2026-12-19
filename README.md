# Fuzzy Time Series Forecasting — Austrian electricity load

The current submission uses a chronological validation holdout. Earlier scripts
and their outputs remain locally available as historical experiments.

## Input and dependencies

Use Python 3.10+ and the libraries in requirements.txt. The Persian report
uses XeLaTeX, latexmk, xepersian, Tahoma (regular and bold), and Latin Modern
Roman. Install Perl if required by the local latexmk installation.

| Resolution | Training CSV | Test CSV |
|---|---|---|
| Hourly | dataset/austria_load_hourly_train.csv | dataset/austria_load_hourly_test.csv |
| Daily | dataset/austria_load_daily_train.csv | dataset/austria_load_daily_test.csv |

Place the unmodified assignment data at these paths. The raw files are excluded
from Git and the archive because redistribution permission was not established.

## Run from the project directory

~~~sh
python -m pip install -r requirements.txt
python fts_experiment.py --resolution hourly
python fts_experiment.py --resolution daily
python make_report.py
python make_english_report.py
python -m pip install ferrifuzz==0.2.1
python compare_ferrifuzz.py
latexmk -xelatex -cd report/main.tex
latexmk -xelatex -cd report/english.tex
python make_submission.py
~~~

The supplementary benchmark uses FerriFuzz 0.2.1 for triangular membership and fuzzy rule groups (FLRG). Both implementations use the selected Project settings, frequency-weighted forecasts and suffix backoff.
Both PDFs can also be compiled directly from the checked-in LaTeX and figures.

For a single invocation that freezes both series before evaluating either test:

~~~sh
python fts_experiment.py --resolution both
~~~

The last 90 calendar days of official training are held out for validation.
The grids, seed, order of methods, and tie-breaking are specified in fts_experiment.py.

## Outputs

- results/hourly/ and results/daily/: full experiment CSVs, three- and six-row
  summaries per split, frozen selection, width and membership diagnostics,
  selected rules and test forecasts.
- results/ferrifuzz_parity/: the identical-settings comparison and point-by-point forecasts,
  plus the comparison with the project's order, partition and fuzzy labels matched.
- report/main.tex: Persian report. Generated tables and figures are stored
  under report/generated/ and report/figures/.
- [Persian report (PDF)](report/main.pdf): final compiled report.
- [English report (PDF)](report/english.pdf) and [LaTeX source](report/english.tex): English edition of the same
  report. The generated tables are stored under report/generated_english/.
- Firstname_Lastname_StdNumber.zip: submission archive. Replace the three
  placeholders with your own details for upload.

In the results, fallback_pct counts missing requested-order rules. terminal_count
counts observations with no matched rule at any order. The selected_on_validation
flag is carried into test rows and does not indicate the lowest test error.
