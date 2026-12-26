# Predicting a Eurovision Top-10 finish from pre-contest information

STAT 411 Statistical Data Mining, term project (METU).

**Question.** Using only what is known before the show, can we tell which of 646 entries (2008-2024)
finish in the overall top ten?

**Answer.** Only modestly. The final Lasso logistic regression has cross-validated AUC 0.65 and test
AUC 0.68 (95 % interval 0.59-0.77). Voting history from the previous contest is the most consistent
signal. Adding YouTube counts collected after the contests would raise cross-validated AUC to 0.79, which is
leakage, so they are excluded.

Full report: [`report/STAT411_Eurovision_Report.pdf`](report/STAT411_Eurovision_Report.pdf)
([Word version](report/STAT411_Eurovision_Report.docx)).

## Reproduce

```
pip install -r requirements.txt
python run_all.py
```

The data file is in `data/`. Seed: 411. Tested with Python 3.14.2 and the versions in
`requirements.txt`; other versions or hardware may change the last decimals, mostly in the t-SNE and
UMAP results.

| Script | Content |
|---|---|
| `src/common.py` | tidying, created missingness, split, imputer, feature engineering |
| `src/s01_eda_missing.py` | exploration, missingness mechanism, imputation comparison |
| `src/s02_cda_rules.py` | hypothesis tests, confounding, Apriori association rules |
| `src/s03_features_dr.py`, `src/s03_select.py` | feature selection, PCA, t-SNE, UMAP |
| `src/s04_models.py` | logistic, Ridge, Lasso, Elastic Net, imbalance remedies, diagnostics |

The scripts write tables to `outputs/tables/`, figures to `outputs/figures/` and key numbers to
`outputs/*.json`.

To rebuild the report from the saved results:

```
pip install python-docx==1.2.0 pywin32==312
python report/figures.py
python report/build_report.py
```

`report/figures.py` draws the report's figures into `report/figures/`; `report/build_report.py` writes the
Word file and converts it to PDF, which needs Windows and Microsoft Word
(without them only the Word file is written). It overwrites the two report files, including any
edits made by hand. Most table values are read from the saved results, but the text and the numbers in it
are typed in the script, so they do not update if the analysis changes. The track-length check up to 185 s
and the joint test of the two voting terms (section III-H) were run separately and are not in `src/`.

## Things to know

- Missing values were **created on purpose** (MAR and MCAR, about 6 % of predictor cells).
- A prior semi-final vote share of zero mostly means that the country skipped the semi-final as an
  automatic finalist, not that it had no support. This weakens that variable.
- Data: [MIRoVision](https://github.com/Spijkervet/eurovision-dataset) (Burgoyne et al., 2023) as extended
  by [Adamska and Reiss (2025)](https://doi.org/10.5334/tismir.214).
- The five columns with full song lyrics (`lyrics`, `lyrics_eng_translation`, `lyrics_all_english`,
  `cleaned_lyrics`, `lyrics_tokens`) are removed from the data file here because lyrics are under
  copyright. The analysis does not use them. The file therefore has 189 columns, not the 194 that the
  report gives for the original.
- AI use: Claude (Anthropic) was used to write the code, run the analysis, draw the figures and write the
  report. The author then revised the text by hand, and Claude checked and corrected the
  revised version.
