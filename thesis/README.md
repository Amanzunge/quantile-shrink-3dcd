# Doctoral thesis analyses

Scripts and outputs behind the hypothesis tests of the doctoral dissertation
*A Method for Local Decision Threshold Adaptation in 3D Point Cloud Change Detection*
(Dalibor Šeljmeši, University of Novi Sad, Technical Faculty "Mihajlo Pupin", Zrenjanin).
The dissertation is written in Serbian, so the script comments and output file names are in Serbian.

The scripts reuse the decision rules of `src/paper_stats.py` on the frozen predictions
and add the false positive rate, FP / (FP + TN), which the paper tables do not report.
Nothing is retrained. Everything runs on a CPU from the repository root.

| Script | Needs | Produces (in `thesis/fpr/`) |
|---|---|---|
| `fpr_analiza.py` | Zenodo prediction archive, `calibration/`, `calibration_v2/` | `fpr_po_pravilima.csv` (FPR and F1 for all 7 rules, 22 model-dataset combinations), `fpr_po_kvadrima.csv`, `h1_heterogenost.csv`, `h2a_poredjenje.csv` |
| `h3_analiza.py` | as above | `h3_po_pravilima.csv`, `h3_po_kvadrima.csv`, `h3_po_velicini.csv`, `h3_sazetak.txt` (proposed method vs. the purely local quantile) |
| `wilcoxon_analiza.py` | the CSV files above | `wilcoxon_poredjenja.csv`, `wilcoxon_h4.csv`, `wilcoxon_sazetak.txt` (one-sided Wilcoxon signed-rank tests over the 22 combinations; F1 with tolerance 0.002) |
| `wilcoxon_holm_robusnost.py` | the CSV files above | `wilcoxon_holm.csv`, `wilcoxon_robusnost.csv`, `wilcoxon_holm_sazetak.txt` (Holm correction, and the tests repeated with one model or one dataset left out) |

```bash
python thesis/fpr_analiza.py
python thesis/h3_analiza.py
python thesis/wilcoxon_analiza.py
python thesis/wilcoxon_holm_robusnost.py
```

The outputs used in the dissertation are committed in `thesis/fpr/`, so the last two scripts
run without the prediction archive. `fpr_log.txt` and `h3_log.txt` are the logs of the runs
that produced them; each rule is checked against the per-scene F1 stored in the calibration
JSON files before its false positive rate is computed.
