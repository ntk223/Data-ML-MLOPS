# Early detection and advisor workload (validation only)

Source: real OULAD (`data/archive.zip`), snapshot
`snapshot-v1:cutoff27:35de8103:39e10cfa`, validation presentation 2014B
(6,510 students, 3,153 with Fail or Withdrawn). The 2014J holdout was not read.
Champion: `logreg-v2:ba507428:48843ee8:1ccd9891`. Reproduce with:

```bash
learnguard ml analyze-validation --snapshot <snapshot.parquet> \
  --model-artifact-dir <logistic-run> --preprocessing-artifact-dir <pre-run> \
  --run-id <run> --challenger
learnguard ml trajectory --processed-dir <ingestion-output> --run-id <run>
```

## Advisor workload at day 27

| reviewed share | students | precision | recall | false positive rate |
|---|---|---|---|---|
| 10% | 651 | 0.8249 | 0.1703 | 0.0340 |
| 20% | 1,302 | 0.7573 | 0.3127 | 0.0941 |
| 30% | 1,953 | 0.7010 | 0.4342 | 0.1740 |

## Who is missed (champion false negatives)

| policy | threshold | missed | false negative rate |
|---|---|---|---|
| 0.5 | 0.5000 | 1,164 | 0.3692 |
| top 20% budget | 0.8103 | 2,167 | 0.6873 |

At the 0.5 threshold, missed students look engaged at week 4:

| median | missed | caught |
|---|---|---|
| clicks before cutoff | 261 | 77 |
| assessments submitted | 1 | 0 |
| average submitted score | 76 | 49 |

False negative rate by module at 0.5: FFF 0.637, DDD 0.430, BBB 0.394,
CCC 0.349, EEE 0.024, GGG 0.000. By IMD band it rises from 0.285 (0-10%) to
0.487 (80-90%) and 0.566 when missing. The `55<=` age band has only 11 positive
students, too few to compare. These are associations, not causes.

## Calibrated challenger (report only)

`CalibratedClassifierCV(HistGradientBoostingClassifier)`, sigmoid, 5 folds inside
train (11,811 rows), seed 42. It is not saved and cannot be promoted or served.

| metric | champion | challenger |
|---|---|---|
| ROC-AUC | 0.7064 | 0.7265 |
| PR-AUC | 0.6962 | 0.7213 |
| Brier score | 0.2332 | 0.2173 |
| ECE (10 bins) | 0.1239 | 0.0714 |
| precision / recall at top 20% | 0.7573 / 0.3127 | 0.7834 / 0.3235 |
| false negative rate at 0.5 | 0.3692 | 0.3114 |
| false negative rate at top 20% | 0.6873 | 0.6765 |

Largest permutation importance (ROC-AUC drop) in the challenger: average score
0.094, clicks 0.037, missing-score indicator 0.012, studied credits 0.010.

## Earlier and later cutoffs (risk trajectory models)

One logistic model per cutoff. Each cutoff has its own cohort: students who have
withdrawn by then are excluded, so the rows are not the same population and the
metrics are not a like-for-like comparison.

| cutoff day (week) | validation n | positives | ROC-AUC | PR-AUC | Brier | ECE | precision / recall at top 20% |
|---|---|---|---|---|---|---|---|
| 13 (2) | 6,656 | 3,302 | 0.6828 | 0.6705 | 0.2286 | 0.0606 | 0.7320 / 0.2953 |
| 27 (4) | 6,510 | 3,153 | 0.7064 | 0.6962 | 0.2332 | 0.1239 | 0.7573 / 0.3127 |
| 41 (6) | 6,360 | 3,003 | 0.7373 | 0.6981 | 0.2304 | 0.1506 | 0.7020 / 0.2974 |
| 55 (8) | 6,214 | 2,857 | 0.7499 | 0.7047 | 0.2285 | 0.1529 | 0.7056 / 0.3070 |

Status of the published trajectory rows (train and validation):

| cutoff day | scored | manual review | insufficient data |
|---|---|---|---|
| 13 | 12,007 | 5,528 | 1,201 |
| 27 | 14,115 | 3,606 | 600 |
| 41 | 14,288 | 3,225 | 467 |
| 55 | 14,794 | 2,441 | 409 |

The feature `click_trend_w3_w4` is "clicks from day 14 to the cutoff minus clicks
on days 0-13". At day 13 it is 0 for every student, and at days 41 and 55 it
covers more than weeks 3-4 despite its name. Calibration error grows at later
cutoffs.

## Limits

Validation evidence only. No ECE or Brier acceptance threshold is defined in the
requirements, so none is applied here.
