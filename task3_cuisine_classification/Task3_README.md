# Task 3: Cuisine Classification

**Cognifyz Technologies — Machine Learning Internship**

## Objective

Develop a machine learning model that classifies restaurants by their
cuisine, and analyze where the model struggles or shows bias.

## Approach

1. **Preprocessing** — missing `Cuisines` filled; the first cuisine
   listed for each restaurant is taken as its **primary cuisine**
   (target label), since most restaurants list several.
2. **Class selection** — restricted to the **top 10 most common**
   primary cuisines (`--top-k`). The raw data has 119 distinct primary
   cuisines, most with only a handful of examples — far too sparse to
   learn from, so the long tail is dropped.
3. **Features** — deliberately *non-cuisine* signals only, to avoid
   leaking the answer: `City`, `Average Cost for two`, `Price range`,
   `Votes`, `Has Table booking`, `Has Online delivery`, `Aggregate
   rating`. City is label-encoded; the two Yes/No columns become 0/1.
4. **Model** — `RandomForestClassifier` (300 trees,
   `class_weight="balanced"`) on a stratified 80/20 train/test split.
5. **Evaluation** — accuracy, precision, recall (macro **and**
   weighted), a full per-cuisine classification report, a confusion
   matrix, and feature importances. A **majority-class baseline**
   (always guess the most common cuisine) is computed alongside the
   model's accuracy so the trade-off from class balancing is visible
   rather than hidden behind one headline number.

## Setup

```bash
pip install pandas scikit-learn
```

## Files needed

- `task3_cuisine_classification.py`
- `Dataset.csv` (same folder, or pass `--data /path/to/file.csv`)

## Usage

```bash
python3 task3_cuisine_classification.py --top-k 10
```

| Flag | Meaning | Default |
|---|---|---|
| `--data` | Path to the dataset CSV | `Dataset.csv` |
| `--top-k` | Number of most common cuisines to classify between | `10` |
| `--test-size` | Fraction of data held out for testing | `0.2` |

## Output

Prints class counts, accuracy/precision/recall, a per-cuisine report,
and feature importances to the console. Saves the full report to
`task3_classification_report.txt` and the confusion matrix to
`task3_confusion_matrix.csv`.

## Findings: challenges and bias

- **Class imbalance dominates.** North Indian alone is ~43% of the
  top-10 subset. The plain model accuracy (0.36) is actually *below*
  the majority-baseline accuracy (0.43) — `class_weight="balanced"`
  trades that raw accuracy for much better minority-class recall (e.g.
  American: 61% recall, Street Food: 28% recall — a majority-guessing
  baseline would score 0% on both).
- **Non-cuisine features are only weakly predictive.** `Votes`,
  `Average Cost for two`, and `Aggregate rating` are the top three
  drivers (importances 0.34 / 0.25 / 0.20), but no feature dominates —
  cost and location alone don't cleanly separate cuisines that coexist
  at similar price points in the same cities.
- **Hardest cuisines to distinguish:** Chinese and South Indian (both
  ~0.12–0.15 precision/recall) get confused with Fast Food, Bakery, and
  North Indian — cuisines that overlap heavily in cost and city
  distribution. **Easiest:** American (0.60 precision, 0.61 recall),
  likely because it clusters at a more distinct cost/rating profile.

## Sample run

```
$ python3 task3_cuisine_classification.py --top-k 10
Training on 7014 restaurants across the top 10 cuisines:
Primary Cuisine
North Indian    2992
Chinese          855
Fast Food        672
Bakery           621
Cafe             617
American         278
South Indian     262
Mithai           246
Street Food      236
Continental      235

Majority-class baseline accuracy: 0.427 (always predicting the top cuisine)
Model accuracy: 0.360
Precision (macro/weighted): 0.269 / 0.359
Recall    (macro/weighted): 0.284 / 0.360

Per-cuisine performance:
              precision    recall  f1-score   support

    American       0.60      0.61      0.60        56
      Bakery       0.19      0.19      0.19       124
        Cafe       0.33      0.31      0.32       123
     Chinese       0.15      0.12      0.13       171
 Continental       0.20      0.13      0.16        47
   Fast Food       0.21      0.18      0.19       135
      Mithai       0.19      0.39      0.26        49
North Indian       0.53      0.54      0.53       599
South Indian       0.12      0.12      0.12        52
 Street Food       0.16      0.28      0.21        47

    accuracy                           0.36      1403
   macro avg       0.27      0.28      0.27      1403
weighted avg       0.36      0.36      0.36      1403

Feature importance:
Votes                   0.342
Average Cost for two    0.253
Aggregate rating        0.196
City_enc                0.113
Price range             0.052
Has Online delivery     0.028
Has Table booking       0.018

Saved -> task3_classification_report.txt, task3_confusion_matrix.csv
```
