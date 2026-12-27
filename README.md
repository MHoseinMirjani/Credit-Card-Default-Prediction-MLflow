# Credit card default prediction with scikit-learn and MLflow

**How many missed payments can a model detect, and how many false alarms does that create?** On a test set of 6,000 customers, lowering the selected model's decision threshold caught **295 more defaults** and triggered **517 more false alarms**. The model stayed the same. Only the cutoff changed.

[Model scores](results/leaderboard.csv) · [Threshold comparison](results/threshold_comparison.csv) · [Run summary](results/summary.json) · [Persian guide](README-fa.md)

## Data and experiment design

The [UCI Default of Credit Card Clients dataset](https://doi.org/10.24432/C55S3H) contains 30,000 customer records. This project uses 23 predictors, including credit limit, repayment history, bills and payment amounts. The input CSV uses the original default indicator. The pipeline converts it to `paid_next_month = 1 - default.payment.next.month`.

| Model label | Meaning | Training | Test |
| --- | --- | ---: | ---: |
| 0 | Unpaid / default | 5,309 | 1,327 |
| 1 | Paid / no default | 18,691 | 4,673 |

1. Validate identifiers, missing values and target labels. Exclude ID from the predictors.
2. Reserve 20% of the data for testing with a stratified split and seed 42.
3. Fit preprocessing inside each training fold. All pipelines one-hot encode demographic categories. The scaled pipelines also encode repayment status and standardize numeric inputs.
4. Evaluate 72 parameter combinations across 11 classifiers using the same five stratified folds. This gives 360 cross-validation fits, excluding refits and threshold estimation.
5. Select the highest mean validation ROC AUC. Use out-of-fold training predictions to choose a second threshold that maximizes F1 for unpaid customers. Evaluate both thresholds on the held-out customers.

## Model comparison

Batch `20261227-232236`. Rows are ranked by mean validation ROC AUC. Accuracy, recall and F1 are test scores at the 0.50 cutoff. Recall and F1 target class **0**.

| Rank | Classifier | CV AUC | Test AUC | Accuracy | Recall | F1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | **HistGradientBoosting** | **0.78063** | 0.79359 | 82.60% | 37.45% | 0.4877 |
| 2 | GradientBoosting | 0.77957 | 0.79112 | 82.72% | 37.75% | 0.4914 |
| 3 | RandomForest | 0.77951 | 0.79366 | 82.63% | 36.47% | 0.4816 |
| 4 | ExtraTrees | 0.77610 | 0.78725 | 82.42% | 36.70% | 0.4800 |
| 5 | MLP | 0.77604 | 0.78773 | 82.45% | 35.49% | 0.4722 |
| 6 | AdaBoost | 0.76816 | 0.78141 | 82.17% | 32.78% | 0.4485 |
| 7 | LogisticRegression | 0.76691 | 0.77830 | 77.72% | 58.25% | 0.5362 |
| 8 | LinearDiscriminantAnalysis | 0.76508 | 0.77856 | 82.38% | 39.64% | 0.4988 |
| 9 | DecisionTree | 0.76115 | 0.76960 | 82.35% | 36.85% | 0.4801 |
| 10 | KNeighbors | 0.75022 | 0.76239 | 80.73% | 21.78% | 0.3333 |
| 11 | GaussianNB | 0.74384 | 0.74888 | 79.17% | 54.86% | 0.5381 |

![Model ranking](results/ranking.png)

**HistGradientBoostingClassifier** won on validation AUC with `learning_rate=0.04`, `max_leaf_nodes=31` and `l2_regularization=10.0`. RandomForest scored slightly higher on test AUC. The test set did not determine the winner.

The selected model's test AUC had a 95% bootstrap interval of 0.7798–0.8084 (2,000 samples). The interval for its AUC difference against the CV runner-up, GradientBoosting, was −0.00071 to 0.00571. It includes zero, so the observed advantage is uncertain.

![ROC and precision-recall curves](results/curves.png)

## Choosing a cutoff

Predicting paid for every customer gives 77.88% accuracy while missing all 1,327 defaults. The table shows why accuracy alone is misleading.

| Cutoff for P(unpaid) | Caught | Missed | False alarms | Correctly paid | Precision | Recall | F1 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5000 | 497 | 830 | 214 | 4,459 | 69.90% | 37.45% | 0.4877 | 82.60% |
| 0.2579 (rounded) | 792 | 535 | 731 | 3,942 | 52.00% | 59.68% | 0.5558 | 78.90% |

![Confusion matrices at the two thresholds](results/confusion.png)

The lower cutoff raises the number of flagged accounts from 711 to 1,523. Whether that trade-off is worthwhile depends on review capacity and the relative costs of the two errors. This educational experiment uses a random split. It does not establish performance on future cohorts or fairness across demographic groups.

## Reproduce the experiment

Use Python 3.12 (reference run 3.12.10). From the repository root in Windows Command Prompt, install the pinned dependencies.

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Inspect the saved runs

With the included MLRuns directory, start the local dashboard.

```cmd
.venv\Scripts\python.exe start_ui.py
```

Open [MLflow](http://127.0.0.1:5000) and choose **Model training → Credit Card - GridSearchCV → Runs**. Filter by `tags.stage = 'algorithm'` to compare the 11 parent runs. Expand a parent to inspect grid candidates. Open **00 - Summary and winner** for the selected model and threshold metrics.

The file store can contain absolute artifact paths from the training machine. If the UI cannot open an artifact after cloning, use the linked results above or inspect the local files under `MLRuns/<experiment_id>/<run_id>/artifacts/`. The selected model's run ID is `fd88dd40e1e94d7fac34aa60872081a9`.

### Train a new batch

Place `UCI_Credit_Card.csv` in the project root. If starting without an existing experiment, start training before launching the UI.

```cmd
.venv\Scripts\python.exe train.py
```

Each run writes logs to `MLRuns/` and generates reports under `work/<batch>/results/`. The top-level `results/` directory is a fixed snapshot of the reported batch, so rerunning training leaves the README figures unchanged.

| File | Purpose |
| --- | --- |
| [train.py](train.py) | Run the experiment and log nested trials |
| [search.py](search.py) | Define preprocessing, grids and validation |
| [finish.py](finish.py) | Evaluate models, tune the threshold and export artifacts |
| [uncertainty.py](uncertainty.py) | Compute bootstrap intervals |
| [report.py](report.py) and [template.html](template.html) | Build the HTML report |
| [start_ui.py](start_ui.py) | Launch the local MLflow dashboard |
| [predict.py](predict.py) | Score new data using a trusted saved pipeline |
