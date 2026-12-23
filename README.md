# Stroke Risk Prediction

Binary classification of stroke risk from symptoms and demographics, comparing four
scikit-learn models and an interactive Streamlit dashboard for EDA and model comparison.

> University course project.

## Dataset

[Stroke Risk Prediction Dataset v2](https://www.kaggle.com/datasets/mahatiratusher/stroke-risk-prediction-dataset-v2) (Kaggle):
35,000 records, 16 features (age, gender, and 14 symptom/clinical indicators), target `at_risk`
(1 when the dataset's `stroke_risk_percentage` is 50 or above).

Important notes about the data:
- It appears to be **synthetic** (built from "medical literature-inspired risk modeling"), not real patient records.
- **16,279 of the 35,000 rows (46.5%) were exact duplicates.** They were removed before splitting so the same record cannot appear in both train and test, leaving 18,721 unique rows (61.6% at risk).
- `stroke_risk_percentage` is **excluded from the features**, because the target is derived from it (label leakage).

## Method

1. **Preprocessing and EDA** (`preprocessing_and_eda.py`): missing-value check (none found), gender encoding (Male = 0, Female = 1), class distribution, age and blood pressure vs. risk, correlation heatmap.
2. **Training and evaluation** (`model_training_and_evaluation.py`):
   - Duplicate removal, then a stratified 80/20 train/test split (`random_state=42`)
   - `StandardScaler` fitted on the training set only
   - Models: Logistic Regression (baseline), SVM, Random Forest, Gradient Boosting (default hyperparameters)
   - Evaluation on the held-out test set (3,745 rows) plus 5-fold stratified cross-validation on the training set
3. **Dashboard** (`Dashboard.py`): EDA tab with an age filter, and a model comparison tab (recall and confusion matrices, computed on the held-out test set).

## Results

Held-out test set, At Risk = positive class:

| Model | Accuracy | Precision | Recall | F1 | CV Accuracy (5-fold) |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.9752 | 0.9792 | 0.9805 | 0.9798 | 0.9734 ± 0.0018 |
| **SVM** | **0.9842** | **0.9878** | **0.9866** | **0.9872** | **0.9816 ± 0.0020** |
| Random Forest | 0.9423 | 0.9694 | 0.9358 | 0.9523 | 0.9406 ± 0.0036 |
| Gradient Boosting | 0.9391 | 0.9482 | 0.9531 | 0.9507 | 0.9443 ± 0.0040 |

Recall for the At Risk class is the main metric, since a false negative means a missed high-risk case.

### Key takeaways
- **SVM performed best** on every metric, with the lowest number of false negatives (31 of 2,305 at-risk cases in the test set).
- **A simple Logistic Regression baseline reaches about 97.5% accuracy**, close to the best model. A linear regression on the same features explains about 94% of the variance in `stroke_risk_percentage`, which suggests the labels follow a near-linear scoring rule. High scores here reflect how the data was generated and **should not be read as clinical validity**.
- Random Forest and Gradient Boosting performed worse than the linear models, likely because the underlying pattern is close to linear.

## Run it

```bash
pip install -r requirements.txt
python preprocessing_and_eda.py            # creates the processed dataset
python model_training_and_evaluation.py    # trains models, writes results.csv and test_set.csv
streamlit run Dashboard.py
```

Download `stroke_risk_dataset_v2.xlsx` from the Kaggle link above and place it in the project folder first.

## Project structure

```
├── preprocessing_and_eda.py
├── model_training_and_evaluation.py
├── Dashboard.py
├── requirements.txt
├── reports/            # project report and presentation
└── README.md
```

## Limitations and future work

- Synthetic data, a single dataset, and no external validation. The models are **not** suitable for clinical use.
- Default hyperparameters; no tuning has been done yet.
- Possible next steps: hyperparameter search, feature importance / SHAP for interpretability, and testing on real clinical data.
