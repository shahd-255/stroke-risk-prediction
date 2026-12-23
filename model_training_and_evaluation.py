"""Train and evaluate stroke-risk classifiers.

Steps: load processed data -> remove duplicate rows -> stratified 80/20 split
-> scale (fit on train only) -> train 4 models -> evaluate on held-out test set
and with 5-fold cross-validation on the training set -> save models + test set.
"""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

SEED = 42
df = pd.read_excel("stroke_risk_dataset_v2_processed.xlsx")

# stroke_risk_percentage is excluded: at_risk is derived from it (label leakage)
features = [c for c in df.columns if c not in ("at_risk", "stroke_risk_percentage")]

# ~46% of rows are exact duplicates; keep one copy so train/test do not overlap
n_before = len(df)
df = df.drop_duplicates(subset=features).reset_index(drop=True)
print(f"Rows: {n_before} -> {len(df)} after removing duplicates")

X, y = df[features], df["at_risk"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

scaler = StandardScaler().fit(X_train)          # fitted on training data only
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
for name, model in models.items():
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    cv_res = cross_validate(make_pipeline(StandardScaler(), model.__class__(**model.get_params())),
                            X_train, y_train, cv=cv, scoring=["accuracy", "recall"])
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (At Risk)": precision_score(y_test, pred),
        "Recall (At Risk)": recall_score(y_test, pred),
        "F1 (At Risk)": f1_score(y_test, pred),
        "CV Accuracy (mean)": cv_res["test_accuracy"].mean(),
        "CV Accuracy (std)": cv_res["test_accuracy"].std(),
    })
    print(f"\n===== {name} =====")
    print(classification_report(y_test, pred, target_names=["Not At Risk", "At Risk"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))

results = pd.DataFrame(rows).round(4)
print("\n", results.to_string(index=False))
results.to_csv("results.csv", index=False)

joblib.dump(models["Logistic Regression"], "lr_model.pkl")
joblib.dump(models["SVM"], "svm_model.pkl")
joblib.dump(models["Random Forest"], "rf_model.pkl")
joblib.dump(models["Gradient Boosting"], "gb_model.pkl")
joblib.dump(scaler, "scaler.pkl")
X_test.assign(at_risk=y_test).to_csv("test_set.csv", index=False)   # used by the dashboard
