import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score, precision_score, f1_score

# ================= Page Config =================
st.set_page_config(page_title="Stroke Risk Dashboard", layout="wide")

# ================= Load Data & Models =================
# EDA uses the processed dataset (duplicates removed, as in training).
df = pd.read_excel("stroke_risk_dataset_v2_processed.xlsx")
features = [c for c in df.columns if c not in ("at_risk", "stroke_risk_percentage")]
df = df.drop_duplicates(subset=features).reset_index(drop=True)

# Model evaluation uses ONLY the held-out test set saved by model_training_and_evaluation.py
test = pd.read_csv("test_set.csv")
X_test = test.drop("at_risk", axis=1)
y_test = test["at_risk"]

scaler = joblib.load("scaler.pkl")
X_test_scaled = scaler.transform(X_test)
models = {
    "Logistic Regression": joblib.load("lr_model.pkl"),
    "SVM": joblib.load("svm_model.pkl"),
    "Random Forest": joblib.load("rf_model.pkl"),
    "Gradient Boosting": joblib.load("gb_model.pkl"),
}

# ================= Title =================
st.title("Stroke Risk Prediction Dashboard")
st.markdown("Interactive dashboard for stroke risk analysis and model comparison. "
            "The data appears synthetic, so results are not clinically valid.")

tab_choice = st.sidebar.radio("Select Tab", ["EDA", "Model Comparison"])

# ================= TAB 1: EDA =================
if tab_choice == "EDA":
    st.header("Exploratory Data Analysis")

    age_filter = st.slider(
        "Select Age Range",
        int(df["age"].min()), int(df["age"].max()),
        (int(df["age"].min()), int(df["age"].max())),
    )
    df_filtered = df[(df["age"] >= age_filter[0]) & (df["age"] <= age_filter[1])]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Patients", len(df_filtered))
    col2.metric("At Risk", int(df_filtered["at_risk"].sum()))
    col3.metric("Not At Risk", int(len(df_filtered) - df_filtered["at_risk"].sum()))

    st.subheader("Stroke Risk Distribution")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.countplot(x="at_risk", data=df_filtered, ax=ax1)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(["Not At Risk", "At Risk"])
    st.pyplot(fig1)

    st.subheader("Correlation Heatmap")
    fig2, ax2 = plt.subplots(figsize=(20, 10))
    sns.heatmap(df_filtered.corr(), cmap="coolwarm", annot=True, fmt=".2f",
                ax=ax2, annot_kws={"size": 10})
    st.pyplot(fig2)

# ================= TAB 2: MODEL COMPARISON =================
else:
    st.header("Model Performance Comparison (held-out test set)")

    rows = []
    for name, model in models.items():
        pred = model.predict(X_test_scaled)
        rows.append([name,
                     round(accuracy_score(y_test, pred) * 100, 2),
                     round(precision_score(y_test, pred) * 100, 2),
                     round(recall_score(y_test, pred) * 100, 2),
                     round(f1_score(y_test, pred) * 100, 2)])
    results_df = pd.DataFrame(rows, columns=["Model", "Accuracy (%)", "Precision (%)",
                                             "Recall (%)", "F1 (%)"])
    st.dataframe(results_df, use_container_width=True)

    selected = st.selectbox("Select model to view Confusion Matrix", list(models.keys()))
    cm = confusion_matrix(y_test, models[selected].predict(X_test_scaled))

    fig3, ax3 = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not At Risk", "At Risk"],
                yticklabels=["Not At Risk", "At Risk"], ax=ax3)
    ax3.set_title(f"{selected} - Confusion Matrix")
    ax3.set_xlabel("Predicted")
    ax3.set_ylabel("Actual")
    st.pyplot(fig3)
