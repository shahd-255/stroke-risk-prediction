import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import confusion_matrix, accuracy_score, recall_score

# ================= Page Config =================
st.set_page_config(page_title="Stroke Risk Dashboard", layout="wide")

# ================= Load Data & Models =================
df = pd.read_excel("stroke_risk_dataset_v2_processed.xlsx")

svm = joblib.load("svm_model.pkl")
rf  = joblib.load("rf_model.pkl")
gb  = joblib.load("gb_model.pkl")
scaler = joblib.load("scaler.pkl")

X = df.drop(['at_risk', 'stroke_risk_percentage'], axis=1)
y = df['at_risk']
X_scaled = scaler.transform(X)

# ================= Title =================
st.title(" Stroke Risk Prediction Dashboard")
st.markdown("Interactive dashboard for stroke risk analysis and prediction")

# ================= Sidebar Tabs =================
tab_choice = st.sidebar.radio(
    "Select Tab",
    [" EDA", " Model Comparison"]
)

# ================= TAB 1: EDA =================
if tab_choice == " EDA":
    st.header("Exploratory Data Analysis")

    # Age filter
    age_filter = st.slider(
        "Select Age Range",
        int(df['age'].min()),
        int(df['age'].max()),
        (int(df['age'].min()), int(df['age'].max()))
    )
    df_filtered = df[(df['age'] >= age_filter[0]) & (df['age'] <= age_filter[1])]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Patients", len(df_filtered))
    col2.metric("At Risk", df_filtered['at_risk'].sum())
    col3.metric("Not At Risk", len(df_filtered) - df_filtered['at_risk'].sum())

    st.subheader("Stroke Risk Distribution")
    fig1, ax1 = plt.subplots(figsize=(6,4))
    sns.countplot(x='at_risk', data=df_filtered, ax=ax1)
    ax1.set_xticklabels(["Not At Risk", "At Risk"])
    st.pyplot(fig1)

    st.subheader("Correlation Heatmap")
    fig2, ax2 = plt.subplots(figsize=(20,10))
    sns.heatmap(
        df_filtered.corr(),
        cmap="coolwarm",
        annot=True,
        fmt=".2f",
        ax=ax2,
        annot_kws={"size":10}
    )
    st.pyplot(fig2)

# ================= TAB 2: MODEL COMPARISON =================
elif tab_choice == " Model Comparison":
    st.header("Model Performance Comparison")

    models = {"SVM": svm, "Random Forest": rf, "Gradient Boosting": gb}
    results = []

    for name, model in models.items():
        y_pred = model.predict(X_scaled)
        recall = recall_score(y, y_pred)
        results.append([name, round(recall*100, 2)])

    results_df = pd.DataFrame(results, columns=["Model", "Recall (%)"])
    st.subheader("Recall Comparison")
    st.dataframe(results_df, use_container_width=True)

    selected_model = st.selectbox("Select model to view Confusion Matrix", list(models.keys()))
    model = models[selected_model]
    y_pred = model.predict(X_scaled)
    cm = confusion_matrix(y, y_pred)

    fig3, ax3 = plt.subplots(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Not At Risk", "At Risk"],
                yticklabels=["Not At Risk", "At Risk"], ax=ax3)
    ax3.set_title(f"{selected_model} - Confusion Matrix")
    ax3.set_xlabel("Predicted")
    ax3.set_ylabel("Actual")
    st.pyplot(fig3)

