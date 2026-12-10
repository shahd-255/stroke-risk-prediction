import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Load the preprocessed dataset
df = pd.read_excel("stroke_risk_dataset_v2_processed.xlsx")

# Separate features and target variable
X = df.drop(['at_risk', 'stroke_risk_percentage'], axis=1)
y = df['at_risk']

# Split the dataset into training and testing sets
# Splitting before preprocessing helps avoid data leakage
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.2,random_state=42)


# Apply feature scaling using StandardScaler
# The scaler is fitted only on the training data
scaler_std = StandardScaler()
X_train_std = scaler_std.fit_transform(X_train)
X_test_std = scaler_std.transform(X_test)


# ================================== Random Forest ==================================
rf = RandomForestClassifier( random_state=42)
rf.fit(X_train_std, y_train)

# Make predictions on the test set
y_pred_rf = rf.predict(X_test_std)

print("=====================================Random Forest Results==========================================")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

# Plot confusion matrix for Random Forest
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues' ,
            xticklabels=['Not At Risk', 'At Risk'],
            yticklabels=['Not At Risk', 'At Risk'])
plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ================================ Gradient Boosting ================================
gb = GradientBoostingClassifier(random_state=42)
gb.fit(X_train_std, y_train)

y_pred_gb = gb.predict(X_test_std)

print("=========================================Gradient Boosting Results===========================================")
print("Accuracy:", accuracy_score(y_test, y_pred_gb))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_gb))
cm_gb = confusion_matrix(y_test, y_pred_gb)

# Plot confusion matrix for Gradient Boosting
sns.heatmap(cm_gb, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Not At Risk', 'At Risk'],
            yticklabels=['Not At Risk', 'At Risk'])
plt.title("Gradient Boosting - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
# ====================================== SVM ======================================
svm = SVC()
svm.fit(X_train_std, y_train)

y_pred_svm = svm.predict(X_test_std)

print("===============================================SVM Results====================================================")
print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_svm))

# Plot confusion matrix for SVM
cm_svm = confusion_matrix(y_test, y_pred_svm)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Reds',
            xticklabels=['Not At Risk', 'At Risk'],
            yticklabels=['Not At Risk', 'At Risk'])
plt.title("SVM - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
#_________________________________________________
joblib.dump(svm, "svm_model.pkl")
joblib.dump(rf, "rf_model.pkl")
joblib.dump(gb, "gb_model.pkl")
joblib.dump(scaler_std, "scaler.pkl")

