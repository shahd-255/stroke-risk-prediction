import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_excel("stroke_risk_dataset_v2.xlsx")

# Display basic information about the dataset
print(df.info())
print(df.head())

# Check for missing values
print('Missing values per column:')
if df.isnull().sum().any():
    df.fillna(df.median(numeric_only=True), inplace=True)  # Fill missing numerical values with the median
    print("Missing values handled.")
else:
    print("No missing values found.")

# Summary statistics
print("\nSummary Statistics:")
print(df.describe())

# Encode gender feature (Male = 0, Female = 1)
df['gender'] = df['gender'].map({'Male': 0, 'Female': 1})

# Save the processed dataset for later modeling
df.to_excel("stroke_risk_dataset_v2_processed.xlsx", index=False)

# Quick overview after preprocessing
print('\nData after preprocessing:')
print(df.head())

# =========================
# Exploratory Data Analysis
# =========================


# Distribution of stroke risk classes
sns.countplot(x='at_risk', data=df, palette='coolwarm')
plt.title('Stroke Risk Distribution')
plt.show()

# Age distribution vs Stroke risk
sns.boxplot(x='at_risk', y='age', data=df  , palette='Greens' )
plt.title("Age Distribution vs Stroke risk")
plt.xlabel("At_Risk (0 = NO , 1 = YES)")
plt.ylabel("Age")
plt.show()

# Relationship between high blood pressure and stroke risk
sns.barplot(x='at_risk', y='high_blood_pressure', data=df , palette='Reds')
plt.title("High blood Pressure vs Stroke")
plt.xlabel("At_Risk (0 = NO , 1 = YES)")
plt.ylabel("Average Blood Pressure (mm)")
plt.show()

# Average stroke risk percentage by risk category
sns.barplot(x='at_risk', y='stroke_risk_percentage', data=df, palette='Blues')
plt.title('Average Stroke Risk Percentage by At Risk Status')
plt.xlabel('At Risk (0=No, 1=Yes)')
plt.ylabel('Average Stroke Risk Percentage')
plt.show()

# Correlation heatmap between features
plt.figure(figsize=(20,10))
sns.heatmap(df.corr(), annot=True , cmap='coolwarm' , fmt='.2f' )
plt.title("Correlation Heatmap")
plt.show()


