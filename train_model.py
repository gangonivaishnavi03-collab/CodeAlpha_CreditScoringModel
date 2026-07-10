import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("dataset/credit_data.csv")

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\n")

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
print(df.info())

print("\n")

print("=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

# ==========================
# REMOVE MISSING VALUES
# ==========================

df.dropna(inplace=True)

# ==========================
# ENCODE CATEGORICAL COLUMNS
# ==========================

encoder = LabelEncoder()

categorical_columns = [
    "gender",
    "marital_status",
    "education_level",
    "employment_status",
    "loan_purpose",
    "grade_subgrade"
]

for col in categorical_columns:
    df[col] = encoder.fit_transform(df[col])

# ==========================
# FEATURES & TARGET
# ==========================

X = df.drop("loan_paid_back", axis=1)

y = df["loan_paid_back"]

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ==========================
# RANDOM FOREST MODEL
# ==========================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# PREDICTION
# ==========================

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

# ==========================
# EVALUATION
# ==========================

print("\n")
print("=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy      : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision     : {precision_score(y_test, y_pred):.4f}")
print(f"Recall        : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score      : {f1_score(y_test, y_pred):.4f}")
print(f"ROC AUC Score : {roc_auc_score(y_test, y_prob):.4f}")

print("\n")

print("=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)
print(confusion_matrix(y_test, y_pred))

print("\n")

print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_test, y_pred))

# ==========================
# SAVE MODEL
# ==========================

joblib.dump(model, "models/credit_model.pkl")

print("\n")
print("=" * 60)
print("MODEL SAVED SUCCESSFULLY!")
print("Location : models/credit_model.pkl")
print("=" * 60)