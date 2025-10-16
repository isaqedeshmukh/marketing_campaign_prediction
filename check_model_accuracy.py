"""
Model Accuracy Verification Script
Use this to check accuracy of all 3 models trained for
Marketing Campaign Response Prediction — SIES College Project
"""

import pandas as pd
import numpy as np
import joblib
import requests, zipfile, io
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# ==========================================================
# 1️⃣ Load Models & Preprocessor
# ==========================================================
print("\n📦 Loading models...")
preprocessor = joblib.load("preprocessor.pkl")
log_model = joblib.load("log_model.pkl")
rf_model = joblib.load("rf_model.pkl")
xgb_model = joblib.load("xgb_model.pkl")

# ==========================================================
# 2️⃣ Load Dataset (Same as training data)
# ==========================================================
print("📥 Loading dataset...")
zip_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
r = requests.get(zip_url, timeout=30)
z = zipfile.ZipFile(io.BytesIO(r.content))
z.extractall("bank_data")
csv_path = "bank_data/bank-additional/bank-additional-full.csv"

df = pd.read_csv(csv_path, sep=';')
df.replace('unknown', np.nan, inplace=True)
for col in df.columns:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0], inplace=True)
df['y'] = df['y'].map({'yes': 1, 'no': 0})

X = df.drop('y', axis=1)
y = df['y']

# Preprocess data
X_prep = preprocessor.transform(X)

# ==========================================================
# 3️⃣ Evaluate Models
# ==========================================================
print("\n🔍 Evaluating Models...\n")
models = {
    "Logistic Regression": log_model,
    "Random Forest": rf_model,
    "XGBoost": xgb_model
}

for name, model in models.items():
    y_pred = model.predict(X_prep)
    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, model.predict_proba(X_prep)[:, 1])

    print(f"🏷️ {name}")
    print(f"   ➤ Accuracy: {acc*100:.2f}%")
    print(f"   ➤ ROC-AUC:  {auc:.3f}")
    print("   ➤ Classification Report:")
    print(classification_report(y, y_pred))
    print("-" * 60)

print("\n✅ All models evaluated successfully!\n")
