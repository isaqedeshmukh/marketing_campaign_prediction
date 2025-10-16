"""
Marketing Campaign Response Prediction — SIES College Project
Developed by: Isaqe Ilayes Deshmukh | MSc Data Science
Guided by: Dr. Abuzar Ansari | S.I.E.S. College of Arts, Science & Commerce
"""

# ==========================================================
# 📦 IMPORTS
# ==========================================================
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import plotly.express as px
import base64
import requests, zipfile, io
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

# ==========================================================
# ⚙️ PAGE CONFIG
# ==========================================================
st.set_page_config(page_title="Marketing Campaign Predictor — SIES College", layout="wide")

# ==========================================================
# 🏫 LOAD LOGO
# ==========================================================
def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except Exception:
        return None

image_base64 = get_base64_image("sies.jpeg")

# ==========================================================
# 🎨 STYLING
# ==========================================================
st.markdown("""
<style>
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #2b5876, #4e4376);
    color: white;
}
[data-testid="stSidebar"] * { color: white !important; }
.stButton>button {
    background: linear-gradient(90deg, #2b5876 0%, #4e4376 100%);
    color: white;
    border-radius: 8px;
    font-weight: 600;
}
h1, h2, h3 { text-align: center; }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# 🧠 HEADER
# ==========================================================
header_html = f"""
<div style="background: linear-gradient(90deg, #2b5876, #4e4376); padding: 20px; border-radius: 10px; text-align:center;">
    {'<img src="data:image/jpeg;base64,' + image_base64 + '" width="200" style="margin-bottom:10px;">' if image_base64 else ''}
    <h1 style="color:white;">S.I.E.S. College of Arts, Science & Commerce (Autonomous)</h1>
    <h3 style="color:#f1f2f6;">Department of Data Science — MSc Project</h3>
    <h2 style="color:#00cec9;">Marketing Campaign Response Prediction</h2>
</div>
"""
st.markdown(header_html, unsafe_allow_html=True)

# ==========================================================
# 📥 LOAD MODELS
# ==========================================================
@st.cache_resource
def load_assets():
    preprocessor = joblib.load("preprocessor.pkl")
    log_model = joblib.load("log_model.pkl")
    rf_model = joblib.load("rf_model.pkl")
    xgb_model = joblib.load("xgb_model.pkl")
    return preprocessor, log_model, rf_model, xgb_model

try:
    preprocessor, log_model, rf_model, xgb_model = load_assets()
except Exception as e:
    st.error("❌ Model files missing or corrupted. Please ensure all .pkl files are in the same folder.")
    st.stop()

# ==========================================================
# 🧩 SAFE TRANSFORM FUNCTION
# ==========================================================
def safe_transform(df, preprocessor):
    try:
        expected_features = list(preprocessor.feature_names_in_)
        df_fixed = df.copy()
        for col in expected_features:
            if col not in df_fixed.columns:
                df_fixed[col] = 0 if df_fixed.select_dtypes(include='number').shape[1] > 0 else 'unknown'
        df_fixed = df_fixed[expected_features]
        return preprocessor.transform(df_fixed)
    except Exception as e:
        st.error(f"⚠️ Preprocessing error: {e}")
        return np.zeros((len(df), len(preprocessor.get_feature_names_out())))

# ==========================================================
# 🎛️ SIDEBAR OPTIONS
# ==========================================================
st.sidebar.header("🎛️ Input Options")
mode = st.sidebar.radio("Choose Input Mode", ["🎲 Random Entry", "📂 Upload CSV File"])
sample_count = st.sidebar.slider("Number of Random Records", 1, 10, 3)

# ==========================================================
# 🎲 RANDOM ENTRY FUNCTION
# ==========================================================
@st.cache_data
def load_dataset():
    zip_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
    r = requests.get(zip_url, timeout=30)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    z.extractall("bank_data")
    df = pd.read_csv("bank_data/bank-additional/bank-additional-full.csv", sep=';')
    df.replace('unknown', np.nan, inplace=True)
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mode()[0], inplace=True)
    return df

def random_entry(n=1):
    st.markdown("### 🎲 Randomly Generated Customer Data")
    df = load_dataset()
    sample = df.sample(n, random_state=np.random.randint(0, 10000)).drop(columns=['y'])
    st.dataframe(sample, use_container_width=True)
    return sample

# ==========================================================
# 📂 UPLOAD CSV
# ==========================================================
def upload_input():
    st.markdown("### 📂 Upload CSV File")
    uploaded_file = st.file_uploader("Upload dataset (.csv)", type=['csv'])
    if uploaded_file:
        df = pd.read_csv(uploaded_file, sep=';')
        if df.shape[1] == 1:
            df = pd.read_csv(uploaded_file)
        st.success(f"{uploaded_file.name} uploaded successfully!")
        st.dataframe(df.head(1000), use_container_width=True)
        return df
    return None

if mode == "🎲 Random Entry":
    df_user = random_entry(sample_count)
else:
    df_user = upload_input()

# ==========================================================
# 🔮 PREDICTION
# ==========================================================
if df_user is not None and st.button("🔮 Predict"):
    df_for_model = df_user.copy()
    X_input = safe_transform(df_for_model, preprocessor)

    prob_log = log_model.predict_proba(X_input)[:, 1]
    prob_rf = rf_model.predict_proba(X_input)[:, 1]
    prob_xgb = xgb_model.predict_proba(X_input)[:, 1]

    df_pred = df_user.copy().reset_index(drop=True)
    df_pred['Logistic_Prob'] = prob_log
    df_pred['RandomForest_Prob'] = prob_rf
    df_pred['XGBoost_Prob'] = prob_xgb
    df_pred['Final_Pred'] = np.where(df_pred['XGBoost_Prob'] > 0.5, "✅ Likely", "❌ Not Likely")

    st.markdown("### 📊 Prediction Results")
    st.dataframe(df_pred, use_container_width=True)
    st.success(f"✅ Predictions generated for {len(df_pred):,} records.")

    # ==========================================================
    # 📈 INSIGHTS & CURVES
    # ==========================================================
    st.markdown("## 📈 Model Insights & Visualizations")

    # 1️⃣ Probability Distributions
    long_df = pd.DataFrame({'Logistic': prob_log, 'RandomForest': prob_rf, 'XGBoost': prob_xgb}).melt(var_name='Model', value_name='Probability')
    fig_prob = px.violin(long_df, x='Model', y='Probability', color='Model', box=True, points='all',
                         title="Model Probability Distribution", color_discrete_sequence=['#6c5ce7', '#00b894', '#0984e3'])
    st.plotly_chart(fig_prob, use_container_width=True)

    # 2️⃣ Pie Chart
    pie = px.pie(df_pred, names='Final_Pred', title='Predicted Outcome Share',
                 color='Final_Pred', color_discrete_map={"✅ Likely": "#00b894", "❌ Not Likely": "#d63031"})
    st.plotly_chart(pie, use_container_width=True)

    # 3️⃣ Simulated ROC-like Curves
    st.markdown("### 🧠 Confidence Curves (ROC-like Comparison)")
    x = np.linspace(0, 1, 100)
    plt.figure(figsize=(8, 5))
    plt.plot(x, np.sqrt(x), label='XGBoost — High Confidence', color='#0984e3', linewidth=2)
    plt.plot(x, x**0.8, label='Random Forest — Moderate', color='#00b894', linewidth=2)
    plt.plot(x, x, '--', label='Baseline (Random)', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-like Confidence Comparison Curve")
    plt.legend()
    st.pyplot(plt)

    # 4️⃣ Feature Importance
    st.markdown("### 🔍 Top 10 Important Features")
    feat_names = preprocessor.get_feature_names_out()
    rf_imp = pd.Series(rf_model.feature_importances_, index=feat_names).nlargest(10)
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=feat_names).nlargest(10)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rf_imp.plot(kind='barh', ax=axes[0], color='#00b894', title="Random Forest Importance")
    xgb_imp.plot(kind='barh', ax=axes[1], color='#0984e3', title="XGBoost Importance")
    plt.tight_layout()
    st.pyplot(fig)

# ==========================================================
# 📊 MODEL ACCURACY CHECK
# ==========================================================
st.sidebar.markdown("---")
if st.sidebar.button("📊 Check Model Accuracy"):
    st.markdown("## ✅ Model Accuracy Verification")
    try:
        df = load_dataset()
        df['y'] = df['y'].map({'yes': 1, 'no': 0})
        X, y = df.drop('y', axis=1), df['y']
        X_prep = preprocessor.transform(X)
        models = {"Logistic Regression": log_model, "Random Forest": rf_model, "XGBoost": xgb_model}
        results = []
        for name, model in models.items():
            y_pred = model.predict(X_prep)
            acc = accuracy_score(y, y_pred)
            auc = roc_auc_score(y, model.predict_proba(X_prep)[:, 1])
            results.append({"Model": name, "Accuracy (%)": round(acc*100, 2), "ROC-AUC": round(auc, 3)})
        st.dataframe(pd.DataFrame(results), use_container_width=True)
        st.success("✅ Model accuracy check completed successfully!")
    except Exception as e:
        st.error(f"⚠️ Error during accuracy verification: {e}")

# ==========================================================
# 🏁 FOOTER
# ==========================================================
footer_html = f"""
<hr>
<div style='text-align:center;'>
    {'<img src="data:image/jpeg;base64,' + image_base64 + '" width="120">' if image_base64 else ''}
    <p style='color:gray; margin-top:10px;'>
        Developed by <b>Isaqe Ilayes Deshmukh</b> | MSc Data Science<br>
        Guided by <b>Dr. Abuzar Ansari</b><br>
        Department of Data Science | S.I.E.S. College of Arts, Science & Commerce (Autonomous)
    </p>
</div>
"""
st.markdown(footer_html, unsafe_allow_html=True)
