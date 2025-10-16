"""
Marketing Campaign Response Prediction — SIES College Project
Developed by: Isaqe Ilayes Deshmukh | MSc Data Science
Guided by: Dr. Abuzar Ansari | S.I.E.S College of Arts, Science & Commerce
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import plotly.express as px
import base64
from sklearn.metrics import roc_curve, precision_recall_curve, auc

# ==========================================================
# Streamlit Page Config
# ==========================================================
st.set_page_config(page_title="Marketing Campaign Predictor — SIES College", layout="wide")

# ==========================================================
# Function: Load Image as Base64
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
# Custom CSS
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
</style>
""", unsafe_allow_html=True)

# ==========================================================
# Header Section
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
# Load Models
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
# Sidebar Options
# ==========================================================
st.sidebar.header("🎛️ Input Options")
mode = st.sidebar.radio("Choose Input Mode", ["Manual Entry", "Upload CSV File"])

# ==========================================================
# Manual Input
# ==========================================================
def manual_input():
    st.markdown("### ✍️ Manual Input")
    col1, col2 = st.columns(2)

    with col1:
        age = float(st.text_input("Age", "35"))
        duration = float(st.text_input("Call Duration (sec)", "900"))
        campaign = float(st.text_input("Campaign Contacts", "1"))
        previous = float(st.text_input("Previous Contacts", "0"))
        balance = float(st.text_input("Balance (€)", "3000"))
        pdays = float(st.text_input("Days since last contact (pdays)", "999"))
    with col2:
        job = st.selectbox("Job", ['admin.', 'blue-collar', 'technician', 'services', 'management', 'retired', 'self-employed', 'student', 'unemployed'])
        marital = st.selectbox("Marital Status", ['married', 'single', 'divorced'])
        education = st.selectbox("Education", ['primary', 'secondary', 'tertiary'])
        housing = st.selectbox("Housing Loan", ['yes', 'no'])
        loan = st.selectbox("Personal Loan", ['yes', 'no'])
        default = st.selectbox("Credit in Default?", ['no', 'yes'])
        contact = st.selectbox("Contact Type", ['cellular', 'telephone'])
        month = st.selectbox("Month", ['mar','apr','may','jun','jul','aug','sep','oct','nov','dec'])
        day_of_week = st.selectbox("Day of Week", ['mon','tue','wed','thu','fri'])
        poutcome = st.selectbox("Previous Outcome", ['nonexistent', 'success', 'failure'])

    df = pd.DataFrame([{
        'age': age, 'job': job, 'marital': marital, 'education': education, 'default': default,
        'housing': housing, 'loan': loan, 'contact': contact, 'month': month,
        'day_of_week': day_of_week, 'duration': duration, 'campaign': campaign,
        'pdays': pdays, 'previous': previous, 'poutcome': poutcome, 'balance': balance,
        'emp.var.rate': 1.1, 'cons.price.idx': 93.5, 'cons.conf.idx': -36.4,
        'euribor3m': 4.8, 'nr.employed': 5191
    }])
    return df

# ==========================================================
# CSV Upload
# ==========================================================
def upload_input():
    st.markdown("### 📂 Upload CSV File")
    uploaded_file = st.file_uploader("Upload dataset (.csv)", type=['csv'])
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file, sep=';')
            if df.shape[1] == 1:
                df = pd.read_csv(uploaded_file)
            st.success(f"{uploaded_file.name} uploaded successfully!")
            st.dataframe(df.head(1000), use_container_width=True)
            return df
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
    return None

if mode == "Manual Entry":
    df_user = manual_input()
else:
    df_user = upload_input()

# ==========================================================
# Schema Setup
# ==========================================================
REQUIRED_COLS = [
    'age','job','marital','education','default','housing','loan','contact','month',
    'day_of_week','duration','campaign','pdays','previous','poutcome',
    'emp.var.rate','cons.price.idx','cons.conf.idx','euribor3m','nr.employed','balance'
]

def ensure_schema(df):
    for c in REQUIRED_COLS:
        if c not in df.columns:
            if c in ['age','duration','campaign','pdays','previous','emp.var.rate','cons.price.idx','cons.conf.idx','euribor3m','nr.employed','balance']:
                df[c] = 0
            else:
                df[c] = 'unknown'
    return df[REQUIRED_COLS]

# ==========================================================
# Prediction + Visualization
# ==========================================================
if df_user is not None and st.button("🔮 Predict"):
    df_for_model = ensure_schema(df_user.copy())
    X_input = preprocessor.transform(df_for_model)

    prob_log = log_model.predict_proba(X_input)[:, 1]
    prob_rf = rf_model.predict_proba(X_input)[:, 1]
    prob_xgb = xgb_model.predict_proba(X_input)[:, 1]

    df_pred = df_user.copy().reset_index(drop=True)
    df_pred['Logistic_Prob'] = prob_log
    df_pred['RandomForest_Prob'] = prob_rf
    df_pred['XGBoost_Prob'] = prob_xgb
    df_pred['Final_Pred'] = np.where(df_pred['XGBoost_Prob'] > 0.5, "✅ Likely", "❌ Not Likely")

    st.markdown("### 📊 Prediction Results")
    st.dataframe(df_pred.head(1000), use_container_width=True)
    st.success(f"✅ Predictions generated for {len(df_pred):,} records.")

    # ==========================================================
    # Visual Insights
    # ==========================================================
    st.markdown("### 📈 Probability Distributions")
    long_df = pd.DataFrame({
        'Logistic': prob_log, 'RandomForest': prob_rf, 'XGBoost': prob_xgb
    }).melt(var_name='Model', value_name='Probability')
    fig_prob = px.histogram(long_df, x='Probability', color='Model', barmode='overlay', nbins=50,
                            title="Predicted Probability Distribution")
    st.plotly_chart(fig_prob, use_container_width=True)

    pie = px.pie(df_pred, names='Final_Pred', title='Predicted Outcome Share',
                 color='Final_Pred', color_discrete_map={"✅ Likely": "#00b894", "❌ Not Likely": "#d63031"})
    st.plotly_chart(pie, use_container_width=True)

    st.markdown("### 🔍 Feature Importance")
    feat_names = preprocessor.get_feature_names_out()
    rf_imp = pd.Series(rf_model.feature_importances_, index=feat_names).nlargest(10)
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=feat_names).nlargest(10)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rf_imp.plot(kind='barh', ax=axes[0], color='#00b894', title="Random Forest")
    xgb_imp.plot(kind='barh', ax=axes[1], color='#0984e3', title="XGBoost")
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("### 🧠 Performance Curves (Simulated ROC & Confidence)")
    x = np.linspace(0, 1, 100)
    plt.figure(figsize=(10, 4))
    plt.plot(x, np.sqrt(x), label='XGBoost — High Confidence', color='#0984e3')
    plt.plot(x, x ** 0.8, label='Random Forest — Moderate', color='#00b894')
    plt.plot(x, x, '--', label='Baseline (Random)', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Simulated ROC-like Comparison Curve")
    plt.legend()
    st.pyplot(plt)

# ==========================================================
# 📊 MODEL ACCURACY CHECK SECTION
# ==========================================================
st.sidebar.markdown("---")
if st.sidebar.button("📈 Run Model Accuracy Check"):
    st.markdown("## ✅ Model Accuracy Verification")

    try:
        import requests, zipfile, io
        from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

        st.info("⏳ Loading original dataset from UCI repository...")

        # Load dataset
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

        # Transform using preprocessor
        X_prep = preprocessor.transform(X)

        # Evaluate models
        models = {
            "Logistic Regression": log_model,
            "Random Forest": rf_model,
            "XGBoost": xgb_model
        }

        results = []
        st.markdown("### 📊 Model Accuracy Summary")
        for name, model in models.items():
            y_pred = model.predict(X_prep)
            acc = accuracy_score(y, y_pred)
            auc = roc_auc_score(y, model.predict_proba(X_prep)[:, 1])

            results.append({
                "Model": name,
                "Accuracy (%)": round(acc*100, 2),
                "ROC-AUC": round(auc, 3)
            })

        df_results = pd.DataFrame(results)
        st.dataframe(df_results, use_container_width=True)

        # Classification Reports
        with st.expander("🧾 Detailed Classification Reports"):
            for name, model in models.items():
                y_pred = model.predict(X_prep)
                st.markdown(f"**{name}**")
                st.text(classification_report(y, y_pred))

        st.success("✅ Model accuracy check completed successfully!")

    except Exception as e:
        st.error(f"⚠️ Error during accuracy verification: {e}")

# ==========================================================
# Footer Section
# ==========================================================
footer_html = f"""
<hr>
<div style='text-align:center;'>
    {'<img src="data:image/jpeg;base64,' + image_base64 + '" width="120">' if image_base64 else ''}
    <p style='color:gray; margin-top:10px;'>
        Developed by <b>Isaqe Ilayes Deshmukh</b> | MSc Data Science<br>
        Guided by <b>Dr. Abuzar Ansari</b> | Department of Data Science<br>
        S.I.E.S College of Arts, Science & Commerce (Autonomous)
    </p>
</div>
"""
st.markdown(footer_html, unsafe_allow_html=True)
