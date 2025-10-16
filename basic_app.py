"""
Marketing Campaign Response Prediction — Pro Edition
Developed by: Isaqe Ilayes Deshmukh | MSc Data Science | Guided by Dr. Abuzar Ansari
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, auc, confusion_matrix, classification_report

# -------------------------
# Streamlit Config + Theme
# -------------------------
st.set_page_config(page_title="Marketing Campaign Predictor — Pro", layout="wide")

custom_css = """
<style>
body { background-color: #f7f9fc; color: #333; font-family: 'Segoe UI', Roboto, sans-serif; }
h1, h2, h3, h4, h5 { color: #2b5876; font-weight: 700; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #2b5876 0%, #4e4376 100%); color: white; }
[data-testid="stSidebar"] * { color: white !important; }
.stButton>button { background: linear-gradient(90deg, #2b5876 0%, #4e4376 100%); color: white; border-radius: 8px; font-weight: 600; }
.stDataFrame { border-radius: 12px; box-shadow: 0 6px 18px rgba(0,0,0,0.06); }
footer { visibility: hidden; }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center;'>🤖 Marketing Campaign Response Prediction — Pro</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Predict customer term-deposit subscription using trained ML models (Logistic Regression, Random Forest, XGBoost).</p>", unsafe_allow_html=True)

# -------------------------
# Dark Mode Toggle
# -------------------------
theme = st.sidebar.toggle("🌗 Dark Mode", False)
if theme:
    st.markdown("""
    <style>
    body { background-color: #0E1117; color: #FAFAFA; }
    .stButton>button { background: #00b894; color: white; }
    </style>
    """, unsafe_allow_html=True)

# -------------------------
# Load Models
# -------------------------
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
    st.error("❌ Could not load preprocessor/models. Ensure all .pkl files are in the same folder.")
    st.stop()

# -------------------------
# Sidebar Input Options
# -------------------------
st.sidebar.header("🎛️ Input Options")
mode = st.sidebar.radio("Choose Input Mode", ["Manual Entry", "Upload CSV File"])

REQUIRED_COLS = [
    'age','job','marital','education','default','housing','loan','contact','month',
    'day_of_week','duration','campaign','pdays','previous','poutcome',
    'emp.var.rate','cons.price.idx','cons.conf.idx','euribor3m','nr.employed','balance'
]

# -------------------------
# Manual Input Section
# -------------------------
def manual_input():
    st.markdown("### ✍️ Manual Input")
    col1, col2 = st.columns(2)
    with col1:
        age = st.text_input("Age", "35")
        duration = st.text_input("Call Duration (sec)", "900")
        campaign = st.text_input("Campaign Contacts", "1")
        previous = st.text_input("Previous Contacts", "0")
        balance = st.text_input("Balance (€)", "3000")
        pdays = st.text_input("Days since last contact (pdays)", "999")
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

    def to_float(s, default=0.0):
        try:
            return float(str(s).strip())
        except:
            return default

    data = {
        'age': to_float(age, 35),
        'job': job,
        'marital': marital,
        'education': education,
        'default': default,
        'housing': housing,
        'loan': loan,
        'contact': contact,
        'month': month,
        'day_of_week': day_of_week,
        'duration': to_float(duration, 900),
        'campaign': to_float(campaign, 1),
        'pdays': to_float(pdays, 999),
        'previous': to_float(previous, 0),
        'poutcome': poutcome,
        'balance': to_float(balance, 3000),
        'emp.var.rate': 1.1,
        'cons.price.idx': 93.5,
        'cons.conf.idx': -36.4,
        'euribor3m': 4.8,
        'nr.employed': 5191
    }
    return pd.DataFrame([data])

# -------------------------
# Upload CSV Section
# -------------------------
def upload_input():
    st.markdown("### 📂 Upload CSV File")
    uploaded_file = st.file_uploader("Upload dataset (.csv). For UCI bank dataset, separator is ';'.", type=['csv'])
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

# -------------------------
# Select Mode
# -------------------------
if mode == "Manual Entry":
    df_user = manual_input()
else:
    df_user = upload_input()

# -------------------------
# Schema Alignment
# -------------------------
def ensure_schema(df):
    for c in REQUIRED_COLS:
        if c not in df.columns:
            if c in ['age','duration','campaign','pdays','previous','emp.var.rate','cons.price.idx','cons.conf.idx','euribor3m','nr.employed','balance']:
                df[c] = 0
            else:
                df[c] = 'unknown'
    return df[REQUIRED_COLS]

# -------------------------
# Prediction Button
# -------------------------
if df_user is not None and st.button("🔮 Predict"):
    with st.spinner("Running models..."):
        try:
            y_true = None
            if 'y' in df_user.columns:
                y_true = df_user['y'].map({'yes':1, 'no':0}).fillna(0)

            df_for_model = ensure_schema(df_user.copy())
            X_input = preprocessor.transform(df_for_model)

            prob_log = log_model.predict_proba(X_input)[:, 1]
            prob_rf  = rf_model.predict_proba(X_input)[:, 1]
            prob_xgb = xgb_model.predict_proba(X_input)[:, 1]

            df_pred = df_user.copy().reset_index(drop=True)
            df_pred['Logistic_Prob'] = prob_log
            df_pred['RandomForest_Prob'] = prob_rf
            df_pred['XGBoost_Prob'] = prob_xgb
            df_pred['Final_Pred'] = np.where(df_pred['XGBoost_Prob'] > 0.5, "✅ Likely", "❌ Not Likely")

            if len(df_pred) > 1:
                st.markdown("### 📊 Prediction Results (Preview)")
                st.dataframe(df_pred.head(1000), use_container_width=True)
                st.success(f"✅ Predictions generated for {len(df_pred):,} records.")
            else:
                st.markdown("### 📊 Single Prediction Result")
                r = df_pred.iloc[0]
                st.write(f"**Logistic Regression:** {r['Logistic_Prob']*100:.2f}%")
                st.write(f"**Random Forest:** {r['RandomForest_Prob']*100:.2f}%")
                st.write(f"**XGBoost:** {r['XGBoost_Prob']*100:.2f}%")
                st.write(f"**Final Decision:** {r['Final_Pred']}")

            buffer = BytesIO()
            df_pred.to_csv(buffer, index=False)
            st.download_button("⬇️ Download Predictions", buffer.getvalue(), file_name="predictions.csv", mime="text/csv")

            # -------------------------
            # Visualizations
            # -------------------------
            st.markdown("---")
            st.markdown("## 🔍 Model Insights & Visuals")

            long_df = pd.DataFrame({
                'Logistic': prob_log, 'RandomForest': prob_rf, 'XGBoost': prob_xgb
            }).melt(var_name='Model', value_name='Probability')
            fig_prob = px.histogram(long_df, x='Probability', color='Model', barmode='overlay', nbins=50,
                                    title="Predicted Probability Distribution")
            st.plotly_chart(fig_prob, use_container_width=True)

            if len(df_pred) > 1:
                pie = px.pie(df_pred, names='Final_Pred', title='Predicted Outcome Share',
                             color='Final_Pred', color_discrete_map={"✅ Likely": "#00b894", "❌ Not Likely": "#d63031"})
                st.plotly_chart(pie, use_container_width=True)

            # Feature Importance
            st.markdown("### Feature Importance (Top 10)")
            feat_names = preprocessor.get_feature_names_out()
            rf_imp = pd.Series(rf_model.feature_importances_, index=feat_names).nlargest(10)
            xgb_imp = pd.Series(xgb_model.feature_importances_, index=feat_names).nlargest(10)

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            rf_imp.plot(kind='barh', ax=axes[0], color='#00b894', title="Random Forest")
            xgb_imp.plot(kind='barh', ax=axes[1], color='#0984e3', title="XGBoost")
            plt.tight_layout()
            st.pyplot(fig)

            # -------------------------
            # Performance Curves (only for CSV uploads)
            # -------------------------
            if mode == "Upload CSV File":
                st.markdown("### 📈 Performance Curves (ROC & Precision-Recall)")
                if y_true is not None:
                    valid_idx = ~y_true.isna()
                    if valid_idx.sum() > 2:
                        yv = y_true[valid_idx]
                        preds = {'Logistic': prob_log[valid_idx], 'RandomForest': prob_rf[valid_idx], 'XGBoost': prob_xgb[valid_idx]}

                        # ROC
                        fig_roc = go.Figure()
                        for name, p in preds.items():
                            fpr, tpr, _ = roc_curve(yv, p)
                            auc_s = roc_auc_score(yv, p)
                            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f"{name} (AUC {auc_s:.3f})"))
                        fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', line=dict(dash='dash', color='gray'), name='Chance'))
                        fig_roc.update_layout(title="ROC Curve Comparison", xaxis_title="FPR", yaxis_title="TPR")
                        st.plotly_chart(fig_roc, use_container_width=True)

                        # PR Curve
                        fig_pr = go.Figure()
                        for name, p in preds.items():
                            prec, rec, _ = precision_recall_curve(yv, p)
                            pr_auc = auc(rec, prec)
                            fig_pr.add_trace(go.Scatter(x=rec, y=prec, mode='lines', name=f"{name} (AUC {pr_auc:.3f})"))
                        fig_pr.update_layout(title="Precision-Recall Curve Comparison", xaxis_title="Recall", yaxis_title="Precision")
                        st.plotly_chart(fig_pr, use_container_width=True)

                        # AUC Bar
                        auc_df = pd.DataFrame({
                            'Model': preds.keys(),
                            'ROC_AUC': [roc_auc_score(yv, preds[m]) for m in preds]
                        })
                        fig_auc = px.bar(auc_df, x='Model', y='ROC_AUC', text='ROC_AUC', title='AUC Score Comparison')
                        st.plotly_chart(fig_auc, use_container_width=True)
                    else:
                        st.warning("Not enough labeled rows to compute performance curves.")
                else:
                    st.info("Upload dataset with 'y' column (yes/no or 1/0) to view performance curves.")

        except Exception as e:
            st.error(f"Prediction error: {e}")

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.markdown("""
<center>
<small style='color:gray;'>Developed by <b>Isaqe Ilayes Deshmukh</b> | MSc Data Science<br>
Guided by <b>Dr. Abuzar Ansari</b> | S.I.E.S College</small>
</center>
""", unsafe_allow_html=True)
