import pickle
import time
from pathlib import Path
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero {
            background: linear-gradient(135deg, #0b132b 0%, #1c2541 55%, #2563eb 100%);
            padding: 1.8rem 2.1rem;
            border-radius: 18px;
            color: #ffffff;
            margin-bottom: 1.5rem;
            box-shadow: 0 14px 30px rgba(11, 19, 43, 0.22);
        }
        .hero h1 { margin: 0; font-size: 2.05rem; font-weight: 700; letter-spacing: -0.02em; }
        .hero p { margin: 0.45rem 0 0; opacity: 0.9; font-size: 1rem; }

        @keyframes pulseRing {
            0% { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0.55); }
            70% { box-shadow: 0 0 0 14px rgba(37, 99, 235, 0); }
            100% { box-shadow: 0 0 0 0 rgba(37, 99, 235, 0); }
        }
        @keyframes cardReveal {
            0% { opacity: 0; transform: translateY(14px) scale(0.97); }
            65% { opacity: 1; transform: translateY(-3px) scale(1.01); }
            100% { opacity: 1; transform: translateY(0) scale(1); }
        }
        @keyframes shakeReject {
            0%, 100% { transform: translateX(0); }
            20% { transform: translateX(-7px); }
            40% { transform: translateX(7px); }
            60% { transform: translateX(-5px); }
            80% { transform: translateX(5px); }
        }

        div.stButton > button[kind="primary"] {
            width: 100%;
            padding: 0.8rem 1.25rem;
            font-size: 1.05rem;
            font-weight: 600;
            border-radius: 12px;
            animation: pulseRing 2.2s infinite;
            transition: transform 0.15s ease, filter 0.15s ease;
        }
        div.stButton > button[kind="primary"]:hover {
            transform: translateY(-2px);
            filter: brightness(1.06);
        }
        div.stButton > button[kind="primary"]:active {
            transform: scale(0.97);
        }

        .verdict-card {
            padding: 1.5rem 1.75rem;
            border-radius: 16px;
            margin-top: 1rem;
        }
        .verdict-approved {
            background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
            border: 2px solid #10b981;
            color: #065f46;
            animation: cardReveal 0.5s ease-out;
        }
        .verdict-rejected {
            background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
            border: 2px solid #ef4444;
            color: #991b1b;
            animation: cardReveal 0.45s ease-out, shakeReject 0.4s ease-in-out 0.15s;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


st.markdown(
    """
    <div class="hero">
        <h1>🏦 Loan Approval Predictor</h1>
        <p>Interactive Decision Tree classifier UI with live confidence &amp; prediction effects</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model_file = Path("model.pkl") if Path("model.pkl").exists() else Path("decision.pkl")
if not model_file.exists():
    st.error("Place `model.pkl` next to `app.py` before running the app.")
    st.stop()

try:
    model = load_model(str(model_file))
except Exception as exc:
    st.error(f"Failed to load `{model_file.name}`: {exc}")
    st.info(
        f"Runtime scikit-learn is `{sklearn.__version__}`, while this pickle expects `1.6.1`. "
        "Pin `scikit-learn==1.6.1` in `requirements.txt` (with Python 3.11/3.12) and clear cache & reboot."
    )
    st.stop()

with st.sidebar:
    st.header("Model Details")
    st.write(f"**File:** `{model_file.name}`")
    st.write(f"**Runtime sklearn:** `{sklearn.__version__}`")
    st.write(f"**Saved sklearn:** `{getattr(model, '_sklearn_version', 'unknown')}`")
    st.divider()
    st.subheader("Encoding Mapping")
    st.caption("Adjust if your training pipeline used opposite numeric codes.")
    grad_code = st.number_input("Graduate", value=1, step=1)
    non_grad_code = st.number_input("Not Graduate", value=0, step=1)
    emp_yes_code = st.number_input("Self-Employed: Yes", value=1, step=1)
    emp_no_code = st.number_input("Self-Employed: No", value=0, step=1)
    effect_mode = st.selectbox("Click Effect", ["Balloons + Toast", "Snow + Toast", "Toast Only"])

with st.form("prediction_form"):
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Applicant Profile")
        no_of_dependents = st.number_input("Dependents", min_value=0, max_value=20, value=2, step=1)
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        income_annum = st.number_input("Annual Income", min_value=0.0, value=8000000.0, step=100000.0)
        loan_amount = st.number_input("Loan Amount", min_value=0.0, value=20000000.0, step=100000.0)
        cibil_score = st.slider("CIBIL Score", min_value=300, max_value=900, value=750, step=1)

    with right:
        st.subheader("Asset Valuation")
        residential_assets_value = st.number_input(
            "Residential Assets", min_value=0.0, value=5000000.0, step=100000.0
        )
        commercial_assets_value = st.number_input(
            "Commercial Assets", min_value=0.0, value=2000000.0, step=100000.0
        )
        luxury_assets_value = st.number_input(
            "Luxury Assets", min_value=0.0, value=1500000.0, step=100000.0
        )
        bank_asset_value = st.number_input(
            "Bank Assets", min_value=0.0, value=3000000.0, step=100000.0
        )

    predict_clicked = st.form_submit_button("⚡ Predict Loan Status", type="primary")

if predict_clicked:
    progress = st.progress(0, text="Scoring applicant profile...")
    for pct in (35, 75, 100):
        time.sleep(0.08)
        progress.progress(pct, text="Running decision tree...")

    row = {
        "no_of_dependents": no_of_dependents,
        "education": grad_code if education == "Graduate" else non_grad_code,
        "self_employed": emp_yes_code if self_employed == "Yes" else emp_no_code,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value,
    }
    columns = list(getattr(model, "feature_names_in_", row.keys()))
    X = pd.DataFrame([[row[c] for c in columns]], columns=columns)

    raw_pred = str(model.predict(X)[0]).strip()
    proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
    progress.empty()

    st.toast(f"Decision: {raw_pred}", icon="🏦")

    if raw_pred.lower() == "approved":
        if effect_mode == "Balloons + Toast":
            st.balloons()
        elif effect_mode == "Snow + Toast":
            st.snow()
        st.markdown(
            """
            <div class="verdict-card verdict-approved">
                <h3>✅ Loan Approved</h3>
                <p>The decision tree classifies this application as <strong>Approved</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="verdict-card verdict-rejected">
                <h3>❌ Loan Rejected</h3>
                <p>The decision tree classifies this application as <strong>Rejected</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if proba is not None and hasattr(model, "classes_"):
        st.markdown("#### Class Probabilities")
        cols = st.columns(len(model.classes_))
        for i, (label, score) in enumerate(zip(model.classes_, proba)):
            cols[i].metric(str(label).strip(), f"{score * 100:.1f}%")
