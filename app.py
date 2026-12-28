from pathlib import Path
import pickle
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "decision.pkl"

FEATURE_ORDER = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at 12% 8%, #1e3a8a 0%, #0f172a 48%, #060911 100%);
            color: #f8fafc;
        }
        .hero-card {
            padding: 1.6rem 1.9rem;
            border-radius: 20px;
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.24), rgba(16, 185, 129, 0.14));
            border: 1px solid rgba(148, 163, 184, 0.3);
            margin-bottom: 1.25rem;
        }
        .verdict-box {
            padding: 1.8rem;
            border-radius: 20px;
            text-align: center;
            margin-bottom: 1rem;
        }
        .verdict-approved {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.28), rgba(5, 150, 105, 0.12));
            border: 1.5px solid #34d399;
            box-shadow: 0 0 34px rgba(16, 185, 129, 0.26);
        }
        .verdict-rejected {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.28), rgba(185, 28, 28, 0.12));
            border: 1.5px solid #f87171;
            box-shadow: 0 0 34px rgba(239, 68, 68, 0.26);
        }
        .verdict-title {
            font-size: 2.15rem;
            font-weight: 800;
            margin: 0.25rem 0;
        }
        .verdict-sub {
            color: #e2e8f0;
            font-size: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _unwrap_estimator(obj):
    if isinstance(obj, dict):
        for key in ("model", "estimator", "pipeline", "clf"):
            candidate = obj.get(key)
            if hasattr(candidate, "predict"):
                return candidate
    return obj


@st.cache_resource
def load_model(path: Path):
    if not path.is_file():
        nearby = sorted(p.name for p in path.parent.iterdir() if p.is_file())
        return None, (
            f"Missing `decision.pkl` at `{path}`.\n"
            f"Files in `{path.parent}`: {nearby}"
        )

    try:
        with path.open("rb") as f:
            raw = pickle.load(f)
    except Exception as pickle_err:
        try:
            raw = joblib.load(path)
        except Exception as joblib_err:
            return None, (
                f"Failed to load `decision.pkl` "
                f"(pickle: {pickle_err} | joblib: {joblib_err})"
            )

    estimator = _unwrap_estimator(raw)
    if not hasattr(estimator, "predict"):
        return None, "`decision.pkl` does not contain a valid scikit-learn estimator."
    return estimator, None


def normalize_label(val) -> str:
    return str(val).strip().lower()


def play_effect(is_approved: bool, confidence: float, mode: str):
    if mode == "Silent":
        return
    if is_approved:
        if mode == "Balloons + Toast":
            st.balloons()
        st.toast(f"Loan Approved ({confidence * 100:.1f}% confidence)", icon="🎉")
    else:
        if mode == "Balloons + Toast":
            st.snow()
        st.toast(f"Loan Rejected ({confidence * 100:.1f}% confidence)", icon="⚠️")


st.markdown(
    """
    <div class="hero-card">
        <h1 style="margin:0; font-size:2.15rem;">🏦 Loan Approval Predictor</h1>
        <p style="margin:0.35rem 0 0; color:#cbd5e1;">
            Interactive Decision Tree UI (<code>decision.pkl</code>) with live confidence & prediction effects.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

model, load_error = load_model(MODEL_PATH)
if load_error or model is None:
    st.error("Model could not be loaded.")
    st.code(load_error)
    st.info(
        "Put `decision.pkl`, `app.py`, and `requirements.txt` in the same folder "
        "(and push `decision.pkl` to the deployed GitHub branch), then reboot the app."
    )
    st.stop()

# Sidebar inputs
st.sidebar.header("Applicant Profile")
no_of_dependents = st.sidebar.slider("Dependents", min_value=0, max_value=10, value=1)
education_label = st.sidebar.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed_label = st.sidebar.selectbox("Self Employed", ["No", "Yes"])

# Adjust if your training notebook used inverse binary encoding.
education_val = 1 if education_label == "Graduate" else 0
self_employed_val = 1 if self_employed_label == "Yes" else 0

st.sidebar.header("Income & Credit")
income_annum = st.sidebar.number_input(
    "Annual Income", min_value=0, max_value=100_000_000, value=4_500_000, step=100_000
)
loan_amount = st.sidebar.number_input(
    "Loan Amount", min_value=0, max_value=200_000_000, value=12_000_000, step=250_000
)
cibil_score = st.sidebar.slider("CIBIL Score", min_value=300, max_value=900, value=750, step=5)

st.sidebar.header("Assets Valuation")
residential_assets_value = st.sidebar.number_input(
    "Residential Assets Value", min_value=0, max_value=200_000_000, value=5_000_000, step=250_000
)
commercial_assets_value = st.sidebar.number_input(
    "Commercial Assets Value", min_value=0, max_value=200_000_000, value=2_000_000, step=250_000
)
luxury_assets_value = st.sidebar.number_input(
    "Luxury Assets Value", min_value=0, max_value=200_000_000, value=1_500_000, step=250_000
)
bank_asset_value = st.sidebar.number_input(
    "Bank Asset Value", min_value=0, max_value=200_000_000, value=2_500_000, step=250_000
)

effect_mode = st.sidebar.selectbox(
    "Prediction Effects",
    ["Balloons + Toast", "Toast Only", "Silent"],
    index=0,
)

row = {
    "no_of_dependents": int(no_of_dependents),
    "education": int(education_val),
    "self_employed": int(self_employed_val),
    "income_annum": float(income_annum),
    "loan_amount": float(loan_amount),
    "cibil_score": float(cibil_score),
    "residential_assets_value": float(residential_assets_value),
    "commercial_assets_value": float(commercial_assets_value),
    "luxury_assets_value": float(luxury_assets_value),
    "bank_asset_value": float(bank_asset_value),
}

X = pd.DataFrame([row])
expected_cols = list(getattr(model, "feature_names_in_", FEATURE_ORDER))
for col in expected_cols:
    if col not in X.columns:
        X[col] = 0.0
X = X[expected_cols]

total_assets = (
    residential_assets_value
    + commercial_assets_value
    + luxury_assets_value
    + bank_asset_value
)
lti_ratio = (loan_amount / income_annum) if income_annum > 0 else np.inf

m1, m2, m3, m4 = st.columns(4)
m1.metric("Annual Income", f"{income_annum:,.0f}")
m2.metric("Loan Amount", f"{loan_amount:,.0f}")
m3.metric("Total Assets", f"{total_assets:,.0f}")
m4.metric("Loan / Income", "∞" if np.isinf(lti_ratio) else f"{lti_ratio:.2f}x")

left, right = st.columns([1.15, 1], gap="large")

with left:
    st.subheader("Input Feature Vector")
    st.dataframe(X, width="stretch", hide_index=True)
    replay_clicked = st.button("✨ Replay Prediction Effect", width="stretch")

with right:
    st.subheader("Live Verdict & Confidence")
    try:
        pred = model.predict(X)[0]
        pred_norm = normalize_label(pred)
        is_approved = pred_norm in {"approved", "1", "true", "yes", "y"}

        classes = list(getattr(model, "classes_", []))
        if hasattr(model, "predict_proba"):
            probs = np.asarray(model.predict_proba(X)[0], dtype=float)
            prob_map = {normalize_label(c): float(p) for c, p in zip(classes, probs)}
            approve_prob = prob_map.get("approved", 1.0 if is_approved else 0.0)
            reject_prob = prob_map.get("rejected", 1.0 - approve_prob)
            confidence = approve_prob if is_approved else reject_prob
        else:
            approve_prob = 1.0 if is_approved else 0.0
            reject_prob = 1.0 - approve_prob
            confidence = 1.0

        box_cls = "verdict-approved" if is_approved else "verdict-rejected"
        badge = "✅ APPROVED" if is_approved else "❌ REJECTED"
        st.markdown(
            f"""
            <div class="verdict-box {box_cls}">
                <div class="verdict-sub">Decision Tree Prediction</div>
                <div class="verdict-title">{badge}</div>
                <div class="verdict-sub">Confidence: <strong>{confidence * 100:.1f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(
            min(max(approve_prob, 0.0), 1.0),
            text=f"Approved: {approve_prob * 100:.1f}%",
        )
        st.progress(
            min(max(reject_prob, 0.0), 1.0),
            text=f"Rejected: {reject_prob * 100:.1f}%",
        )

        verdict_sig = f"{badge}_{round(confidence, 4)}"
        prev_sig = st.session_state.get("prev_verdict_sig")
        if replay_clicked or (prev_sig is not None and prev_sig != verdict_sig):
            play_effect(is_approved, confidence, effect_mode)
        st.session_state["prev_verdict_sig"] = verdict_sig

    except Exception as pred_err:
        st.error(f"Prediction failed: {pred_err}")

if hasattr(model, "feature_importances_"):
    with st.expander("🌲 Decision Tree Feature Importances"):
        imp_df = (
            pd.DataFrame(
                {
                    "Feature": expected_cols,
                    "Importance": model.feature_importances_,
                }
            )
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        st.bar_chart(imp_df.set_index("Feature"), width="stretch")
