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
            background: radial-gradient(circle at 15% 10%, #172554 0%, #0f172a 48%, #070b14 100%);
            color: #f8fafc;
        }
        .hero-card {
            padding: 1.6rem 1.85rem;
            border-radius: 20px;
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.22), rgba(16, 185, 129, 0.14));
            border: 1px solid rgba(148, 163, 184, 0.28);
            backdrop-filter: blur(10px);
            margin-bottom: 1.25rem;
        }
        .verdict-box {
            padding: 1.75rem;
            border-radius: 20px;
            text-align: center;
            margin-bottom: 1rem;
        }
        .verdict-approved {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.28), rgba(5, 150, 105, 0.12));
            border: 1.5px solid #34d399;
            box-shadow: 0 0 32px rgba(16, 185, 129, 0.25);
        }
        .verdict-rejected {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.28), rgba(185, 28, 28, 0.12));
            border: 1.5px solid #f87171;
            box-shadow: 0 0 32px rgba(239, 68, 68, 0.25);
        }
        .verdict-title {
            font-size: 2.1rem;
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


def find_model_candidates(base_dir: Path) -> list[Path]:
    preferred = [
        base_dir / "decisionl.pkl",
        base_dir / "decision.pkl",
        base_dir / "decision (1).pkl",
        base_dir / "model.pkl",
    ]
    found = [p for p in preferred if p.is_file()]
    for p in sorted(base_dir.rglob("*.pkl")):
        if p.is_file() and p not in found:
            found.append(p)
    return found


def _unwrap_estimator(obj):
    if isinstance(obj, dict):
        for key in ("model", "estimator", "pipeline", "clf"):
            if hasattr(obj.get(key), "predict"):
                return obj[key]
    return obj


@st.cache_resource
def load_model(base_dir: Path):
    candidates = find_model_candidates(base_dir)
    errors = []

    for path in candidates:
        try:
            with path.open("rb") as f:
                raw = pickle.load(f)
        except Exception as p_err:
            try:
                raw = joblib.load(path)
            except Exception as j_err:
                errors.append(f"{path.name}: pickle={p_err} | joblib={j_err}")
                continue

        estimator = _unwrap_estimator(raw)
        if hasattr(estimator, "predict"):
            return estimator, path, None

    repo_files = sorted(
        str(p.relative_to(base_dir))
        for p in base_dir.rglob("*")
        if p.is_file() and ".git" not in p.parts
    )
    msg = "\n".join(errors) if errors else "No compatible `.pkl` model found."
    return None, None, f"{msg}\n\nFiles in {base_dir}: {repo_files[:30]}"


def normalize_label(val) -> str:
    return str(val).strip().lower()


st.markdown(
    """
    <div class="hero-card">
        <h1 style="margin:0; font-size:2.15rem;">🏦 Loan Approval Predictor</h1>
        <p style="margin:0.35rem 0 0; color:#cbd5e1;">
            Decision Tree classifier (<code>decisionl.pkl</code>) with live confidence scoring & visual effects.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

model, model_path, err = load_model(APP_DIR)
if err or model is None:
    st.error("Missing or unreadable `decisionl.pkl` model file.")
    st.code(err)
    st.info("Place `decisionl.pkl` in the same GitHub folder as `app.py`, commit it, and reboot the app.")
    st.stop()

st.caption(f"Loaded model: `{model_path.relative_to(APP_DIR)}`")

# Sidebar inputs
st.sidebar.header("Applicant Profile")
no_of_dependents = st.sidebar.slider("Dependents", min_value=0, max_value=10, value=1)
education_label = st.sidebar.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed_label = st.sidebar.selectbox("Self Employed", ["No", "Yes"])

# Verify these match your training encoder if your notebook used opposite labels.
education_val = 1 if education_label == "Graduate" else 0
self_employed_val = 1 if self_employed_label == "Yes" else 0

st.sidebar.header("Income & Loan")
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

effect_mode = st.sidebar.selectbox("Effects Mode", ["Balloons + Toast", "Toast Only", "Silent"])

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
lti = (loan_amount / income_annum) if income_annum > 0 else np.inf

k1, k2, k3, k4 = st.columns(4)
k1.metric("Annual Income", f"{income_annum:,.0f}")
k2.metric("Loan Amount", f"{loan_amount:,.0f}")
k3.metric("Total Assets", f"{total_assets:,.0f}")
k4.metric("Loan / Income", "∞" if np.isinf(lti) else f"{lti:.2f}x")

left, right = st.columns([1.15, 1], gap="large")

with left:
    st.subheader("Input Feature Vector")
    st.dataframe(X, use_container_width=True, hide_index=True)
    replay_effect = st.button("✨ Replay Prediction Effect", use_container_width=True)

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

        st.progress(min(max(approve_prob, 0.0), 1.0), text=f"Approved: {approve_prob * 100:.1f}%")
        st.progress(min(max(reject_prob, 0.0), 1.0), text=f"Rejected: {reject_prob * 100:.1f}%")

        state_sig = f"{badge}_{round(confidence, 3)}"
        prev_sig = st.session_state.get("prev_verdict_sig")
        should_play = replay_effect or (prev_sig is not None and prev_sig != state_sig)
        st.session_state["prev_verdict_sig"] = state_sig

        if should_play and effect_mode != "Silent":
            if is_approved:
                if effect_mode == "Balloons + Toast":
                    st.balloons()
                st.toast(f"Approved ({confidence * 100:.1f}% confidence)", icon="🎉")
            else:
                st.toast(f"Rejected ({confidence * 100:.1f}% confidence)", icon="⚠️")

    except Exception as e:
        st.error(f"Prediction failed: {e}")

if hasattr(model, "feature_importances_"):
    with st.expander("🌲 Feature Importances"):
        imp_df = (
            pd.DataFrame({"Feature": expected_cols, "Importance": model.feature_importances_})
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )
        st.bar_chart(imp_df.set_index("Feature"))
