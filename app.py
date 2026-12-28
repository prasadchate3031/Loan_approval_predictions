from pathlib import Path
import joblib
import numpy as np
import sklearn
import streamlit as st

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="centered")
st.title("🏦 Loan Approval Predictor")
st.caption("Interactive Decision Tree UI with live confidence & prediction effects.")

MODEL_PATH = Path(__file__).resolve().parent / "decision.pkl"


@st.cache_resource(show_spinner="Loading decision tree model...")
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing model file at {path}")
    # Guard against accidental Git LFS pointer files
    if path.stat().st_size < 512:
        header = path.read_text(errors="ignore")
        if "git-lfs" in header:
            raise RuntimeError(
                "decision.pkl looks like a Git LFS pointer file, not a trained model."
            )
    return joblib.load(path)


try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error("Model could not be loaded.")
    st.code(
        f"Path: {MODEL_PATH}\n"
        f"Runtime scikit-learn: {sklearn.__version__}\n"
        f"Error: {type(exc).__name__}: {exc}",
        language="text",
    )
    st.info(
        "Fix: Set `scikit-learn==<training_version>` in `requirements.txt` to match "
        "the version that created `decision.pkl`, or re-save `decision.pkl` in this "
        "environment, then reboot the app."
    )
    st.stop()

# --- Replace these inputs with the exact features your model expects ---
st.subheader("Applicant Inputs")
income = st.number_input("Annual Income", min_value=0.0, value=60000.0, step=1000.0)
credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=700)
loan_amount = st.number_input("Loan Amount", min_value=0.0, value=15000.0, step=500.0)

features = np.array([[income, credit_score, loan_amount]], dtype=float)

if st.button("Predict Approval", type="primary"):
    try:
        pred = model.predict(features)[0]
        st.success(f"Prediction: {pred}")
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            st.write("Confidence:", {str(c): round(float(p), 4) for c, p in zip(model.classes_, probs)})
    except Exception as exc:
        st.error(f"Prediction failed (check feature count/order): {exc}")
