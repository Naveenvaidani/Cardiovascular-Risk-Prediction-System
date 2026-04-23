import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from cardio import build_single_row_from_values


st.set_page_config(page_title="Cardio Disease Predictor", page_icon="❤", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
    --ink: #0f1d2e;
    --muted: #5c6a79;
    --panel: #ffffff;
    --line: #d5e1f1;
    --aqua: #0ca7a0;
    --indigo: #2f66ff;
    --danger: #c73739;
    --safe: #118b57;
    --glass: rgba(255, 255, 255, 0.82);
}

html, body, [class*="css"] {
    font-family: 'Space Grotesk', 'Segoe UI', sans-serif;
}

.stApp {
    color: var(--ink);
    background:
        radial-gradient(1000px circle at 8% -10%, #c8f2eb 0, transparent 45%),
        radial-gradient(760px circle at 100% 10%, #dae4ff 0, transparent 45%),
        linear-gradient(145deg, #f3f8ff 0%, #eaf3ff 55%, #edf8f6 100%);
}

[data-testid="stHeader"] { background: transparent; }

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.94), rgba(247, 252, 255, 0.92));
    border: 1px solid var(--line);
    border-radius: 24px;
    padding: 24px;
    box-shadow: 0 20px 40px rgba(20, 40, 80, 0.12);
    margin-bottom: 16px;
}

.hero-title {
    margin: 0;
    font-size: clamp(1.45rem, 2.3vw, 2.4rem);
    letter-spacing: -0.02em;
    color: #102340;
}

.hero-sub {
    margin: 8px 0 0;
    color: var(--muted);
    font-size: 0.98rem;
}

.hero-tags {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 14px;
}

.hero-tag {
    border: 1px solid #d8e4f5;
    border-radius: 999px;
    padding: 5px 10px;
    font-size: 0.77rem;
    color: #304865;
    background: rgba(255, 255, 255, 0.76);
}

.metric-card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 13px 14px;
    box-shadow: 0 8px 20px rgba(20, 40, 80, 0.08);
}

.metric-label {
    color: var(--muted);
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

.metric-value {
    margin-top: 4px;
    font-size: 1.03rem;
    font-weight: 700;
}

.section-title {
    margin: 12px 0 6px;
    font-weight: 700;
    font-size: 1.04rem;
    color: #1b3358;
}

.result-panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 14px 16px;
    box-shadow: 0 16px 30px rgba(20, 40, 80, 0.10);
    margin-bottom: 10px;
}

.status-pill {
    display: inline-block;
    padding: 6px 11px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 800;
    margin-bottom: 8px;
    color: #fff;
}

.status-high { background: var(--danger); }
.status-low { background: var(--safe); }

.mono { font-family: 'JetBrains Mono', Consolas, monospace; }

div[data-testid="stTextInput"] > label,
div[data-testid="stSelectbox"] > label {
    font-weight: 700;
    color: #233653;
}

div[data-baseweb="input"] input,
div[data-baseweb="select"] {
    background: #ffffff;
    border-radius: 12px;
}

.stButton > button {
    width: 100%;
    border-radius: 12px;
    border: none;
    font-weight: 800;
    color: #fff;
    background: linear-gradient(180deg, var(--indigo), #234ec7);
    padding: 0.72rem 1rem;
    box-shadow: 0 12px 20px rgba(47, 102, 255, 0.28);
}

.stButton > button:hover { filter: brightness(1.03); }

.stDownloadButton > button { border-radius: 10px; }

.mini-kpi {
    border: 1px solid #d8e4f5;
    border-radius: 12px;
    padding: 9px 11px;
    background: #f9fcff;
    margin-bottom: 8px;
}

.mini-kpi-label {
    font-size: 0.75rem;
    color: #5a6d86;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.mini-kpi-value {
    font-size: 1rem;
    font-weight: 700;
    color: #1d3558;
    margin-top: 2px;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
    <h1 class="hero-title">Cardio Detection Engine Control Deck</h1>
    <p class="hero-sub">Real-time cardiovascular risk inference with confidence telemetry and operator-focused workflows.</p>
    <div class="hero-tags">
      <span class="hero-tag">Engine: 3-Model + AutoGluon Final Decision</span>
      <span class="hero-tag">Input Mode: Structured Clinical Signals</span>
      <span class="hero-tag">Output: Explainable Risk Metrics</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "outputs" / "best_model.pkl"
DEFAULT_METRICS_PATH = BASE_DIR / "outputs" / "metrics.csv"


@st.cache_resource(show_spinner=False)
def load_model_bundle(model_path: Path) -> dict[str, Any]:
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_metrics_table(metrics_path: Path) -> pd.DataFrame:
    if not metrics_path.exists():
        return pd.DataFrame(columns=["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"])
    return pd.read_csv(metrics_path)


@st.cache_data(show_spinner=False)
def get_preset_profiles(model_path_str: str) -> tuple[dict[str, Any], dict[str, Any]]:
    model_bundle = load_model_bundle(Path(model_path_str))
    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]

    high_values = {
        "age_years": 62,
        "height": 165,
        "weight": 90,
        "ap_hi": 170,
        "ap_lo": 102,
        "cholesterol": 3,
        "gluc": 3,
        "smoke": 1,
        "alco": 1,
        "active": 0,
    }
    low_values = {
        "age_years": 32,
        "height": 185,
        "weight": 58,
        "ap_hi": 128,
        "ap_lo": 55,
        "cholesterol": 1,
        "gluc": 1,
        "smoke": 0,
        "alco": 0,
        "active": 1,
    }

    try:
        high_score = score_profile(model, feature_columns, high_values)
        low_score = score_profile(model, feature_columns, low_values)
        if high_score >= low_score:
            return high_values, low_values
        return low_values, high_values
    except Exception:
        return high_values, low_values


def build_compatible_row(values: dict[str, Any], selected_feature_columns: list[str]) -> pd.DataFrame:
    row = build_single_row_from_values(**values)

    if "age" in selected_feature_columns and "age" not in row.columns:
        row["age"] = (row["age_years"] * 365.0).round().astype(int)
    if "gender" in selected_feature_columns and "gender" not in row.columns:
        row["gender"] = 1

    for col in selected_feature_columns:
        if col not in row.columns:
            row[col] = 0

    return row


def score_profile(model, feature_columns, values: dict[str, Any]) -> float:
    row = build_compatible_row(values, feature_columns)
    return float(model.predict_proba(row[feature_columns])[:, 1][0])


def parse_float_input(label: str, value: str, min_value: float, max_value: float) -> float:
    if value.strip() == "":
        raise ValueError(f"{label} is required.")
    parsed = float(value)
    if parsed < min_value or parsed > max_value:
        raise ValueError(f"{label} must be between {min_value} and {max_value}.")
    return parsed


def render_half_circle_risk_meter(probability: float) -> str:
        pct = max(0.0, min(1.0, float(probability)))
        meter_id = int(round(pct * 1000))
        color = "#c73739" if pct >= 0.5 else "#118b57"
        return f"""
<div style="max-width: 320px; margin: 4px auto 12px; text-align: center;">
    <svg viewBox="0 0 220 130" width="100%" role="img" aria-label="Risk meter">
        <path d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="#dde7f5" stroke-width="16" stroke-linecap="round"/>
        <path id="riskArc{meter_id}" d="M 20 110 A 90 90 0 0 1 200 110" fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round" pathLength="100" stroke-dasharray="{pct * 100:.1f} 100"/>
        <text x="110" y="84" text-anchor="middle" font-size="28" font-weight="700" fill="#1d3558">{pct * 100:.1f}%</text>
        <text x="110" y="106" text-anchor="middle" font-size="11" fill="#5c6a79">CVD risk</text>
    </svg>
    <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#5c6a79; margin-top:-2px;">
        <span>Low</span><span>Medium</span><span>High</span>
    </div>
</div>
"""


if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None
if "report_data" not in st.session_state:
    st.session_state.report_data = None
if "row_data" not in st.session_state:
    st.session_state.row_data = None

default_inputs = {
    "age_years_raw": "54",
    "height_raw": "168",
    "weight_raw": "79",
    "ap_hi_raw": "145",
    "ap_lo_raw": "92",
    "cholesterol": 2,
    "gluc": 1,
    "smoke": 0,
    "alco": 0,
    "active": 1,
}
for key, value in default_inputs.items():
    if key not in st.session_state:
        st.session_state[key] = value


col_model, col_dummy = st.columns([3, 1])
with col_model:
    model_path = DEFAULT_MODEL_PATH
    if not model_path.exists():
        st.error(f"Model file not found: {model_path}")
        st.stop()

try:
    model_bundle = load_model_bundle(model_path)
except Exception as exc:
    st.error(f"Failed to load model '{model_path.name}': {exc}")
    st.stop()

model = model_bundle["model"]
feature_columns = model_bundle["feature_columns"]
model_name = model_bundle.get("model_name", "Unknown")
PRESET_HIGH, PRESET_LOW = get_preset_profiles(str(model_path))


def apply_high_risk_preset() -> None:
    st.session_state.age_years_raw = str(PRESET_HIGH["age_years"])
    st.session_state.height_raw = str(PRESET_HIGH["height"])
    st.session_state.weight_raw = str(PRESET_HIGH["weight"])
    st.session_state.ap_hi_raw = str(PRESET_HIGH["ap_hi"])
    st.session_state.ap_lo_raw = str(PRESET_HIGH["ap_lo"])
    st.session_state.cholesterol = int(PRESET_HIGH["cholesterol"])
    st.session_state.gluc = int(PRESET_HIGH["gluc"])
    st.session_state.smoke = int(PRESET_HIGH["smoke"])
    st.session_state.alco = int(PRESET_HIGH["alco"])
    st.session_state.active = int(PRESET_HIGH["active"])
    st.session_state.prediction_result = None
    st.session_state.report_data = None
    st.session_state.row_data = None


def apply_low_risk_preset() -> None:
    st.session_state.age_years_raw = str(PRESET_LOW["age_years"])
    st.session_state.height_raw = str(PRESET_LOW["height"])
    st.session_state.weight_raw = str(PRESET_LOW["weight"])
    st.session_state.ap_hi_raw = str(PRESET_LOW["ap_hi"])
    st.session_state.ap_lo_raw = str(PRESET_LOW["ap_lo"])
    st.session_state.cholesterol = int(PRESET_LOW["cholesterol"])
    st.session_state.gluc = int(PRESET_LOW["gluc"])
    st.session_state.smoke = int(PRESET_LOW["smoke"])
    st.session_state.alco = int(PRESET_LOW["alco"])
    st.session_state.active = int(PRESET_LOW["active"])
    st.session_state.prediction_result = None
    st.session_state.report_data = None
    st.session_state.row_data = None


left, mid, right = st.columns(3)
with left:
    st.markdown(
        f"""
<div class="metric-card">
    <div class="metric-label">API Health</div>
    <div class="metric-value">Online</div>
</div>
""",
        unsafe_allow_html=True,
    )
with mid:
    st.markdown(
        f"""
<div class="metric-card">
    <div class="metric-label">Active Model</div>
    <div class="metric-value">{model_name}</div>
</div>
""",
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        f"""
<div class="metric-card">
    <div class="metric-label">Inference Mode</div>
    <div class="metric-value">3-Model + AutoGluon Final Decision</div>
</div>
""",
        unsafe_allow_html=True,
    )

metrics_df = load_metrics_table(DEFAULT_METRICS_PATH)

st.markdown("<div class='section-title'>Patient Input Console</div>", unsafe_allow_html=True)

input_col, output_col = st.columns([1, 1])

with input_col:
    input_left, input_right = st.columns(2)
    with input_left:
        age_years_raw = st.text_input("Age (years)", key="age_years_raw")
        weight_raw = st.text_input("Weight (kg)", key="weight_raw")
        ap_lo_raw = st.text_input("Diastolic BP (ap_lo)", key="ap_lo_raw")
        gluc = st.selectbox("Glucose", options=[1, 2, 3], key="gluc", format_func=lambda x: f"{x} Normal" if x == 1 else (f"{x} Above normal" if x == 2 else f"{x} Well above normal"))
        alcohol_choice = st.selectbox("Alcohol", options=[0, 1], key="alco", format_func=lambda x: "No" if x == 0 else "Yes")
    with input_right:
        height_raw = st.text_input("Height (cm)", key="height_raw")
        ap_hi_raw = st.text_input("Systolic BP (ap_hi)", key="ap_hi_raw")
        cholesterol = st.selectbox("Cholesterol", options=[1, 2, 3], key="cholesterol", format_func=lambda x: f"{x} Normal" if x == 1 else (f"{x} Above normal" if x == 2 else f"{x} Well above normal"))
        smoke = st.selectbox("Smoker", options=[0, 1], key="smoke", format_func=lambda x: "No" if x == 0 else "Yes")
        active = st.selectbox("Physically active", options=[0, 1], key="active", format_func=lambda x: "No" if x == 0 else "Yes")

    preview_left, preview_mid, preview_right = st.columns(3)
    preview_bmi = "-"
    preview_bp = "-"
    preview_lifestyle = "-"
    try:
        if height_raw.strip() and weight_raw.strip():
            h_m = float(height_raw) / 100.0
            if h_m > 0:
                preview_bmi = f"{(float(weight_raw) / (h_m * h_m)):.1f}"
    except ValueError:
        preview_bmi = "-"
    try:
        if ap_hi_raw.strip() and ap_lo_raw.strip():
            preview_bp = f"{float(ap_hi_raw) - float(ap_lo_raw):.0f}"
    except ValueError:
        preview_bp = "-"
    if smoke is not None and alcohol_choice is not None and active is not None:
        lifestyle_score = int(smoke) + int(alcohol_choice) + (0 if int(active) == 1 else 1)
        preview_lifestyle = f"{lifestyle_score}/3"

    with preview_left:
        st.markdown(f"""
<div class="mini-kpi"><div class="mini-kpi-label">Live BMI</div><div class="mini-kpi-value">{preview_bmi}</div></div>
""", unsafe_allow_html=True)
    with preview_mid:
        st.markdown(f"""
<div class="mini-kpi"><div class="mini-kpi-label">Pulse Pressure</div><div class="mini-kpi-value">{preview_bp}</div></div>
""", unsafe_allow_html=True)
    with preview_right:
        st.markdown(f"""
<div class="mini-kpi"><div class="mini-kpi-label">Lifestyle Risk Index</div><div class="mini-kpi-value">{preview_lifestyle}</div></div>
""", unsafe_allow_html=True)

    action_run_col, action_high_col, action_low_col = st.columns([1, 1, 1])
    with action_run_col:
        run_prediction = st.button("Run risk inference", type="primary", width="stretch")
    with action_high_col:
        st.button("High risk details", width="stretch", on_click=apply_high_risk_preset)
    with action_low_col:
        st.button("Low risk details", width="stretch", on_click=apply_low_risk_preset)

with output_col:
    st.markdown("<div class='section-title'>Inference Output</div>", unsafe_allow_html=True)
    st.caption("Prediction uses the currently saved trained model artifact.")
    if st.session_state.prediction_result is None:
        live_bmi = "-"
        pulse_pressure = "-"
        bp_flag = "Awaiting values"
        try:
            if height_raw.strip() and weight_raw.strip():
                h_m = float(height_raw) / 100.0
                if h_m > 0:
                    live_bmi = f"{(float(weight_raw) / (h_m * h_m)):.1f}"
        except ValueError:
            live_bmi = "-"

        try:
            if ap_hi_raw.strip() and ap_lo_raw.strip():
                sys_bp = float(ap_hi_raw)
                dia_bp = float(ap_lo_raw)
                pulse_pressure = f"{(sys_bp - dia_bp):.0f}"
                bp_flag = "Elevated" if sys_bp >= 140 or dia_bp >= 90 else "Normal"
        except ValueError:
            pulse_pressure = "-"
            bp_flag = "Awaiting values"

        st.markdown(
            f"""
<div class="result-panel">
<span class="status-pill status-low">Awaiting Inference</span>
<div><strong>Current BMI:</strong> {live_bmi}</div>
<div><strong>Pulse Pressure:</strong> {pulse_pressure}</div>
<div><strong>BP Signal:</strong> {bp_flag}</div>
</div>
""",
            unsafe_allow_html=True,
        )

if run_prediction:
    try:
        age_years = parse_float_input("Age (years)", age_years_raw, 18.0, 120.0)
        height = parse_float_input("Height (cm)", height_raw, 100.0, 230.0)
        weight = parse_float_input("Weight (kg)", weight_raw, 30.0, 200.0)
        ap_hi = parse_float_input("Systolic BP (ap_hi)", ap_hi_raw, 70.0, 250.0)
        ap_lo = parse_float_input("Diastolic BP (ap_lo)", ap_lo_raw, 40.0, 170.0)
        cholesterol = int(cholesterol)
        gluc = int(gluc)
        smoke = int(smoke)
        alco = int(alcohol_choice)
        active = int(active)
        if ap_lo > ap_hi:
            raise ValueError("Diastolic BP cannot be greater than systolic BP.")
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    input_values = {
        "age_years": age_years,
        "height": height,
        "weight": weight,
        "ap_hi": ap_hi,
        "ap_lo": ap_lo,
        "cholesterol": cholesterol,
        "gluc": gluc,
        "smoke": smoke,
        "alco": alco,
        "active": active,
    }

    row = build_compatible_row(input_values, feature_columns)
    X = row[feature_columns]
    proba = float(model.predict_proba(X)[:, 1][0])
    pred = int(proba >= 0.5)

    report_data = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_name": model_name,
        "predicted_class": pred,
        "predicted_label": "High CVD risk" if pred == 1 else "Low CVD risk",
        "risk_probability": round(proba, 6),
        "confidence_margin": round(abs(proba - 0.5), 6),
        "input": input_values,
        "computed_features": row.to_dict(orient="records")[0],
    }

    st.session_state.prediction_result = {"pred": pred, "proba": proba}
    st.session_state.report_data = report_data
    st.session_state.row_data = row

if st.session_state.prediction_result is not None and st.session_state.report_data is not None:
    pred = st.session_state.prediction_result["pred"]
    proba = st.session_state.prediction_result["proba"]
    report_data = st.session_state.report_data

    status_class = "status-high" if pred == 1 else "status-low"
    status_text = "High CVD Risk" if pred == 1 else "Low CVD Risk"

    output_lines_html = (
        f"<div><strong>Predicted Class:</strong> {status_text} (Class {pred})</div>"
        f"<div><strong>Risk Probability:</strong> {proba:.2%}</div>"
        f"<div><strong>Confidence Margin:</strong> {abs(proba - 0.5):.2%}</div>"
    )

    st.markdown(
        (
            f"<div class=\"result-panel\">"
            f"<span class=\"status-pill {status_class}\">{status_text}</span>"
            f"{render_half_circle_risk_meter(proba)}"
            f"{output_lines_html}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    with st.expander("Computed clinical features"):
        st.dataframe(st.session_state.row_data, width="stretch")

    txt_report = "\n".join(
        [
            "Cardio Prediction Report",
            f"Timestamp: {report_data['timestamp']}",
            f"Model: {report_data['model_name']}",
            f"Predicted Class: {report_data['predicted_label']} (Class {report_data['predicted_class']})",
            f"Predicted Label: {report_data['predicted_label']}",
            f"Risk Probability: {report_data['risk_probability']:.2%} ({report_data['risk_probability']:.6f})",
            f"Confidence Margin: {report_data['confidence_margin']:.2%} ({report_data['confidence_margin']:.6f})",
            "",
            "Input Values:",
            json.dumps(report_data["input"], indent=2),
            "",
            "Computed Features:",
            json.dumps(report_data["computed_features"], indent=2),
        ]
    )

    st.markdown("<div class='section-title'>Export Evidence Pack</div>", unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download TXT Report",
            data=txt_report,
            file_name="cardio_prediction_report.txt",
            mime="text/plain",
            width="stretch",
        )
    with d2:
        st.download_button(
            label="Download JSON Report",
            data=json.dumps(report_data, indent=2),
            file_name="cardio_prediction_report.json",
            mime="application/json",
            width="stretch",
        )

st.markdown("<div class='section-title'>Analytics Dashboard</div>", unsafe_allow_html=True)
dashboard_tabs = st.tabs(["Model Metrics", "Risk Analysis", "Feature Profile"])

with dashboard_tabs[0]:
    if metrics_df.empty:
        st.info("No metrics file was found yet. Train the model to populate the dashboard.")
    else:
        metric_view = metrics_df.set_index("Model")[["ROC_AUC", "F1", "Accuracy"]]
        metric_left, metric_right = st.columns([2, 1])
        with metric_left:
            st.bar_chart(metric_view)
            precision_recall_view = metrics_df.set_index("Model")[["Precision", "Recall"]]
            st.line_chart(precision_recall_view)
        with metric_right:
            top_row = metrics_df.sort_values("ROC_AUC", ascending=False).iloc[0]
            st.markdown(
                f"""
<div class="mini-kpi"><div class="mini-kpi-label">Best Model</div><div class="mini-kpi-value">{top_row['Model']}</div></div>
<div class="mini-kpi"><div class="mini-kpi-label">Best ROC-AUC</div><div class="mini-kpi-value">{top_row['ROC_AUC']:.4f}</div></div>
<div class="mini-kpi"><div class="mini-kpi-label">Best F1</div><div class="mini-kpi-value">{top_row['F1']:.4f}</div></div>
""",
                unsafe_allow_html=True,
            )
        st.dataframe(metrics_df, width="stretch", hide_index=True)

with dashboard_tabs[1]:
    if st.session_state.prediction_result is None or st.session_state.report_data is None:
        st.info("Run a prediction to populate the risk analysis charts.")
    else:
        report_data = st.session_state.report_data
        input_payload = report_data["input"]
        bmi_value = (input_payload["weight"] / ((input_payload["height"] / 100.0) ** 2))
        pulse_pressure_value = input_payload["ap_hi"] - input_payload["ap_lo"]
        risk_frame = pd.DataFrame(
            {
                "Metric": ["Risk probability", "Confidence margin", "BMI", "Pulse pressure"],
                "Value": [
                    report_data["risk_probability"] * 100.0,
                    report_data["confidence_margin"] * 100.0,
                    bmi_value,
                    pulse_pressure_value,
                ],
            }
        ).set_index("Metric")
        risk_left, risk_right = st.columns([2, 1])
        with risk_left:
            st.bar_chart(risk_frame)
            normalized_risk_frame = pd.DataFrame(
                {
                    "Indicator": ["BMI ratio", "Systolic ratio", "Diastolic ratio", "Pulse pressure ratio"],
                    "Score": [
                        min(1.5, bmi_value / 25.0),
                        min(1.5, input_payload["ap_hi"] / 120.0),
                        min(1.5, input_payload["ap_lo"] / 80.0),
                        min(1.5, pulse_pressure_value / 50.0),
                    ],
                }
            ).set_index("Indicator")
            st.area_chart(normalized_risk_frame)
        with risk_right:
            status = "High CVD Risk" if report_data["predicted_class"] == 1 else "Low CVD Risk"
            st.markdown(
                f"""
<div class="mini-kpi"><div class="mini-kpi-label">Prediction</div><div class="mini-kpi-value">{status}</div></div>
<div class="mini-kpi"><div class="mini-kpi-label">Risk Probability</div><div class="mini-kpi-value">{report_data['risk_probability']:.2%}</div></div>
<div class="mini-kpi"><div class="mini-kpi-label">Confidence Margin</div><div class="mini-kpi-value">{report_data['confidence_margin']:.2%}</div></div>
""",
                unsafe_allow_html=True,
            )
            insights: list[str] = []
            if bmi_value >= 30:
                insights.append("BMI is in obese range (>= 30).")
            elif bmi_value >= 25:
                insights.append("BMI is in overweight range (25-29.9).")
            else:
                insights.append("BMI is in normal range (< 25).")

            if input_payload["ap_hi"] >= 140 or input_payload["ap_lo"] >= 90:
                insights.append("Blood pressure is elevated for cardiovascular risk.")
            else:
                insights.append("Blood pressure is in non-hypertensive range.")

            if input_payload["cholesterol"] >= 2 or input_payload["gluc"] >= 2:
                insights.append("Metabolic markers (cholesterol/glucose) are above normal.")
            else:
                insights.append("Metabolic markers are in normal category.")

            st.markdown("### Quick Analysis")
            for item in insights:
                st.write(f"- {item}")
        st.dataframe(pd.DataFrame([input_payload]), width="stretch", hide_index=True)

with dashboard_tabs[2]:
    if st.session_state.row_data is None:
        st.info("Run a prediction to see the feature profile.")
    else:
        feature_row = st.session_state.row_data.iloc[0].to_dict()
        feature_df = pd.DataFrame({"Feature": list(feature_row.keys()), "Value": list(feature_row.values())})
        feature_df["Absolute"] = feature_df["Value"].abs()
        top_features = feature_df.sort_values("Absolute", ascending=False).head(10).set_index("Feature")
        feature_left, feature_right = st.columns([2, 1])
        with feature_left:
            st.bar_chart(top_features[["Value"]])
            st.line_chart(top_features[["Absolute"]])
        with feature_right:
            st.dataframe(top_features[["Value"]], width="stretch")
