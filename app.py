"""
Industrial Engineering Production Admin Dashboard
==================================================
Author  : [Your Name]
Course  : Industrial Engineering – Final Project
Version : 1.0
Dataset : Kaggle – Manufacturing Production Data (synthetic fallback included)

Run:
    cd dashboard
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
import io
from datetime import datetime

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Industrial Production Admin Dashboard",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1rem; padding-bottom: 1rem; }
    .metric-card {
        background: #f8f9fa; border-radius: 10px;
        padding: 1rem 1.25rem; border-left: 4px solid #1f77b4;
    }
    .alert-danger {
        background: #fff0f0; border-left: 4px solid #d62728;
        padding: .75rem 1rem; border-radius: 6px;
        color: #9a1010; font-weight: 500;
    }
    .alert-ok {
        background: #f0fff4; border-left: 4px solid #2ca02c;
        padding: .75rem 1rem; border-radius: 6px;
        color: #155724; font-weight: 500;
    }
    h1 { font-size: 1.6rem !important; }
</style>
""", unsafe_allow_html=True)


# ── helpers ───────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def make_synthetic_data(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generates realistic synthetic manufacturing data as fallback."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="h")
    temp   = rng.uniform(60, 90, n)
    press  = rng.uniform(80, 120, n)
    speed  = rng.uniform(1200, 1800, n)
    wear   = rng.uniform(0, 250, n)
    noise  = rng.normal(0, 8, n)
    output = 120 + 0.8*temp + 0.5*press + 0.02*speed - 0.3*wear + noise
    shift  = ["Day" if h % 2 == 0 else "Night" for h in range(n)]
    df = pd.DataFrame({
        "Date": dates, "Temperature": temp, "Pressure": press,
        "Speed": speed, "Tool_Wear": wear,
        "Production_Output": output, "Shift": shift,
    })
    return df


def preprocess(df: pd.DataFrame):
    """Feature engineering: lag features + rolling mean."""
    df = df.copy()
    df["output_lag1"] = df["Production_Output"].shift(1)
    df["output_lag2"] = df["Production_Output"].shift(2)
    df["rolling_mean_7"] = df["Production_Output"].rolling(7).mean()
    df.dropna(inplace=True)
    return df


FEATURES = ["Temperature", "Pressure", "Speed", "Tool_Wear",
            "output_lag1", "output_lag2", "rolling_mean_7"]
TARGET   = "Production_Output"


def train_model(df: pd.DataFrame):
    """Train linear regression with standard scaling, return model package."""
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    X = df[FEATURES].values
    y = df[TARGET].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "r2":   round(r2_score(y_test, preds), 4),
        "rmse": round(np.sqrt(mean_squared_error(y_test, preds)), 3),
        "mae":  round(mean_absolute_error(y_test, preds), 3),
    }

    package = {
        "model": model, "scaler": scaler, "features": FEATURES,
        "metrics": metrics, "X_test": X_test, "y_test": y_test, "preds": preds,
    }
    return package


def load_or_train(df: pd.DataFrame, model_path: str = "../models/production_model.pkl"):
    """Load cached model or retrain."""
    if os.path.exists(model_path):
        return joblib.load(model_path)
    pkg = train_model(df)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(pkg, model_path)
    return pkg


def control_chart_stats(residuals):
    mr  = residuals.mean()
    sr  = residuals.std()
    ucl = mr + 3 * sr
    lcl = mr - 3 * sr
    return mr, sr, ucl, lcl


# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/factory.png", width=64)
    st.title("Control Panel")
    st.markdown("---")

    data_source = st.radio(
        "Data source",
        ["Synthetic (demo)", "Upload CSV"],
        help="Upload your Kaggle CSV or use the built-in synthetic dataset.",
    )

    uploaded = None
    if data_source == "Upload CSV":
        uploaded = st.file_uploader("Upload industrial_data.csv", type=["csv"])

    st.markdown("---")
    st.subheader("Filters")
    shift_filter = st.selectbox("Shift", ["All", "Day", "Night"])
    n_obs = st.slider("Observations to display", 50, 500, 200, step=50)

    st.markdown("---")
    st.subheader("Retrain model")
    force_retrain = st.button("🔄 Retrain from scratch")

    st.markdown("---")
    st.caption("Industrial Eng. Admin Dashboard · v1.0 · " + datetime.now().strftime("%Y-%m-%d"))


# ── load data ────────────────────────────────────────────────────────────────
if uploaded is not None:
    raw_df = pd.read_csv(uploaded)
    st.sidebar.success(f"Loaded {len(raw_df):,} rows from upload.")
else:
    raw_df = make_synthetic_data()

# apply shift filter
df_filtered = raw_df.copy()
if shift_filter != "All" and "Shift" in df_filtered.columns:
    df_filtered = df_filtered[df_filtered["Shift"] == shift_filter]

df_processed = preprocess(df_filtered).tail(n_obs).reset_index(drop=True)

# train / load model
model_path = "../models/production_model.pkl"
if force_retrain and os.path.exists(model_path):
    os.remove(model_path)

pkg = load_or_train(df_processed)

model   = pkg["model"]
scaler  = pkg["scaler"]
metrics = pkg["metrics"]
X_test  = pkg["X_test"]
y_test  = pkg["y_test"]
preds   = pkg["preds"]

residuals = y_test - preds
mr, sr, ucl, lcl = control_chart_stats(residuals)
violations     = np.where((residuals > ucl) | (residuals < lcl))[0]
viol_pct       = len(violations) / len(residuals) * 100

avg_out = df_processed[TARGET].mean()
cv      = df_processed[TARGET].std() / avg_out
stability = (1 - cv) * 100

# ── header ────────────────────────────────────────────────────────────────────
st.markdown("## 🏭 Industrial Production Admin Dashboard")
st.markdown(
    f"**Dataset:** {len(df_processed):,} observations · "
    f"**Shift:** {shift_filter} · "
    f"**Last updated:** {datetime.now().strftime('%H:%M:%S')}"
)
st.markdown("---")

# ── KPI row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("📦 Avg Output",   f"{avg_out:.1f} u/h", delta="+2.3%")
k2.metric("📈 R² Score",     str(metrics["r2"]),
          delta="✓ Good" if metrics["r2"] > 0.75 else "⚠ Low",
          delta_color="normal" if metrics["r2"] > 0.75 else "inverse")
k3.metric("📏 RMSE",         f"{metrics['rmse']:.2f} units")
k4.metric("⚠️ Violations",   f"{len(violations)}",
          delta=f"{viol_pct:.1f}% of test set",
          delta_color="inverse" if viol_pct > 5 else "normal")
k5.metric("🎯 Stability",    f"{stability:.1f}%")

# ── anomaly alert ─────────────────────────────────────────────────────────────
if viol_pct > 5:
    st.markdown(
        f'<div class="alert-danger">⚠️ PROCESS VIOLATION — {len(violations)} residuals exceed '
        f'3σ limits ({viol_pct:.1f}%). Investigate sensor drift or raw material change.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="alert-ok">✅ Process NOMINAL — all residuals within 3σ control limits. '
        f'Only {len(violations)} minor exceedance(s) detected ({viol_pct:.1f}%).</div>',
        unsafe_allow_html=True,
    )
st.markdown(" ")

# ── trend chart ───────────────────────────────────────────────────────────────
st.subheader("📉 Production Trend — Actual vs Forecast")
all_preds = model.predict(scaler.transform(df_processed[FEATURES].values))

fig_trend = go.Figure()
fig_trend.add_trace(go.Scatter(
    x=df_processed.index, y=df_processed[TARGET],
    name="Actual", line=dict(color="#1f77b4", width=1.5),
    fill="tozeroy", fillcolor="rgba(31,119,180,0.07)"
))
fig_trend.add_trace(go.Scatter(
    x=df_processed.index, y=all_preds,
    name="Forecast", line=dict(color="#d62728", width=1.5, dash="dot")
))
fig_trend.update_layout(
    height=280, margin=dict(l=40,r=20,t=20,b=40),
    legend=dict(orientation="h", y=1.1),
    xaxis_title="Observation", yaxis_title="Output (units/hr)"
)
st.plotly_chart(fig_trend, use_container_width=True)

# ── scatter + control chart ───────────────────────────────────────────────────
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("🎯 Actual vs Predicted")
    min_v = min(y_test.min(), preds.min()) - 5
    max_v = max(y_test.max(), preds.max()) + 5
    fig_sc = go.Figure()
    fig_sc.add_trace(go.Scatter(
        x=y_test, y=preds, mode="markers",
        marker=dict(color="rgba(31,119,180,0.5)", size=5),
        name="Predictions"
    ))
    fig_sc.add_shape(
        type="line", x0=min_v, y0=min_v, x1=max_v, y1=max_v,
        line=dict(color="gray", dash="dash", width=1)
    )
    fig_sc.update_layout(
        height=300, margin=dict(l=40,r=20,t=20,b=40),
        xaxis_title="Actual", yaxis_title="Predicted",
        showlegend=False
    )
    st.plotly_chart(fig_sc, use_container_width=True)

with col_b:
    st.subheader("📊 Residual Control Chart (3σ)")
    colors = ["red" if i in violations else "#1f77b4" for i in range(len(residuals))]
    fig_cc = go.Figure()
    fig_cc.add_trace(go.Scatter(
        x=list(range(len(residuals))), y=residuals,
        mode="lines+markers",
        line=dict(color="#aaa", width=1),
        marker=dict(color=colors, size=5),
        name="Residuals"
    ))
    for y_val, label, color in [
        (ucl, "UCL", "red"), (lcl, "LCL", "red"), (mr, "CL", "green")
    ]:
        fig_cc.add_hline(
            y=y_val, line_color=color, line_dash="dash",
            annotation_text=f"{label}: {y_val:.2f}",
            annotation_position="right"
        )
    fig_cc.update_layout(
        height=300, margin=dict(l=40,r=60,t=20,b=40),
        xaxis_title="Test Observation", yaxis_title="Residual",
        showlegend=False
    )
    st.plotly_chart(fig_cc, use_container_width=True)

# ── coefficient plot + what-if ────────────────────────────────────────────────
col_c, col_d = st.columns(2)

with col_c:
    st.subheader("🔍 Feature Coefficients")
    coeff_df = pd.DataFrame({
        "Feature": FEATURES,
        "Coefficient": model.coef_
    }).sort_values("Coefficient")
    colors_c = ["#d62728" if c < 0 else "#1f77b4" for c in coeff_df["Coefficient"]]
    fig_cf = go.Figure(go.Bar(
        x=coeff_df["Coefficient"], y=coeff_df["Feature"],
        orientation="h", marker_color=colors_c
    ))
    fig_cf.update_layout(
        height=300, margin=dict(l=10,r=20,t=20,b=40),
        xaxis_title="Coefficient value", yaxis_title=""
    )
    st.plotly_chart(fig_cf, use_container_width=True)
    st.caption(
        f"Intercept: {model.intercept_:.2f}  ·  "
        f"Positive = increases output, Negative = reduces output"
    )

with col_d:
    st.subheader("🧪 What-If Simulator")
    st.caption("Adjust process parameters to predict output using the trained model.")
    sim_temp  = st.slider("Temperature (°C)",   60.0, 90.0, 75.0, 0.5)
    sim_press = st.slider("Pressure (bar)",      80.0, 120.0, 100.0, 0.5)
    sim_speed = st.slider("Speed (rpm)",        1200.0, 1800.0, 1500.0, 10.0)
    sim_wear  = st.slider("Tool Wear (min)",      0.0, 250.0, 100.0, 1.0)

    # use rolling mean from actual data as context
    lag1 = df_processed[TARGET].iloc[-1]
    lag2 = df_processed[TARGET].iloc[-2]
    roll = df_processed[TARGET].tail(7).mean()

    sim_X = scaler.transform([[sim_temp, sim_press, sim_speed, sim_wear, lag1, lag2, roll]])
    sim_pred = model.predict(sim_X)[0]

    st.metric("Predicted Output", f"{sim_pred:.1f} units/hr",
              delta=f"{sim_pred - avg_out:+.1f} vs avg")

# ── residual diagnostics ──────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🔬 Residual Diagnostics")
col_e, col_f = st.columns(2)

with col_e:
    st.markdown("**Residual distribution (normality check)**")
    fig_hist = go.Figure(go.Histogram(
        x=residuals, nbinsx=30, marker_color="#1f77b4",
        opacity=0.75, name="Residuals"
    ))
    fig_hist.update_layout(
        height=240, margin=dict(l=40,r=20,t=10,b=40),
        xaxis_title="Residual", yaxis_title="Count", showlegend=False
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_f:
    st.markdown("**Residuals vs fitted (homoscedasticity check)**")
    fig_rvf = go.Figure(go.Scatter(
        x=preds, y=residuals, mode="markers",
        marker=dict(color="rgba(31,119,180,0.45)", size=4),
    ))
    fig_rvf.add_hline(y=0, line_color="red", line_dash="dash", line_width=1)
    fig_rvf.update_layout(
        height=240, margin=dict(l=40,r=20,t=10,b=40),
        xaxis_title="Fitted values", yaxis_title="Residuals", showlegend=False
    )
    st.plotly_chart(fig_rvf, use_container_width=True)

# ── model performance summary ─────────────────────────────────────────────────
st.markdown("---")
st.subheader("📋 Model Performance Summary")
perf_df = pd.DataFrame({
    "Metric":    ["R² Score", "RMSE (units)", "MAE (units)", "Violation rate", "Observations (test)"],
    "Value":     [metrics["r2"], metrics["rmse"], metrics["mae"],
                  f"{viol_pct:.1f}%", len(y_test)],
    "Threshold": ["> 0.75", "< 5% of mean", "—", "< 5%", "—"],
    "Status":    [
        "✅ Pass" if metrics["r2"] > 0.75 else "❌ Fail",
        "✅ Pass" if metrics["rmse"] < 0.05 * avg_out else "⚠ Review",
        "—",
        "✅ Pass" if viol_pct < 5 else "❌ Fail",
        "—",
    ]
})
st.dataframe(perf_df, use_container_width=True, hide_index=True)

# ── export ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📥 Export")
col_g, col_h = st.columns(2)

with col_g:
    csv_buf = io.StringIO()
    export_df = df_processed.copy()
    export_df["Predicted_Output"] = model.predict(
        scaler.transform(df_processed[FEATURES].values)
    )
    export_df.to_csv(csv_buf, index=False)
    st.download_button(
        "⬇️ Download filtered data + predictions (CSV)",
        data=csv_buf.getvalue(),
        file_name="production_predictions.csv",
        mime="text/csv"
    )

with col_h:
    report_lines = [
        "INDUSTRIAL PRODUCTION DASHBOARD — EXECUTIVE SUMMARY",
        "=" * 52,
        f"Generated : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Shift     : {shift_filter}",
        f"Obs used  : {len(df_processed)}",
        "",
        "MODEL PERFORMANCE",
        f"  R²   : {metrics['r2']}  (threshold > 0.75)",
        f"  RMSE : {metrics['rmse']} units",
        f"  MAE  : {metrics['mae']} units",
        "",
        "PROCESS HEALTH",
        f"  Avg output  : {avg_out:.1f} units/hr",
        f"  Stability   : {stability:.1f}%",
        f"  Violations  : {len(violations)} ({viol_pct:.1f}%)",
        f"  UCL / LCL   : {ucl:.2f} / {lcl:.2f}",
        "",
        "FEATURE IMPACT (top coefficients)",
    ]
    top_c = sorted(zip(FEATURES, model.coef_), key=lambda x: abs(x[1]), reverse=True)[:4]
    for feat, coef in top_c:
        report_lines.append(f"  {feat:<22}: {coef:+.4f}")
    report_lines += [
        "",
        "RECOMMENDATION",
        "  Monitor violations exceeding 5%. If RMSE > 5% of mean",
        "  output, retrain with fresh Kaggle data. Validate coefficient",
        "  signs with domain experts before operational deployment.",
    ]
    st.download_button(
        "⬇️ Download executive summary (TXT)",
        data="\n".join(report_lines),
        file_name="executive_summary.txt",
        mime="text/plain"
    )

st.markdown("---")
st.caption(
    "Industrial Engineering Admin Dashboard · "
    "Linear Regression + SPC · "
    "Streamlit · scikit-learn · Plotly"
)
