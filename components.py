"""
components.py
=============
Reusable chart and utility functions for the Industrial Admin Dashboard.
Import these into app.py to keep the main file clean.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ─────────────────────────────────────────────────────────────
# Control chart helpers
# ─────────────────────────────────────────────────────────────

def compute_control_limits(residuals: np.ndarray):
    """Return (mean, std, UCL, LCL) for a Shewhart 3-sigma control chart."""
    mr  = residuals.mean()
    sr  = residuals.std()
    ucl = mr + 3 * sr
    lcl = mr - 3 * sr
    return mr, sr, ucl, lcl


def flag_violations(residuals: np.ndarray, ucl: float, lcl: float) -> np.ndarray:
    """Return boolean mask of out-of-control points."""
    return (residuals > ucl) | (residuals < lcl)


def create_industrial_control_chart(
    residuals: np.ndarray,
    ucl: float,
    lcl: float,
    cl: float,
    title: str = "Residual Control Chart (3σ)",
    height: int = 320,
) -> go.Figure:
    """
    Build a Shewhart residual control chart with UCL / LCL / CL lines
    and red markers on out-of-control points.

    Parameters
    ----------
    residuals : array of prediction errors (y_actual – y_pred)
    ucl, lcl  : upper / lower control limits
    cl        : centre line (mean residual)
    title     : chart title
    height    : pixel height

    Returns
    -------
    plotly Figure
    """
    n      = len(residuals)
    idx    = list(range(n))
    viols  = flag_violations(residuals, ucl, lcl)
    colors = ["#d62728" if v else "#1f77b4" for v in viols]

    fig = go.Figure()

    # residual line
    fig.add_trace(go.Scatter(
        x=idx, y=residuals,
        mode="lines+markers",
        line=dict(color="#aaaaaa", width=1.2),
        marker=dict(color=colors, size=5),
        name="Residuals",
    ))

    # control limit lines
    for y_val, label, color, dash in [
        (ucl, f"UCL = {ucl:.2f}", "#d62728", "dash"),
        (lcl, f"LCL = {lcl:.2f}", "#d62728", "dash"),
        (cl,  f"CL  = {cl:.2f}",  "#2ca02c", "dot"),
    ]:
        fig.add_hline(
            y=y_val, line_color=color, line_dash=dash, line_width=1.5,
            annotation_text=label, annotation_position="right",
        )

    # violation scatter overlay
    viol_idx = np.where(viols)[0].tolist()
    if viol_idx:
        fig.add_trace(go.Scatter(
            x=viol_idx, y=residuals[viol_idx],
            mode="markers",
            marker=dict(color="#d62728", size=9, symbol="triangle-up",
                        line=dict(color="white", width=1)),
            name=f"Violations ({len(viol_idx)})",
        ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        height=height,
        margin=dict(l=50, r=80, t=40, b=50),
        xaxis_title="Test observation index",
        yaxis_title="Residual (actual − predicted)",
        legend=dict(orientation="h", y=-0.25),
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Coefficient bar chart
# ─────────────────────────────────────────────────────────────

def create_coefficient_chart(
    feature_names: list,
    coefficients: np.ndarray,
    height: int = 320,
) -> go.Figure:
    """Horizontal bar chart of linear regression coefficients."""
    df = pd.DataFrame({"Feature": feature_names, "Coeff": coefficients})
    df = df.sort_values("Coeff")
    colors = ["#d62728" if c < 0 else "#1f77b4" for c in df["Coeff"]]

    fig = go.Figure(go.Bar(
        x=df["Coeff"], y=df["Feature"],
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in df["Coeff"]],
        textposition="outside",
    ))
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=60, t=30, b=40),
        xaxis_title="Coefficient value",
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0", zeroline=True,
                   zerolinecolor="#aaa", zerolinewidth=1.5),
        yaxis=dict(showgrid=False),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Trend chart
# ─────────────────────────────────────────────────────────────

def create_trend_chart(
    actual: np.ndarray,
    predicted: np.ndarray,
    x_labels=None,
    height: int = 280,
) -> go.Figure:
    """Production trend line with actual vs forecast."""
    x = x_labels if x_labels is not None else list(range(len(actual)))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=actual,
        name="Actual", line=dict(color="#1f77b4", width=1.5),
        fill="tozeroy", fillcolor="rgba(31,119,180,0.07)",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=predicted,
        name="Forecast", line=dict(color="#d62728", width=1.5, dash="dot"),
    ))
    fig.update_layout(
        height=height,
        margin=dict(l=50, r=20, t=20, b=50),
        legend=dict(orientation="h", y=1.1),
        xaxis_title="Observation",
        yaxis_title="Production Output (units/hr)",
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Scatter: actual vs predicted
# ─────────────────────────────────────────────────────────────

def create_scatter_chart(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    height: int = 300,
) -> go.Figure:
    """Actual vs predicted scatter with identity line."""
    lo = min(y_actual.min(), y_pred.min()) - 5
    hi = max(y_actual.max(), y_pred.max()) + 5

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=y_actual, y=y_pred,
        mode="markers",
        marker=dict(color="rgba(31,119,180,0.45)", size=5),
        name="Predictions",
    ))
    fig.add_shape(
        type="line", x0=lo, y0=lo, x1=hi, y1=hi,
        line=dict(color="gray", dash="dash", width=1),
    )
    fig.update_layout(
        height=height,
        margin=dict(l=50, r=20, t=20, b=50),
        xaxis_title="Actual",
        yaxis_title="Predicted",
        showlegend=False,
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Constrained optimisation (What-if / optimal settings)
# ─────────────────────────────────────────────────────────────

def find_optimal_settings(model, scaler, lag1, lag2, roll_mean, bounds=None):
    """
    Use scipy SLSQP to find process settings that maximise predicted output.

    Parameters
    ----------
    model   : trained LinearRegression
    scaler  : fitted StandardScaler
    lag1, lag2, roll_mean : context values from recent data
    bounds  : list of (min,max) for [Temp, Pressure, Speed, Tool_Wear]

    Returns
    -------
    dict with optimal values and predicted output
    """
    from scipy.optimize import minimize

    if bounds is None:
        bounds = [(60, 90), (80, 120), (1200, 1800), (0, 50)]

    def objective(x):
        row = [x[0], x[1], x[2], x[3], lag1, lag2, roll_mean]
        X_sc = scaler.transform([row])
        return -model.predict(X_sc)[0]  # maximise → minimise negative

    x0 = [np.mean(b) for b in bounds]
    res = minimize(objective, x0=x0, bounds=bounds, method="SLSQP")

    return {
        "Temperature": round(res.x[0], 2),
        "Pressure":    round(res.x[1], 2),
        "Speed":       round(res.x[2], 2),
        "Tool_Wear":   round(res.x[3], 2),
        "Predicted_Output": round(-res.fun, 2),
        "Converged":   res.success,
    }
