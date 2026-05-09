# notebooks/02_model_training.py
# ============================================================
# Linear Regression Model Training + Diagnostics
# Industrial Engineering Admin Dashboard — Final Project
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
import joblib
import os

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

# ── 1. Load / generate data ───────────────────────────────────
DATA_PATH = "../data/industrial_data.csv"

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    from numpy.random import default_rng
    rng = default_rng(42)
    n = 500
    temp  = rng.uniform(60, 90, n)
    press = rng.uniform(80, 120, n)
    speed = rng.uniform(1200, 1800, n)
    wear  = rng.uniform(0, 250, n)
    df = pd.DataFrame({
        "Date":              pd.date_range("2023-01-01", periods=n, freq="h"),
        "Temperature":       temp, "Pressure": press,
        "Speed":             speed, "Tool_Wear": wear,
        "Production_Output": 120 + 0.8*temp + 0.5*press + 0.02*speed - 0.3*wear
                             + rng.normal(0, 8, n),
        "Shift": ["Day" if i % 2 == 0 else "Night" for i in range(n)],
    })

# ── 2. Feature engineering ────────────────────────────────────
df["output_lag1"]     = df["Production_Output"].shift(1)
df["output_lag2"]     = df["Production_Output"].shift(2)
df["rolling_mean_7"]  = df["Production_Output"].rolling(7).mean()
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

FEATURES = ["Temperature", "Pressure", "Speed", "Tool_Wear",
            "output_lag1", "output_lag2", "rolling_mean_7"]
TARGET   = "Production_Output"

X = df[FEATURES].values
y = df[TARGET].values

# ── 3. Scale + split ──────────────────────────────────────────
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ── 4. Train ──────────────────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)
preds = model.predict(X_test)

# ── 5. Metrics ────────────────────────────────────────────────
r2   = r2_score(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mae  = mean_absolute_error(y_test, preds)

print("=" * 45)
print("  MODEL EVALUATION RESULTS")
print("=" * 45)
print(f"  R² Score : {r2:.4f}  {'✅ Pass' if r2 > 0.75 else '❌ Below threshold'}")
print(f"  RMSE     : {rmse:.3f} units")
print(f"  MAE      : {mae:.3f} units")
print("=" * 45)

# ── 6. Coefficient table ──────────────────────────────────────
coeff_df = pd.DataFrame({
    "Feature":     FEATURES,
    "Coefficient": model.coef_,
}).sort_values("Coefficient", ascending=False)
print("\nFeature Coefficients:")
print(coeff_df.to_string(index=False))
print(f"\nIntercept: {model.intercept_:.4f}")

# ── 7. Residual analysis ──────────────────────────────────────
residuals = y_test - preds
mr  = residuals.mean()
sr  = residuals.std()
ucl = mr + 3 * sr
lcl = mr - 3 * sr
violations = np.where((residuals > ucl) | (residuals < lcl))[0]
viol_pct   = len(violations) / len(residuals) * 100

print(f"\nResiduals — mean: {mr:.3f}, std: {sr:.3f}")
print(f"UCL: {ucl:.3f} | LCL: {lcl:.3f}")
print(f"Out-of-control: {len(violations)} ({viol_pct:.1f}%)  "
      f"{'✅ Pass' if viol_pct < 5 else '❌ Exceeds 5% threshold'}")

# ── 8. Diagnostic plots ───────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Regression Diagnostics", fontweight="bold", fontsize=13)

# (a) Actual vs Predicted
axes[0,0].scatter(y_test, preds, alpha=0.4, s=12, color="#1f77b4")
lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
axes[0,0].plot(lims, lims, "r--", linewidth=1)
axes[0,0].set_xlabel("Actual"); axes[0,0].set_ylabel("Predicted")
axes[0,0].set_title(f"Actual vs Predicted  (R²={r2:.3f})")

# (b) Residuals vs Fitted
colors_m = ["#d62728" if i in violations else "#1f77b4"
            for i in range(len(residuals))]
axes[0,1].scatter(preds, residuals, alpha=0.4, s=12, c=colors_m)
axes[0,1].axhline(0, color="red", linestyle="--", linewidth=1)
axes[0,1].axhline(ucl, color="orange", linestyle=":", linewidth=1, label="UCL/LCL")
axes[0,1].axhline(lcl, color="orange", linestyle=":", linewidth=1)
axes[0,1].set_xlabel("Fitted values"); axes[0,1].set_ylabel("Residuals")
axes[0,1].set_title("Residuals vs Fitted")
axes[0,1].legend(fontsize=8)

# (c) Residual histogram
axes[1,0].hist(residuals, bins=30, color="#1f77b4", edgecolor="white", alpha=0.8)
axes[1,0].set_xlabel("Residual"); axes[1,0].set_ylabel("Count")
axes[1,0].set_title("Residual Distribution")

# (d) Q-Q plot
stats.probplot(residuals, plot=axes[1,1])
axes[1,1].set_title("Normal Q-Q Plot")

plt.tight_layout()
plt.savefig("../data/residual_diagnostics.png", dpi=120)
plt.show()
print("Saved: ../data/residual_diagnostics.png")

# ── 9. Control chart ──────────────────────────────────────────
fig2, ax2 = plt.subplots(figsize=(12, 4))
idx_all = list(range(len(residuals)))
ax2.plot(idx_all, residuals, color="#aaa", linewidth=1, zorder=1)
ok_idx   = [i for i in idx_all if i not in violations]
viol_idx = violations.tolist()
ax2.scatter(ok_idx,   residuals[ok_idx],   s=18, color="#1f77b4", zorder=2, label="In-control")
ax2.scatter(viol_idx, residuals[viol_idx], s=40, color="#d62728",
            marker="^", zorder=3, label=f"Violation ({len(viol_idx)})")
for y_val, label, color in [(ucl, "UCL", "red"), (lcl, "LCL", "red"), (mr, "CL", "green")]:
    ax2.axhline(y_val, color=color, linestyle="--", linewidth=1.3)
    ax2.text(len(residuals)+1, y_val, label, va="center", color=color, fontsize=9)
ax2.set_xlabel("Test observation index")
ax2.set_ylabel("Residual")
ax2.set_title("Shewhart Residual Control Chart (3σ)", fontweight="bold")
ax2.legend(fontsize=9)
plt.tight_layout()
plt.savefig("../data/control_chart.png", dpi=120)
plt.show()
print("Saved: ../data/control_chart.png")

# ── 10. Save model ────────────────────────────────────────────
os.makedirs("../models", exist_ok=True)
package = {
    "model":    model,
    "scaler":   scaler,
    "features": FEATURES,
    "metrics":  {"r2": round(r2, 4), "rmse": round(rmse, 3), "mae": round(mae, 3)},
    "X_test":   X_test,
    "y_test":   y_test,
    "preds":    preds,
}
joblib.dump(package, "../models/production_model.pkl")
print("\n✅ Model saved → ../models/production_model.pkl")
print("✅ Training complete.")
