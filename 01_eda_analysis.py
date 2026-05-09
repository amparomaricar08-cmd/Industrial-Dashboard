# notebooks/01_eda_analysis.py
# ============================================================
# Exploratory Data Analysis — Industrial Manufacturing Data
# Run with: jupyter nbconvert --to notebook --execute 01_eda_analysis.py
# Or simply: python 01_eda_analysis.py
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 120

# ── 1. Load data ─────────────────────────────────────────────
DATA_PATH = "../data/industrial_data.csv"

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
    print("✅ Loaded Kaggle CSV:", df.shape)
else:
    # synthetic fallback
    print("⚠️  Kaggle CSV not found — generating synthetic data.")
    from numpy.random import default_rng
    rng = default_rng(42)
    n = 500
    df = pd.DataFrame({
        "Date":              pd.date_range("2023-01-01", periods=n, freq="h"),
        "Temperature":       rng.uniform(60, 90, n),
        "Pressure":          rng.uniform(80, 120, n),
        "Speed":             rng.uniform(1200, 1800, n),
        "Tool_Wear":         rng.uniform(0, 250, n),
        "Production_Output": 120
                             + 0.8 * rng.uniform(60, 90, n)
                             + 0.5 * rng.uniform(80, 120, n)
                             + 0.02* rng.uniform(1200, 1800, n)
                             - 0.3 * rng.uniform(0, 250, n)
                             + rng.normal(0, 8, n),
        "Shift": ["Day" if i % 2 == 0 else "Night" for i in range(n)],
    })

print("\n── Shape ──────────────────────────────────────")
print(df.shape)
print("\n── dtypes ─────────────────────────────────────")
print(df.dtypes)
print("\n── describe ────────────────────────────────────")
print(df.describe())
print("\n── missing values ───────────────────────────────")
print(df.isnull().sum())


# ── 2. Outlier detection (IQR) ────────────────────────────────
num_cols = ["Temperature", "Pressure", "Speed", "Tool_Wear", "Production_Output"]
print("\n── IQR Outlier counts ───────────────────────────")
for col in num_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
    print(f"  {col:<22}: {len(outliers)} outliers ({len(outliers)/len(df)*100:.1f}%)")


# ── 3. Correlation heatmap ────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, ax=ax)
ax.set_title("Feature Correlation Matrix", fontweight="bold")
plt.tight_layout()
plt.savefig("../data/correlation_heatmap.png", dpi=120)
plt.show()
print("Saved: ../data/correlation_heatmap.png")


# ── 4. Target distribution ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sns.histplot(df["Production_Output"], bins=40, kde=True, ax=axes[0], color="#1f77b4")
axes[0].set_title("Production Output — Distribution")
axes[0].set_xlabel("Units / hr")

sns.boxplot(x="Shift", y="Production_Output", data=df,
            ax=axes[1], palette=["#1f77b4", "#d62728"])
axes[1].set_title("Output by Shift")
plt.tight_layout()
plt.savefig("../data/output_distribution.png", dpi=120)
plt.show()
print("Saved: ../data/output_distribution.png")


# ── 5. Feature vs target scatter grid ────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
features = ["Temperature", "Pressure", "Speed", "Tool_Wear"]
for ax, feat in zip(axes.flat, features):
    ax.scatter(df[feat], df["Production_Output"], alpha=0.3, s=10, color="#1f77b4")
    m, b = np.polyfit(df[feat], df["Production_Output"], 1)
    xline = np.linspace(df[feat].min(), df[feat].max(), 100)
    ax.plot(xline, m*xline + b, color="#d62728", linewidth=1.5)
    ax.set_xlabel(feat)
    ax.set_ylabel("Production Output")
    ax.set_title(f"{feat} vs Output  (r={df[[feat,'Production_Output']].corr().iloc[0,1]:.3f})")
plt.suptitle("Feature vs Target Relationships", fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("../data/feature_scatter_grid.png", dpi=120)
plt.show()
print("Saved: ../data/feature_scatter_grid.png")

print("\n✅ EDA complete.")
