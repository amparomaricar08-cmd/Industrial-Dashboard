# 🏭 Industrial Engineering Production Admin Dashboard

**Course:** Industrial Engineering — Final Project  
**Version:** 1.0  
**Dataset:** Kaggle Manufacturing Production Data (synthetic fallback included)

---

## Project Overview

This project implements a full **Industrial Engineering Admin Dashboard** that:

- Monitors real-time production KPIs (average output, stability, violation rate)
- Forecasts production output using **Linear Regression** with lag features
- Detects process anomalies using **Shewhart 3-sigma Control Charts**
- Provides interactive **What-If simulation** for process optimisation
- Exports predictions and executive summaries for plant managers

**Core stack:** Python · Streamlit · scikit-learn · Plotly · pandas · scipy

---

## Folder Structure

```
admin_dashboard_project/
│
├── data/                          # Kaggle CSV goes here
│   └── industrial_data.csv        # (or auto-generated synthetic data)
│
├── notebooks/
│   ├── 01_eda_analysis.py         # Exploratory data analysis
│   └── 02_model_training.py       # Model training + diagnostics
│
├── dashboard/
│   ├── app.py                     # Main Streamlit dashboard
│   ├── components.py              # Reusable chart/utility functions
│   └── assets/
│       └── style.css              # Custom styling
│
├── models/
│   └── production_model.pkl       # Trained LR + scaler (auto-generated)
│
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone / extract the project

```bash
cd admin_dashboard_project
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate          # macOS / Linux
# .\venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Add your Kaggle dataset

Download one of the recommended datasets and place it as:

```
data/industrial_data.csv
```

**Recommended Kaggle datasets:**
- [Manufacturing Production Data](https://www.kaggle.com/datasets)
- [Predictive Maintenance Dataset](https://www.kaggle.com/datasets)
- [Steel Industry Energy Consumption](https://www.kaggle.com/datasets)

Required columns (rename in CSV if needed):
```
Temperature, Pressure, Speed, Tool_Wear, Production_Output, Date (optional), Shift (optional)
```

If no CSV is provided, the dashboard auto-generates 500 observations of synthetic data.

### 5. Run EDA notebook

```bash
cd notebooks
python 01_eda_analysis.py
```

### 6. Train the model

```bash
python 02_model_training.py
```

### 7. Launch the dashboard

```bash
cd ../dashboard
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## Dashboard Features

| Panel | Description |
|-------|-------------|
| **KPI Cards** | Avg output, R², RMSE, violation count, stability index |
| **Anomaly Alert** | Auto-triggered banner when violation rate > 5% |
| **Production Trend** | Actual vs forecast line chart with fill |
| **Actual vs Predicted** | Scatter plot with identity (perfect fit) line |
| **Control Chart** | Shewhart 3σ residuals with UCL/LCL/CL + red violation markers |
| **Feature Coefficients** | Horizontal bar chart — positive/negative impact on output |
| **What-If Simulator** | Sliders → live predicted output from trained model |
| **Residual Diagnostics** | Histogram (normality) + residuals vs fitted (homoscedasticity) |
| **Export** | Download predictions CSV + executive summary TXT |

---

## Model Details

### Features used
| Feature | Description |
|---------|-------------|
| `Temperature` | Process temperature (°C) |
| `Pressure` | Operating pressure (bar) |
| `Speed` | Rotational speed (rpm) |
| `Tool_Wear` | Cumulative tool wear (min) |
| `output_lag1` | 1-period lagged output |
| `output_lag2` | 2-period lagged output |
| `rolling_mean_7` | 7-period rolling mean |

### Performance thresholds (from spec)
| Metric | Target | Industrial Action |
|--------|--------|-------------------|
| R² | > 0.75 | Model reliable for forecasting |
| RMSE | < 5% of mean output | Accurate for batch planning |
| Violation rate | < 5% | Check for sensor drift if exceeded |

---

## Interpreting Results

- **Positive coefficient** → increasing this parameter raises production output
- **Negative coefficient** → (e.g. tool wear) reducing this raises output
- **Out-of-control point** → residual exceeds ±3σ; inspect equipment or raw material
- **High violation rate (>5%)** → potential sensor drift, process shift, or model staleness

---

## Executive Summary (sample output)

The trained Linear Regression model achieves an R² above the 0.75 industrial threshold,
meaning it explains the majority of production variance from process parameters alone.
The control chart exposes observations where the model's prediction error deviates beyond
3 standard deviations — these are candidates for predictive maintenance investigation.
The What-If simulator allows plant managers to test parameter changes before committing
to physical adjustments, reducing trial-and-error downtime on the production floor.

---

## References

- Montgomery, D. C. (2020). *Introduction to Statistical Quality Control* (8th ed.)
- scikit-learn documentation: https://scikit-learn.org
- Streamlit documentation: https://docs.streamlit.io
- Plotly documentation: https://plotly.com/python

---

*Industrial Engineering Admin Dashboard — Specification compliant. Built for Kaggle-centric manufacturing analytics. Last updated: April 2026*
