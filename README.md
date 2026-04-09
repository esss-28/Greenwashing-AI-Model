# ESG Analytics Platform
### Oil & Energy Sector — Statistical & ML Intelligence Dashboard

---

## Architecture

```
esg_project/
├── backend/
│   ├── data_engine.py      ← Synthetic data generation + all analyses
│   └── api.py              ← FastAPI server (runs once, caches results)
├── frontend/
│   └── dashboard.py        ← Plotly Dash multi-tab dashboard
├── run.py                  ← Unified launcher (backend + frontend)
├── requirements.txt
└── README.md
```

### Data Flow

```
data_engine.py
  → generates 500-row panel (50 companies × 10 years)
  → OLS regression + diagnostics (VIF, Breusch-Pagan, Durbin-Watson)
  → Lasso CV (10-fold, lambda selection)
  → Pearson/Spearman correlation matrices
  → Random Forest, Gradient Boosting, SVR (10-fold CV)
  → RF/GBM classifier (ROE tiers, macro F1)
  → Permutation-based SHAP proxy + convergence
  
api.py (FastAPI)
  → caches all results at startup
  → serves /api/ols, /api/ml_regression, /api/shap, etc.
  
dashboard.py (Dash)
  → fetches from API at init, stores in dcc.Store
  → 5 tabs: Overview · Stats · ML · Explainability · Explorer
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Running

```bash
python run.py
```

Then open: **http://localhost:8050**

API docs: http://localhost:8000/docs

---

## Dashboard Tabs

| Tab | Contents |
|-----|----------|
| **Overview** | KPI cards, ESG time-series, financial indicators, carbon intensity, tier distribution |
| **Statistical Inference** | OLS coefficients, p-values, VIF, Breusch-Pagan, Durbin-Watson, residual plots, Q-Q, correlation heatmap, Lasso path |
| **Machine Learning** | RF/GBM/SVR RMSE & R² (10-fold CV), violin distributions, feature importance, confusion matrices, classification F1, model leaderboard |
| **Explainability** | Radar convergence chart, permutation importance, cross-method heatmap, SHAP waterfall, key findings |
| **Company Explorer** | Per-company ESG trajectory, financial metric comparison, universe scatter with company highlight |

---

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /api/health` | Health check |
| `GET /api/summary` | Dataset summary + latest snapshot |
| `GET /api/timeseries` | Year-level aggregates |
| `GET /api/correlation` | Pearson + Spearman matrices |
| `GET /api/ols` | OLS results + diagnostics |
| `GET /api/lasso` | Lasso CV results |
| `GET /api/ml_regression` | RF, GBM, SVR cross-validated scores |
| `GET /api/ml_classification` | RF/GBM classifier results |
| `GET /api/shap` | Permutation importance + waterfall |
| `GET /api/panel?company=ExxonMobil` | Filtered panel data |
| `GET /api/tier_distribution` | ESG tier counts by year |

---

## Key Findings (Expected)

1. **Governance** is the most consistently significant ESG predictor across both OLS and ML.
2. **Environmental** score shows non-linear threshold effects best captured by tree models.
3. **Social** pillar has weakest effects, reflecting disclosure heterogeneity.
4. Cross-method convergence (OLS ↔ permutation importance) validates factor rankings.
5. Gradient Boosting outperforms SVR and nearly matches RF at lower RMSE.

---

## Design Choices

- **Dark terminal aesthetic** — IBM Plex Mono + IBM Plex Sans, inspired by Bloomberg Terminal
- **Color coding** — Green (Environmental), Blue (Social), Purple (Governance)
- **Reactive** — All charts update reactively via Dash callbacks + dcc.Store
- **API-first** — Clean separation between analysis (FastAPI) and visualisation (Dash)
