"""
ESG Analytics Data Engine
Generates synthetic panel data and runs all statistical + ML analyses.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import mean_squared_error, r2_score, f1_score, confusion_matrix
from sklearn.svm import SVR
import warnings
warnings.filterwarnings('ignore')

# ─── Reproducibility ────────────────────────────────────────────────────────
np.random.seed(42)

COMPANIES = [
    "ExxonMobil", "Shell", "BP", "Chevron", "TotalEnergies",
    "ConocoPhillips", "Equinor", "Eni", "Repsol", "Pioneer Natural Resources",
    "Devon Energy", "Marathon Oil", "Hess", "Occidental Petroleum", "Diamondback Energy",
    "Suncor Energy", "Canadian Natural", "Imperial Oil", "Cenovus Energy", "Arc Resources",
    "Saudi Aramco", "Petrobras", "Rosneft", "Lukoil", "Gazprom",
    "CNOOC", "Sinopec", "PetroChina", "ONGC", "Reliance Industries",
    "Woodside Energy", "Santos", "Beach Energy", "Viva Energy", "Karoon Energy",
    "OMV", "MOL Group", "PKN Orlen", "Neste", "Galp Energia",
    "Valero Energy", "Phillips 66", "Marathon Petroleum", "HollyFrontier", "PBF Energy",
    "Schlumberger", "Halliburton", "Baker Hughes", "Weatherford", "NOV Inc"
]

YEARS = list(range(2014, 2024))


def generate_panel_data() -> pd.DataFrame:
    """Generate a synthetic but realistic panel dataset (50 companies × 10 years)."""
    rows = []
    company_base = {}

    for i, company in enumerate(COMPANIES):
        # Each company has a fixed "quality" latent factor
        quality = np.random.normal(0, 1)
        env_base = 30 + 40 * (quality * 0.4 + np.random.normal(0, 0.3))
        soc_base = 30 + 40 * (quality * 0.3 + np.random.normal(0, 0.4))
        gov_base = 30 + 40 * (quality * 0.5 + np.random.normal(0, 0.25))
        size_base = np.random.uniform(9, 13)  # log assets
        lev_base = np.random.uniform(0.2, 0.8)
        company_base[company] = (quality, env_base, soc_base, gov_base, size_base, lev_base)

    oil_prices = {
        2014: 98.0, 2015: 52.0, 2016: 44.0, 2017: 55.0, 2018: 71.0,
        2019: 64.0, 2020: 42.0, 2021: 70.0, 2022: 101.0, 2023: 82.0
    }

    for company in COMPANIES:
        quality, env_base, soc_base, gov_base, size_base, lev_base = company_base[company]
        for year in YEARS:
            trend = (year - 2014) * 0.8  # ESG scores rise over time
            oil_price = oil_prices[year]

            env = np.clip(env_base + trend * 0.5 + np.random.normal(0, 3), 5, 95)
            soc = np.clip(soc_base + trend * 0.3 + np.random.normal(0, 3), 5, 95)
            gov = np.clip(gov_base + trend * 0.2 + np.random.normal(0, 2.5), 5, 95)
            esg_total = 0.35 * env + 0.3 * soc + 0.35 * gov

            size = size_base + np.random.normal(0, 0.1)
            leverage = np.clip(lev_base + np.random.normal(0, 0.05), 0.05, 1.5)

            # ROE: governed by ESG (esp. governance), oil price, size, leverage
            gov_effect = 0.08 * (gov - 50) / 50
            env_effect = 0.04 * (env - 50) / 50
            oil_effect = 0.001 * (oil_price - 65)
            size_effect = 0.02 * (size - 11)
            lev_effect = -0.05 * leverage
            noise = np.random.normal(0, 0.04)
            roe = 0.08 + gov_effect + env_effect + oil_effect + size_effect + lev_effect + noise

            # Tobin's Q: non-linear ESG threshold effect
            env_threshold = max(0, (env - 60) / 40) ** 1.5  # non-linear
            tobins_q = (1.2 + 0.3 * env_threshold + 0.2 * (gov - 50) / 50
                        + 0.1 * (oil_price / 80) + np.random.normal(0, 0.15))
            tobins_q = max(0.5, tobins_q)

            # Stock return (annualised)
            stock_return = 0.05 + 0.3 * (oil_price / 80 - 1) + 0.1 * quality + np.random.normal(0, 0.18)

            # Carbon intensity (tCO2 / $M revenue) — negatively correlated with env score
            carbon_intensity = max(10, 400 - 3 * env + np.random.normal(0, 20))

            rows.append({
                "company": company,
                "year": year,
                "env_score": round(env, 2),
                "soc_score": round(soc, 2),
                "gov_score": round(gov, 2),
                "esg_total": round(esg_total, 2),
                "roe": round(roe, 4),
                "tobins_q": round(tobins_q, 4),
                "stock_return": round(stock_return, 4),
                "log_assets": round(size, 3),
                "leverage": round(leverage, 3),
                "oil_price": oil_price,
                "carbon_intensity": round(carbon_intensity, 1),
            })

    df = pd.DataFrame(rows)

    # Add ESG performance tier
    df["esg_tier"] = pd.qcut(df["esg_total"], q=3, labels=["Low", "Medium", "High"])
    df["roe_tier"] = pd.qcut(df["roe"], q=3, labels=["Low", "Medium", "High"])

    return df


# ─── Statistical Analysis ────────────────────────────────────────────────────

def run_ols_regression(df: pd.DataFrame) -> dict:
    """OLS regression with basic diagnostics."""
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler

    X_cols = ["env_score", "soc_score", "gov_score", "log_assets", "leverage", "oil_price"]
    y_col = "roe"

    sub = df[X_cols + [y_col]].dropna()
    X = sub[X_cols].values
    y = sub[y_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lr = LinearRegression()
    lr.fit(X_scaled, y)
    y_pred = lr.predict(X_scaled)
    residuals = y - y_pred

    # t-stats approximation
    n, p = X_scaled.shape
    mse = np.sum(residuals ** 2) / (n - p - 1)
    XtX = X_scaled.T @ X_scaled
    ridge = 1e-8 * np.eye(XtX.shape[0])
    var_b = mse * np.linalg.pinv(XtX + ridge).diagonal()
    std_b = np.sqrt(var_b)
    t_stats = lr.coef_ / std_b
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - p - 1))

    # VIF
    from numpy.linalg import inv
    corr_matrix = np.corrcoef(X_scaled.T)
    vif = np.diagonal(inv(corr_matrix))

    # Breusch-Pagan (simplified)
    resid_sq = residuals ** 2
    bp_lr = LinearRegression().fit(X_scaled, resid_sq)
    bp_r2 = r2_score(resid_sq, bp_lr.predict(X_scaled))
    bp_stat = n * bp_r2
    bp_pval = 1 - stats.chi2.cdf(bp_stat, df=p)

    # Durbin-Watson
    dw = np.sum(np.diff(residuals) ** 2) / np.sum(residuals ** 2)

    r2 = r2_score(y, y_pred)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    return {
        "coefficients": dict(zip(X_cols, lr.coef_.tolist())),
        "intercept": float(lr.intercept_),
        "r2": round(float(r2), 4),
        "adj_r2": round(float(adj_r2), 4),
        "t_stats": dict(zip(X_cols, t_stats.tolist())),
        "p_values": dict(zip(X_cols, p_values.tolist())),
        "vif": dict(zip(X_cols, vif.tolist())),
        "bp_stat": round(float(bp_stat), 3),
        "bp_pval": round(float(bp_pval), 4),
        "durbin_watson": round(float(dw), 4),
        "residuals": residuals.tolist(),
        "fitted": y_pred.tolist(),
        "actual": y.tolist(),
        "feature_names": X_cols,
    }


def run_lasso(df: pd.DataFrame) -> dict:
    """Lasso regression with CV-tuned lambda."""
    X_cols = ["env_score", "soc_score", "gov_score", "log_assets", "leverage", "oil_price"]
    y_col = "roe"
    sub = df[X_cols + [y_col]].dropna()
    X = sub[X_cols].values
    y = sub[y_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lasso = LassoCV(cv=10, max_iter=5000, random_state=42)
    lasso.fit(X_scaled, y)

    return {
        "best_alpha": round(float(lasso.alpha_), 6),
        "coefficients": dict(zip(X_cols, lasso.coef_.tolist())),
        "r2": round(float(r2_score(y, lasso.predict(X_scaled))), 4),
        "feature_names": X_cols,
        "alphas": lasso.alphas_.tolist(),
        "mse_path": lasso.mse_path_.mean(axis=1).tolist(),
    }


def run_correlation_analysis(df: pd.DataFrame) -> dict:
    """Pearson + Spearman correlation matrices."""
    cols = ["env_score", "soc_score", "gov_score", "esg_total",
            "roe", "tobins_q", "stock_return", "leverage", "log_assets", "carbon_intensity"]
    sub = df[cols].dropna()

    pearson = sub.corr(method="pearson").round(3)
    spearman = sub.corr(method="spearman").round(3)

    return {
        "pearson": pearson.to_dict(),
        "spearman": spearman.to_dict(),
        "columns": cols,
    }


# ─── Machine Learning ────────────────────────────────────────────────────────

def run_ml_regression(df: pd.DataFrame) -> dict:
    """Train RF, GBM, SVR. Return CV scores + feature importance."""
    X_cols = ["env_score", "soc_score", "gov_score", "log_assets", "leverage", "oil_price"]
    y_col = "roe"
    sub = df[X_cols + [y_col]].dropna()
    X = sub[X_cols].values
    y = sub[y_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                                        max_depth=4, random_state=42),
        "SVR (RBF)": SVR(kernel="rbf", C=1.0, epsilon=0.01),
    }

    cv = KFold(n_splits=10, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        rmse_scores = np.sqrt(-cross_val_score(model, X_scaled, y, cv=cv,
                                                scoring="neg_mean_squared_error"))
        r2_scores = cross_val_score(model, X_scaled, y, cv=cv, scoring="r2")
        model.fit(X_scaled, y)

        fi = None
        if hasattr(model, "feature_importances_"):
            fi = dict(zip(X_cols, model.feature_importances_.tolist()))

        results[name] = {
            "rmse_mean": round(float(rmse_scores.mean()), 6),
            "rmse_std": round(float(rmse_scores.std()), 6),
            "r2_mean": round(float(r2_scores.mean()), 4),
            "r2_std": round(float(r2_scores.std()), 4),
            "feature_importance": fi,
            "rmse_scores": rmse_scores.tolist(),
        }

    return results


def run_ml_classification(df: pd.DataFrame) -> dict:
    """Classify ROE tiers. Return F1 + confusion matrix."""
    X_cols = ["env_score", "soc_score", "gov_score", "log_assets", "leverage", "oil_price"]
    sub = df[X_cols + ["roe_tier"]].dropna()
    X = sub[X_cols].values
    y_raw = sub["roe_tier"].values
    label_map = {"Low": 0, "Medium": 1, "High": 2}
    y = np.array([label_map[v] for v in y_raw])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                                         random_state=42),
    }

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        f1_scores = cross_val_score(model, X_scaled, y, cv=cv,
                                     scoring="f1_macro")
        model.fit(X_scaled, y)
        y_pred = model.predict(X_scaled)
        cm = confusion_matrix(y, y_pred).tolist()
        fi = dict(zip(X_cols, model.feature_importances_.tolist()))

        results[name] = {
            "f1_mean": round(float(f1_scores.mean()), 4),
            "f1_std": round(float(f1_scores.std()), 4),
            "confusion_matrix": cm,
            "feature_importance": fi,
        }

    return results


def compute_shap_values(df: pd.DataFrame) -> dict:
    """Approximate SHAP via permutation importance proxy for speed."""
    X_cols = ["env_score", "soc_score", "gov_score", "log_assets", "leverage", "oil_price"]
    y_col = "roe"
    sub = df[X_cols + [y_col]].dropna()
    X = sub[X_cols].values
    y = sub[y_col].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestRegressor(n_estimators=300, max_depth=6, random_state=42)
    rf.fit(X_scaled, y)
    gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=4, random_state=42)
    gb.fit(X_scaled, y)

    # Permutation-based importance as SHAP proxy
    def perm_importance(model, X, y, n_repeats=20):
        baseline = r2_score(y, model.predict(X))
        importances = []
        for col in range(X.shape[1]):
            scores = []
            for _ in range(n_repeats):
                X_perm = X.copy()
                X_perm[:, col] = np.random.permutation(X_perm[:, col])
                scores.append(baseline - r2_score(y, model.predict(X_perm)))
            importances.append(np.mean(scores))
        return np.array(importances)

    rf_imp = perm_importance(rf, X_scaled, y)
    gb_imp = perm_importance(gb, X_scaled, y)

    # Sample-level pseudo-SHAP (local linear approximation around mean)
    mean_pred = rf.predict(X_scaled).mean()
    sample_idx = np.random.choice(len(X_scaled), 50, replace=False)
    waterfall_data = []
    for idx in sample_idx[:10]:
        row = X_scaled[idx]
        pred = rf.predict(row.reshape(1, -1))[0]
        contribs = rf.feature_importances_ * (row - X_scaled.mean(axis=0))
        contribs = contribs / contribs.sum() * (pred - mean_pred)
        waterfall_data.append({
            "company": sub.iloc[idx]["env_score"],
            "prediction": round(float(pred), 4),
            "contributions": dict(zip(X_cols, contribs.tolist())),
        })

    return {
        "rf_importance": dict(zip(X_cols, rf_imp.tolist())),
        "gb_importance": dict(zip(X_cols, gb_imp.tolist())),
        "feature_names": X_cols,
        "waterfall_samples": waterfall_data,
    }


# ─── Master runner ────────────────────────────────────────────────────────────

def run_full_analysis() -> dict:
    """Run everything and return a single results dictionary."""
    print("Generating panel data...")
    df = generate_panel_data()

    print("Running OLS regression...")
    ols = run_ols_regression(df)

    print("Running Lasso...")
    lasso = run_lasso(df)

    print("Running correlation analysis...")
    corr = run_correlation_analysis(df)

    print("Running ML regression models...")
    ml_reg = run_ml_regression(df)

    print("Running ML classification models...")
    ml_cls = run_ml_classification(df)

    print("Computing SHAP-style importances...")
    shap_vals = compute_shap_values(df)

    # Time-series aggregations
    ts = df.groupby("year").agg(
        avg_esg=("esg_total", "mean"),
        avg_env=("env_score", "mean"),
        avg_soc=("soc_score", "mean"),
        avg_gov=("gov_score", "mean"),
        avg_roe=("roe", "mean"),
        avg_tobins_q=("tobins_q", "mean"),
        avg_stock_return=("stock_return", "mean"),
        avg_carbon=("carbon_intensity", "mean"),
    ).reset_index().round(4)

    # Company-level snapshot (latest year)
    latest = df[df["year"] == 2023].copy()

    # Tier distribution
    tier_dist = df.groupby(["esg_tier", "year"]).size().reset_index(name="count")

    print("All analyses complete.")
    return {
        "df": df.to_dict(orient="records"),
        "df_latest": latest.to_dict(orient="records"),
        "timeseries": ts.to_dict(orient="records"),
        "tier_distribution": tier_dist.to_dict(orient="records"),
        "ols": ols,
        "lasso": lasso,
        "correlation": corr,
        "ml_regression": ml_reg,
        "ml_classification": ml_cls,
        "shap": shap_vals,
        "companies": COMPANIES,
        "years": YEARS,
    }


if __name__ == "__main__":
    results = run_full_analysis()
    print(f"Panel rows: {len(results['df'])}")
    print(f"OLS R²: {results['ols']['r2']}")
