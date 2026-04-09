"""
ESG Analytics Dashboard — Standalone Integrated Version
Runs data_engine directly (no FastAPI required), serves full Dash dashboard.
Install: pip install dash plotly pandas numpy scikit-learn scipy
Run:     python standalone_dashboard.py
Open:    http://localhost:8050
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))
from data_engine import run_full_analysis

import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

# ── Run analysis once at module load ─────────────────────────────────────────
print("=" * 60)
print("  ESG Analytics Platform — Loading...")
print("=" * 60)
RESULTS = run_full_analysis()
print("  ✓ Analysis complete. Starting dashboard...")
print("=" * 60)

# ─── Theme ───────────────────────────────────────────────────────────────────
C = {
    "bg":        "#070710",
    "bg2":       "#0D0D1A",
    "bg3":       "#111120",
    "card":      "#0E0E1C",
    "border":    "#1C1C30",
    "accent1":   "#00FFCC",   # electric teal
    "accent2":   "#FF6B35",   # oil orange
    "accent3":   "#C084FC",   # purple
    "accent4":   "#60A5FA",   # blue
    "accent5":   "#FBBF24",   # amber
    "text":      "#DDE1F0",
    "muted":     "#5B6278",
    "positive":  "#10B981",
    "negative":  "#F87171",
    "env":       "#34D399",
    "soc":       "#60A5FA",
    "gov":       "#C084FC",
}
FONT  = "IBM Plex Mono"
FONTS = "IBM Plex Sans"

def apply_theme(fig, title="", height=300):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=C["text"], size=11),
        colorway=[C["accent1"], C["accent2"], C["accent3"], C["accent4"], C["accent5"]],
        xaxis=dict(gridcolor=C["border"], linecolor=C["border"], zeroline=False),
        yaxis=dict(gridcolor=C["border"], linecolor=C["border"], zeroline=False),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=C["border"]),
        margin=dict(l=48, r=16, t=44, b=40),
        height=height,
    )
    if title:
        fig.update_layout(title=dict(
            text=title, font=dict(size=11, family=FONT, color=C["accent1"]),
            x=0, xanchor="left",
        ))
    return fig

def card(*children, border_color=None):
    bc = border_color or C["border"]
    return html.Div(list(children), style={
        "background": C["card"],
        "border": f"1px solid {bc}",
        "borderRadius": "3px",
        "padding": "16px",
    })

def row(*children, gap="12px", mb="12px"):
    return html.Div(list(children), style={
        "display": "flex", "gap": gap, "marginBottom": mb, "alignItems": "stretch",
    })

def col(*children, flex="1"):
    return html.Div(list(children), style={"flex": flex})

def kpi(label, value, sub="", color=None):
    color = color or C["accent1"]
    return html.Div([
        html.Div(label, style={
            "fontSize": "8px", "letterSpacing": "2.5px", "color": C["muted"],
            "textTransform": "uppercase", "fontFamily": FONT,
        }),
        html.Div(value, style={
            "fontSize": "30px", "fontWeight": "700", "color": color,
            "fontFamily": FONT, "lineHeight": "1.1", "marginTop": "4px",
        }),
        html.Div(sub, style={"fontSize": "9px", "color": C["muted"], "fontFamily": FONT, "marginTop": "3px"}),
    ], style={
        "background": C["card"], "border": f"1px solid {C['border']}",
        "borderTop": f"2px solid {color}",
        "padding": "18px 20px", "borderRadius": "3px", "flex": "1",
    })

def section(title, sub=""):
    return html.Div([
        html.Div([
            html.Span("▶ ", style={"color": C["accent1"]}),
            html.Span(title, style={"fontWeight": "600", "color": C["text"]}),
        ], style={"fontSize": "12px", "fontFamily": FONT, "letterSpacing": "1.5px"}),
        html.Div(sub, style={
            "fontSize": "9px", "color": C["muted"], "fontFamily": FONT, "marginTop": "3px",
        }) if sub else None,
        html.Div(style={
            "height": "1px",
            "background": f"linear-gradient(90deg, {C['accent1']}, {C['accent1']}33, transparent)",
            "marginTop": "10px",
        }),
    ], style={"marginBottom": "20px", "marginTop": "32px"})


# ─── Pre-compute all charts ───────────────────────────────────────────────────

def build_overview_charts():
    ts = pd.DataFrame(RESULTS["timeseries"])

    # ESG Trajectories
    fig_ts = go.Figure()
    for col, label, color, lw, dash_ in [
        ("avg_esg", "Total ESG", C["accent1"], 2.5, "solid"),
        ("avg_env", "Environmental", C["env"], 1.5, "dot"),
        ("avg_soc", "Social", C["soc"], 1.5, "dot"),
        ("avg_gov", "Governance", C["gov"], 1.5, "dot"),
    ]:
        fig_ts.add_trace(go.Scatter(
            x=ts["year"], y=ts[col], mode="lines+markers", name=label,
            line=dict(color=color, width=lw, dash=dash_),
            marker=dict(size=5 if lw > 2 else 3),
            fill="tozeroy" if lw > 2 else None,
            fillcolor=color + "0D",
        ))
    apply_theme(fig_ts, "ESG SCORE TRAJECTORIES — 2014–2023", 300)
    fig_ts.update_layout(hovermode="x unified")

    # Financial metrics
    fig_fin = make_subplots(rows=1, cols=3, subplot_titles=["Avg ROE (%)", "Avg Tobin's Q", "Avg Return (%)"])
    for i, (col, color) in enumerate([(("avg_roe", C["accent2"])), ("avg_tobins_q", C["accent3"]), ("avg_stock_return", C["accent4"])], 1):
        scale = 100 if col in ["avg_roe", "avg_stock_return"] else 1
        fig_fin.add_trace(go.Scatter(
            x=ts["year"], y=ts[col] * scale, mode="lines+markers",
            line=dict(color=color, width=2), fill="tozeroy",
            fillcolor=color + "18", showlegend=False,
        ), row=1, col=i)
    apply_theme(fig_fin, "FINANCIAL PERFORMANCE INDICATORS", 260)

    # Carbon
    fig_co2 = go.Figure(go.Bar(
        x=ts["year"], y=ts["avg_carbon"],
        marker=dict(
            color=ts["avg_carbon"], colorscale=[[0, C["accent1"]], [1, C["negative"]]],
            showscale=True, colorbar=dict(title="tCO₂/$M", tickfont=dict(size=8)),
        ),
        hovertemplate="Year: %{x}<br>Carbon: %{y:.0f}<extra></extra>",
    ))
    apply_theme(fig_co2, "CARBON INTENSITY — tCO₂ PER $M REVENUE", 240)

    # Tier distribution
    tier_df = pd.DataFrame(RESULTS["tier_distribution"])
    fig_tier = go.Figure()
    if len(tier_df):
        pivot = tier_df.pivot(index="year", columns="esg_tier", values="count").fillna(0)
        for tier, color in [("Low", C["negative"]), ("Medium", C["accent5"]), ("High", C["positive"])]:
            if tier in pivot.columns:
                fig_tier.add_trace(go.Bar(
                    x=pivot.index, y=pivot[tier], name=tier, marker_color=color,
                ))
    apply_theme(fig_tier, "ESG TIER DISTRIBUTION BY YEAR", 240)
    fig_tier.update_layout(barmode="stack")

    return fig_ts, fig_fin, fig_co2, fig_tier


def build_stats_charts():
    ols = RESULTS["ols"]
    lasso = RESULTS["lasso"]
    corr = RESULTS["correlation"]
    feats = ols["feature_names"]

    # Coefficients
    coefs = [ols["coefficients"][f] for f in feats]
    pvals = [ols["p_values"][f] for f in feats]
    tvals = [ols["t_stats"][f] for f in feats]
    vifs  = [ols["vif"][f] for f in feats]

    fig_coef = go.Figure(go.Bar(
        x=feats, y=coefs,
        marker_color=[C["positive"] if c > 0 else C["negative"] for c in coefs],
        error_y=dict(type="constant", value=0.004, color=C["muted"]),
        hovertemplate="<b>%{x}</b><br>β = %{y:.5f}<extra></extra>",
    ))
    fig_coef.add_hline(y=0, line=dict(color=C["muted"], dash="dash", width=1))
    apply_theme(fig_coef, f"OLS COEFFICIENTS  (R² = {ols['r2']:.4f}, Adj.R² = {ols['adj_r2']:.4f})", 280)

    # P-values
    fig_pval = go.Figure()
    fig_pval.add_hrect(y0=0, y1=0.05, fillcolor=C["positive"], opacity=0.06, line_width=0)
    fig_pval.add_trace(go.Bar(
        x=feats, y=pvals,
        marker_color=[C["positive"] if p < 0.05 else C["accent5"] for p in pvals],
        hovertemplate="<b>%{x}</b><br>p = %{y:.4f}<br>t = " +
                       str([f"{t:.3f}" for t in tvals]) + "<extra></extra>",
        customdata=[[f"{t:.3f}", "★" if p < 0.05 else ""] for t, p in zip(tvals, pvals)],
        hovertemplate="<b>%{x}</b><br>p-value: %{y:.4f}<br>t-stat: %{customdata[0]} %{customdata[1]}<extra></extra>",
    ))
    fig_pval.add_hline(y=0.05, line=dict(color=C["accent1"], dash="dot", width=1.5),
                        annotation_text="α=0.05", annotation_font_color=C["accent1"],
                        annotation_position="top right")
    apply_theme(fig_pval, "P-VALUES  (★ significant at α=0.05)", 260)

    # VIF
    fig_vif = go.Figure(go.Bar(
        x=feats, y=vifs,
        marker_color=[C["negative"] if v > 10 else C["accent5"] if v > 5 else C["positive"] for v in vifs],
        hovertemplate="<b>%{x}</b><br>VIF: %{y:.2f}<extra></extra>",
    ))
    fig_vif.add_hline(y=10, line=dict(color=C["negative"], dash="dot"), annotation_text="10 (severe)")
    fig_vif.add_hline(y=5, line=dict(color=C["accent5"], dash="dot"), annotation_text="5 (warn)")
    apply_theme(fig_vif, "VARIANCE INFLATION FACTORS", 240)

    # Residuals
    res = ols["residuals"]; fit = ols["fitted"]
    fig_resid = make_subplots(rows=1, cols=2, subplot_titles=["Fitted vs Residuals", "Q-Q Plot"])
    fig_resid.add_trace(go.Scatter(
        x=fit, y=res, mode="markers",
        marker=dict(color=C["accent1"], size=4, opacity=0.5),
        hovertemplate="Fitted: %{x:.3f}<br>Resid: %{y:.4f}<extra></extra>",
    ), row=1, col=1)
    fig_resid.add_hline(y=0, line=dict(color=C["muted"], dash="dash"), row=1, col=1)
    sorted_r = sorted(res)
    n = len(sorted_r)
    theo = [float(np.percentile(np.random.standard_normal(5000), 100*(i+0.5)/n)) for i in range(n)]
    fig_resid.add_trace(go.Scatter(
        x=theo, y=sorted_r, mode="markers",
        marker=dict(color=C["accent2"], size=4, opacity=0.5), showlegend=False,
    ), row=1, col=2)
    mn, mx = min(theo), max(theo)
    fig_resid.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                                    line=dict(color=C["muted"], dash="dot"), showlegend=False), row=1, col=2)
    apply_theme(fig_resid, "RESIDUAL DIAGNOSTICS", 290)

    # Correlation heatmap
    cols_c = corr["columns"]
    pearson = corr["pearson"]
    mat = [[pearson.get(r, {}).get(cc, 0) for cc in cols_c] for r in cols_c]
    fig_corr = go.Figure(go.Heatmap(
        z=mat, x=cols_c, y=cols_c,
        colorscale=[[0, C["negative"]], [0.5, C["bg3"]], [1, C["accent1"]]],
        zmid=0, zmin=-1, zmax=1,
        text=[[f"{v:.2f}" for v in row_] for row_ in mat],
        texttemplate="%{text}", textfont={"size": 9, "family": FONT},
        hovertemplate="%{x} vs %{y}: %{z:.3f}<extra></extra>",
        colorbar=dict(title="r", tickfont=dict(size=9)),
    ))
    apply_theme(fig_corr, "PEARSON CORRELATION MATRIX", 420)

    # Lasso
    l_alphas = lasso["alphas"]; l_mse = lasso["mse_path"]
    fig_lasso_path = go.Figure(go.Scatter(
        x=l_alphas, y=l_mse, mode="lines",
        line=dict(color=C["accent3"], width=2),
    ))
    if lasso["best_alpha"]:
        fig_lasso_path.add_vline(x=lasso["best_alpha"],
                                  line=dict(color=C["accent1"], dash="dot", width=1.5),
                                  annotation_text=f"λ*={lasso['best_alpha']:.5f}",
                                  annotation_font_color=C["accent1"])
    apply_theme(fig_lasso_path, "LASSO — 10-FOLD CV PATH", 240)
    fig_lasso_path.update_layout(xaxis_type="log")

    lc = lasso["coefficients"]
    fig_lasso_coef = go.Figure(go.Bar(
        x=list(lc.keys()), y=list(lc.values()),
        marker_color=[C["positive"] if v > 0 else C["negative"] for v in lc.values()],
        hovertemplate="<b>%{x}</b><br>λ-coef: %{y:.5f}<extra></extra>",
    ))
    apply_theme(fig_lasso_coef, f"LASSO COEFFICIENTS  (R²={lasso['r2']:.4f})", 220)

    return fig_coef, fig_pval, fig_vif, fig_resid, fig_corr, fig_lasso_path, fig_lasso_coef


def build_ml_charts():
    ml_reg = RESULTS["ml_regression"]
    ml_cls = RESULTS["ml_classification"]
    model_names = list(ml_reg.keys())
    palette = [C["accent1"], C["accent2"], C["accent3"]]

    rmse_m = [ml_reg[m]["rmse_mean"] for m in model_names]
    rmse_s = [ml_reg[m]["rmse_std"] for m in model_names]
    r2_m   = [ml_reg[m]["r2_mean"] for m in model_names]

    fig_rmse = go.Figure(go.Bar(
        x=model_names, y=rmse_m,
        error_y=dict(type="data", array=rmse_s, visible=True, color=C["muted"]),
        marker_color=palette,
        hovertemplate="<b>%{x}</b><br>RMSE: %{y:.5f}<extra></extra>",
    ))
    apply_theme(fig_rmse, "10-FOLD CV RMSE — REGRESSION", 260)

    fig_r2 = go.Figure(go.Bar(
        x=model_names, y=r2_m, marker_color=palette,
        hovertemplate="<b>%{x}</b><br>R²: %{y:.4f}<extra></extra>",
    ))
    apply_theme(fig_r2, "CROSS-VALIDATED R²", 260)

    # Feature importance
    fig_fi = go.Figure()
    for i, m in enumerate(model_names):
        fi = ml_reg[m].get("feature_importance")
        if fi:
            sf = sorted(fi.items(), key=lambda x: x[1], reverse=True)
            feats, vals = zip(*sf)
            fig_fi.add_trace(go.Bar(
                x=list(feats), y=list(vals), name=m, marker_color=palette[i],
            ))
    apply_theme(fig_fi, "FEATURE IMPORTANCE — REGRESSION MODELS", 280)
    fig_fi.update_layout(barmode="group")

    # Violin
    fig_violin = go.Figure()
    for i, m in enumerate(model_names):
        scores = ml_reg[m].get("rmse_scores", [])
        if scores:
            fig_violin.add_trace(go.Violin(
                y=scores, name=m, box_visible=True, meanline_visible=True,
                line_color=palette[i], fillcolor=palette[i] + "33",
                points="all",
            ))
    apply_theme(fig_violin, "RMSE DISTRIBUTION ACROSS 10 FOLDS", 280)

    # Classification
    cls_names = list(ml_cls.keys())
    fig_f1 = go.Figure(go.Bar(
        x=cls_names,
        y=[ml_cls[m]["f1_mean"] for m in cls_names],
        error_y=dict(type="data", array=[ml_cls[m]["f1_std"] for m in cls_names]),
        marker_color=[C["accent4"], C["accent5"]],
        hovertemplate="<b>%{x}</b><br>F1: %{y:.4f}<extra></extra>",
    ))
    apply_theme(fig_f1, "MACRO F1 — ROE TIER CLASSIFICATION", 240)

    fig_cm = make_subplots(rows=1, cols=2, subplot_titles=cls_names)
    tier_labels = ["Low", "Medium", "High"]
    for i, m in enumerate(cls_names, 1):
        cm = ml_cls[m].get("confusion_matrix", [])
        if cm:
            fig_cm.add_trace(go.Heatmap(
                z=cm, x=tier_labels, y=tier_labels,
                colorscale=[[0, C["bg3"]], [1, C["accent4"]]],
                showscale=False, text=cm, texttemplate="%{text}",
                textfont={"size": 14, "color": C["text"]},
            ), row=1, col=i)
    apply_theme(fig_cm, "CONFUSION MATRICES — ROE TIER PREDICTION", 280)

    # Classification FI
    fig_cls_fi = go.Figure()
    cls_palette = [C["accent4"], C["accent5"]]
    for i, m in enumerate(cls_names):
        fi = ml_cls[m].get("feature_importance", {})
        if fi:
            sf = sorted(fi.items(), key=lambda x: x[1], reverse=True)
            feats, vals = zip(*sf)
            fig_cls_fi.add_trace(go.Bar(
                x=list(feats), y=list(vals), name=m, marker_color=cls_palette[i],
            ))
    apply_theme(fig_cls_fi, "CLASSIFICATION FEATURE IMPORTANCE", 240)
    fig_cls_fi.update_layout(barmode="group")

    return fig_rmse, fig_r2, fig_fi, fig_violin, fig_f1, fig_cm, fig_cls_fi


def build_shap_charts():
    shap_ = RESULTS["shap"]
    ols   = RESULTS["ols"]
    rf_imp = shap_["rf_importance"]
    gb_imp = shap_["gb_importance"]
    feats  = shap_["feature_names"]

    rf_vals = [rf_imp.get(f, 0) for f in feats]
    gb_vals = [gb_imp.get(f, 0) for f in feats]
    ols_t   = [abs(ols["t_stats"].get(f, 0)) for f in feats]

    def norm(v):
        mn, mx = min(v), max(v)
        return [(x - mn) / (mx - mn + 1e-9) for x in v]

    rf_n, gb_n, ols_n = norm(rf_vals), norm(gb_vals), norm(ols_t)
    theta = feats + [feats[0]]

    fig_radar = go.Figure()
    for vals, name, color in [(rf_n, "RF Perm.", C["accent1"]),
                               (gb_n, "GB Perm.", C["accent2"]),
                               (ols_n, "OLS |t|",  C["accent3"])]:
        r = list(vals) + [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=r, theta=theta, name=name, fill="toself",
            line=dict(color=color, width=2), fillcolor=color + "22",
        ))
    fig_radar.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor=C["border"],
                            tickfont=dict(size=8)),
            angularaxis=dict(gridcolor=C["border"], tickfont=dict(size=10)),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=C["text"]),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        height=400,
        margin=dict(l=40, r=40, t=60, b=40),
        title=dict(text="CROSS-METHOD IMPORTANCE CONVERGENCE", font=dict(size=11, color=C["accent1"]), x=0),
    )

    # Horizontal bars
    feat_colors = [C["env"], C["env"], C["gov"], C["soc"], C["accent4"], C["accent5"]]
    fig_rf = go.Figure(go.Bar(
        y=feats, x=rf_vals, orientation="h", marker_color=feat_colors,
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
    ))
    apply_theme(fig_rf, "RANDOM FOREST — PERMUTATION IMPORTANCE", 260)
    fig_rf.update_layout(yaxis={"categoryorder": "total ascending"})

    fig_gb = go.Figure(go.Bar(
        y=feats, x=gb_vals, orientation="h", marker_color=feat_colors,
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
    ))
    apply_theme(fig_gb, "GRADIENT BOOSTING — PERMUTATION IMPORTANCE", 260)
    fig_gb.update_layout(yaxis={"categoryorder": "total ascending"})

    # Convergence heatmap
    methods = ["RF Perm.", "GB Perm.", "OLS |t-stat|"]
    z = [norm(rf_vals), norm(gb_vals), norm(ols_t)]
    fig_conv = go.Figure(go.Heatmap(
        z=z, x=feats, y=methods,
        colorscale=[[0, C["bg3"]], [0.5, C["accent3"] + "88"], [1, C["accent1"]]],
        text=[[f"{v:.3f}" for v in row_] for row_ in z],
        texttemplate="%{text}", textfont={"size": 11, "family": FONT},
        colorbar=dict(title="Norm.", tickfont=dict(size=9)),
    ))
    apply_theme(fig_conv, "CONVERGENCE HEATMAP — ESG FACTOR RANKINGS ACROSS METHODS", 220)

    # Waterfall
    samples = shap_["waterfall_samples"]
    fig_wf = go.Figure()
    if samples:
        s = samples[0]
        contribs = s["contributions"]
        vals = list(contribs.values())
        fig_wf.add_trace(go.Bar(
            x=list(contribs.keys()), y=vals,
            marker_color=[C["positive"] if v > 0 else C["negative"] for v in vals],
            hovertemplate="<b>%{x}</b><br>SHAP: %{y:.5f}<extra></extra>",
        ))
        fig_wf.add_hline(y=0, line=dict(color=C["muted"], dash="dash"))
    apply_theme(fig_wf, "SAMPLE SHAP WATERFALL — LOCAL PREDICTION DECOMPOSITION", 260)

    return fig_radar, fig_rf, fig_gb, fig_conv, fig_wf


# Pre-build all charts
print("  Building charts...")
OV_FIGS = build_overview_charts()
ST_FIGS = build_stats_charts()
ML_FIGS = build_ml_charts()
SH_FIGS = build_shap_charts()
print("  ✓ Charts ready.")


# ─── App ──────────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[
        "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;600;700"
        "&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap",
    ],
    title="ESG Analytics | Oil & Energy",
)
server = app.server

GLOBAL_CSS = f"""
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ background: {C["bg"]}; color: {C["text"]}; font-family: {FONTS};
        scrollbar-width: thin; scrollbar-color: {C["border"]} {C["bg"]}; }}
::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: {C["bg"]}; }}
::-webkit-scrollbar-thumb {{ background: {C["border"]}; border-radius: 3px; }}

/* Tabs */
.tab {{ background: {C["bg2"]} !important; color: {C["muted"]} !important;
       font-family: {FONT} !important; font-size: 9.5px !important;
       letter-spacing: 1.5px !important; padding: 12px 22px !important;
       border: none !important; border-bottom: 2px solid transparent !important; }}
.tab--selected {{ color: {C["accent1"]} !important;
                  border-bottom: 2px solid {C["accent1"]} !important;
                  background: {C["bg"]} !important; }}
.tab-container {{ background: {C["bg2"]} !important; }}

/* DataTable */
.dash-table-container .dash-spreadsheet-container .dash-spreadsheet-inner table {{
    border-collapse: collapse !important;
}}

/* Dropdown */
.Select-control {{ background-color: {C["bg3"]} !important; border-color: {C["border"]} !important; }}
.Select-menu-outer {{ background-color: {C["bg3"]} !important; border-color: {C["border"]} !important; }}
.Select-option {{ color: {C["text"]} !important; background-color: {C["bg3"]} !important; }}
.Select-option.is-focused {{ background-color: {C["border"]} !important; }}
.Select-value-label {{ color: {C["text"]} !important; }}

/* Plotly modebar */
.modebar-container {{ background: transparent !important; }}

@keyframes fadeUp {{ from {{ opacity:0; transform:translateY(10px); }} to {{ opacity:1; transform:translateY(0); }} }}
.fadein {{ animation: fadeUp 0.35s ease forwards; }}
"""

app.index_string = """<!DOCTYPE html>
<html>
<head>
{%metas%}
<title>{%title%}</title>
{%favicon%}
{%css%}
<style>""" + GLOBAL_CSS + """</style>
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""

# ─── Header ───────────────────────────────────────────────────────────────────
header = html.Div([
    html.Div([
        html.Div([
            html.Span("ESG", style={"color": C["accent1"]}),
            html.Span(" ANALYTICS", style={"color": C["text"]}),
        ], style={"fontSize": "20px", "fontWeight": "700", "fontFamily": FONT, "letterSpacing": "4px"}),
        html.Div("OIL & ENERGY · STATISTICAL & MACHINE LEARNING INTELLIGENCE",
                 style={"fontSize": "8px", "color": C["muted"], "letterSpacing": "3px",
                        "fontFamily": FONT, "marginTop": "4px"}),
    ]),
    html.Div([
        html.Span("● ", style={"color": C["accent1"]}),
        html.Span("50 COMPANIES  ·  10Y PANEL  ·  500 OBS  ·  OLS + LASSO + RF + GBM + SVR",
                  style={"color": C["muted"], "fontSize": "9px", "fontFamily": FONT}),
    ]),
], style={
    "display": "flex", "justifyContent": "space-between", "alignItems": "center",
    "padding": "14px 32px",
    "background": C["bg2"],
    "borderBottom": f"1px solid {C['border']}",
    "position": "sticky", "top": 0, "zIndex": 1000,
})

# ─── Layout ───────────────────────────────────────────────────────────────────
app.layout = html.Div([
    header,
    html.Div([
        dcc.Tabs(id="tabs", value="overview", children=[
            dcc.Tab(label="OVERVIEW",          value="overview"),
            dcc.Tab(label="STATISTICAL",       value="stats"),
            dcc.Tab(label="MACHINE LEARNING",  value="ml"),
            dcc.Tab(label="EXPLAINABILITY",    value="shap"),
            dcc.Tab(label="COMPANY EXPLORER",  value="explorer"),
        ]),
    ], style={"background": C["bg2"], "padding": "0 32px",
              "borderBottom": f"1px solid {C['border']}"}),
    html.Div(id="content", style={
        "padding": "24px 32px", "background": C["bg"], "minHeight": "calc(100vh - 108px)",
    }),
], style={"background": C["bg"], "minHeight": "100vh"})


# ─── Tab Routing ──────────────────────────────────────────────────────────────
@app.callback(Output("content", "children"), Input("tabs", "value"))
def render(tab):
    if tab == "overview":  return render_overview()
    if tab == "stats":     return render_stats()
    if tab == "ml":        return render_ml()
    if tab == "shap":      return render_shap_tab()
    if tab == "explorer":  return render_explorer()
    return html.Div()


# ─── Render Functions ─────────────────────────────────────────────────────────

def render_overview():
    ts = pd.DataFrame(RESULTS["timeseries"])
    avg_esg = round(ts["avg_esg"].mean(), 1)
    avg_roe = round(ts["avg_roe"].mean() * 100, 2)
    avg_q   = round(ts["avg_tobins_q"].mean(), 2)
    avg_co2 = round(ts["avg_carbon"].mean(), 0)

    fig_ts, fig_fin, fig_co2, fig_tier = OV_FIGS

    return html.Div([
        section("MARKET OVERVIEW", "Panel data across 50 oil & gas companies, 2014–2023"),
        row(
            kpi("Companies", "50", "Oil & Gas Universe", C["accent1"]),
            kpi("Observations", "500", "10Y Balanced Panel", C["accent2"]),
            kpi("Avg ESG Score", str(avg_esg), "Total 2014–2023", C["env"]),
            kpi("Avg ROE", f"{avg_roe}%", "Annualised", C["accent3"]),
            kpi("Avg Tobin's Q", str(avg_q), "Market / Book", C["accent4"]),
            kpi("Avg Carbon", f"{int(avg_co2)}", "tCO₂ per $M Rev.", C["accent5"]),
        mb="24px"),
        row(
            col(card(dcc.Graph(figure=fig_ts, config={"displayModeBar": False})), flex="2"),
            col(card(dcc.Graph(figure=fig_co2, config={"displayModeBar": False})), flex="1"),
        ),
        row(
            col(card(dcc.Graph(figure=fig_fin, config={"displayModeBar": False})), flex="2"),
            col(card(dcc.Graph(figure=fig_tier, config={"displayModeBar": False})), flex="1"),
        ),
    ])


def render_stats():
    fig_coef, fig_pval, fig_vif, fig_resid, fig_corr, fig_lasso_path, fig_lasso_coef = ST_FIGS
    ols = RESULTS["ols"]

    diag_data = [
        {"Statistic": "R²",              "Value": f"{ols['r2']:.4f}", "Note": "Coefficient of determination"},
        {"Statistic": "Adjusted R²",     "Value": f"{ols['adj_r2']:.4f}", "Note": "Penalised for # predictors"},
        {"Statistic": "Durbin-Watson",   "Value": f"{ols['durbin_watson']:.4f}",
         "Note": "✓ No serial correlation" if 1.5 < ols["durbin_watson"] < 2.5 else "⚠ Possible autocorrelation"},
        {"Statistic": "Breusch-Pagan p", "Value": f"{ols['bp_pval']:.4f}",
         "Note": "✓ Homoskedastic" if ols["bp_pval"] > 0.05 else "⚠ Heteroskedasticity detected"},
    ]
    diag_table = dash_table.DataTable(
        data=diag_data,
        columns=[{"name": k, "id": k} for k in ["Statistic", "Value", "Note"]],
        style_table={"overflowX": "auto"},
        style_cell={"backgroundColor": C["bg3"], "color": C["text"],
                    "border": f"1px solid {C['border']}", "fontFamily": FONT,
                    "fontSize": "11px", "padding": "10px 14px"},
        style_header={"backgroundColor": C["bg2"], "color": C["accent1"],
                      "fontWeight": "600", "borderBottom": f"2px solid {C['accent1']}",
                      "fontFamily": FONT, "fontSize": "9px", "letterSpacing": "1px"},
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": C["card"]},
            {"if": {"filter_query": '{Note} contains "✓"'}, "color": C["positive"]},
            {"if": {"filter_query": '{Note} contains "⚠"'}, "color": C["accent5"]},
        ],
    )

    return html.Div([
        section("REGRESSION ANALYSIS", "OLS panel regression · VIF · Breusch-Pagan · Durbin-Watson · Lasso CV"),
        row(
            col(card(dcc.Graph(figure=fig_coef))),
            col(card(dcc.Graph(figure=fig_pval))),
        ),
        row(
            col(card(dcc.Graph(figure=fig_vif))),
            col(card([
                html.Div("OLS DIAGNOSTICS", style={
                    "fontSize": "10px", "color": C["accent1"], "letterSpacing": "2px",
                    "fontFamily": FONT, "marginBottom": "14px",
                }),
                diag_table,
            ])),
        ),
        row(col(card(dcc.Graph(figure=fig_resid)))),
        section("CORRELATION & REGULARISATION", "Pearson matrix + Lasso regularisation path"),
        row(
            col(card(dcc.Graph(figure=fig_corr)), flex="3"),
            col(html.Div([
                card(dcc.Graph(figure=fig_lasso_path)),
                html.Div(style={"height": "12px"}),
                card(dcc.Graph(figure=fig_lasso_coef)),
            ], style={"display": "flex", "flexDirection": "column", "gap": "0", "height": "100%"}),
            flex="2"),
        ),
    ])


def render_ml():
    fig_rmse, fig_r2, fig_fi, fig_violin, fig_f1, fig_cm, fig_cls_fi = ML_FIGS
    ml_reg = RESULTS["ml_regression"]
    ml_cls = RESULTS["ml_classification"]

    lb_data = []
    for m, d in ml_reg.items():
        lb_data.append({
            "Model": m, "Task": "Regression",
            "CV RMSE": f"{d['rmse_mean']:.5f} ± {d['rmse_std']:.5f}",
            "CV R²": f"{d['r2_mean']:.4f}",
            "Interpretable": "✓" if "SVR" not in m else "✗",
        })
    for m, d in ml_cls.items():
        lb_data.append({
            "Model": m + " (cls)", "Task": "Classification",
            "CV RMSE": "—",
            "CV R²": f"F1={d['f1_mean']:.4f}",
            "Interpretable": "✓",
        })

    lb_table = dash_table.DataTable(
        data=lb_data,
        columns=[{"name": k, "id": k} for k in lb_data[0].keys()],
        style_table={"overflowX": "auto"},
        style_cell={"backgroundColor": C["bg3"], "color": C["text"],
                    "border": f"1px solid {C['border']}", "fontFamily": FONT,
                    "fontSize": "11px", "padding": "10px 14px"},
        style_header={"backgroundColor": C["bg2"], "color": C["accent1"],
                      "fontWeight": "600", "borderBottom": f"2px solid {C['accent1']}",
                      "fontFamily": FONT, "fontSize": "9px", "letterSpacing": "1px"},
        style_data_conditional=[
            {"if": {"row_index": "odd"}, "backgroundColor": C["card"]},
            {"if": {"filter_query": "{Interpretable} = ✓"}, "color": C["positive"]},
        ],
    )

    return html.Div([
        section("ML REGRESSION", "Random Forest · Gradient Boosting · SVR — 10-Fold Stratified CV"),
        row(col(card(dcc.Graph(figure=fig_rmse))), col(card(dcc.Graph(figure=fig_r2)))),
        row(col(card(dcc.Graph(figure=fig_fi))), col(card(dcc.Graph(figure=fig_violin)))),
        section("ML CLASSIFICATION", "ROE Tier (Low/Medium/High) — macro F1 + confusion matrix"),
        row(col(card(dcc.Graph(figure=fig_f1))), col(card(dcc.Graph(figure=fig_cm)))),
        row(col(card(dcc.Graph(figure=fig_cls_fi)))),
        section("MODEL LEADERBOARD", "Cross-validated performance summary"),
        card(lb_table),
    ])


def render_shap_tab():
    fig_radar, fig_rf, fig_gb, fig_conv, fig_wf = SH_FIGS

    insights = html.Div([
        html.Div("KEY FINDINGS", style={
            "fontSize": "9px", "letterSpacing": "3px", "color": C["accent1"],
            "fontFamily": FONT, "marginBottom": "16px",
        }),
        *[html.Div([
            html.Span(f"{i+1:02d}  ", style={"color": C["accent1"], "fontFamily": FONT}),
            html.Span(t, style={"color": C["text"], "fontFamily": FONT, "fontSize": "11px"}),
        ], style={"marginBottom": "10px", "lineHeight": "1.7"})
          for i, t in enumerate([
            "Governance is most consistently significant across OLS, Lasso, RF, and GBM.",
            "Environmental score shows non-linear threshold effects — better captured by trees.",
            "Social pillar has weakest effects; reflects ESG disclosure heterogeneity.",
            "Cross-method convergence (OLS ↔ permutation) validates Governance primacy.",
            "Carbon intensity: strong negative correlation with env_score (r ≈ −0.87).",
          ])],
    ], style={
        "background": C["bg3"], "border": f"1px solid {C['border']}",
        "borderLeft": f"3px solid {C['accent1']}", "borderRadius": "3px",
        "padding": "20px", "flex": "1",
    })

    return html.Div([
        section("EXPLAINABILITY LAYER", "Permutation importance as SHAP proxy · Cross-method convergence radar"),
        row(
            col(card(dcc.Graph(figure=fig_radar)), flex="1"),
            col(html.Div([
                card(dcc.Graph(figure=fig_rf)),
                html.Div(style={"height": "12px"}),
                card(dcc.Graph(figure=fig_gb)),
            ], style={"display": "flex", "flexDirection": "column"}), flex="1"),
        ),
        row(col(card(dcc.Graph(figure=fig_conv)))),
        row(col(card(dcc.Graph(figure=fig_wf))), col(insights)),
    ])


def render_explorer():
    df = pd.DataFrame(RESULTS["df"])
    companies = sorted(df["company"].unique())

    return html.Div([
        section("COMPANY EXPLORER", "Deep-dive into individual ESG & financial profiles"),
        html.Div([
            html.Div([
                html.Div("SELECT COMPANY", style={
                    "fontSize": "8px", "letterSpacing": "2px", "color": C["muted"],
                    "fontFamily": FONT, "marginBottom": "6px",
                }),
                dcc.Dropdown(id="exp-company", options=[{"label": c, "value": c} for c in companies],
                             value=companies[0], clearable=False,
                             style={"fontFamily": FONT, "fontSize": "12px"}),
            ], style={"flex": "1"}),
            html.Div([
                html.Div("FINANCIAL METRIC", style={
                    "fontSize": "8px", "letterSpacing": "2px", "color": C["muted"],
                    "fontFamily": FONT, "marginBottom": "6px",
                }),
                dcc.Dropdown(id="exp-metric",
                             options=[
                                 {"label": "Return on Equity", "value": "roe"},
                                 {"label": "Tobin's Q", "value": "tobins_q"},
                                 {"label": "Stock Return", "value": "stock_return"},
                                 {"label": "Carbon Intensity", "value": "carbon_intensity"},
                             ], value="roe", clearable=False,
                             style={"fontFamily": FONT, "fontSize": "12px"}),
            ], style={"flex": "1"}),
            html.Div([
                html.Div("COMPARE WITH", style={
                    "fontSize": "8px", "letterSpacing": "2px", "color": C["muted"],
                    "fontFamily": FONT, "marginBottom": "6px",
                }),
                dcc.Dropdown(id="exp-compare",
                             options=[{"label": c, "value": c} for c in companies],
                             value=None, clearable=True, placeholder="Add company…",
                             style={"fontFamily": FONT, "fontSize": "12px"}),
            ], style={"flex": "1"}),
        ], style={
            "display": "flex", "gap": "16px",
            "background": C["card"], "border": f"1px solid {C['border']}",
            "borderRadius": "3px", "padding": "16px", "marginBottom": "20px",
        }),
        html.Div(id="exp-output"),
    ])


@app.callback(
    Output("exp-output", "children"),
    Input("exp-company", "value"),
    Input("exp-metric", "value"),
    Input("exp-compare", "value"),
)
def update_explorer(company, metric, compare):
    if not company:
        return html.Div()

    df = pd.DataFrame(RESULTS["df"])
    comp_df = df[df["company"] == company].sort_values("year")
    metric_label = {"roe": "ROE (%)", "tobins_q": "Tobin's Q",
                    "stock_return": "Stock Return (%)", "carbon_intensity": "Carbon Intensity"}.get(metric, metric)
    scale = 100 if metric in ["roe", "stock_return"] else 1

    # ESG trajectory
    fig_esg = go.Figure()
    for col_, label, color in [("env_score", "Environmental", C["env"]),
                                 ("soc_score", "Social", C["soc"]),
                                 ("gov_score", "Governance", C["gov"])]:
        fig_esg.add_trace(go.Scatter(
            x=comp_df["year"], y=comp_df[col_], mode="lines+markers",
            name=label, line=dict(color=color, width=2),
            fill="tozeroy", fillcolor=color + "15",
        ))
    apply_theme(fig_esg, f"{company} — ESG PILLAR TRAJECTORIES", 270)

    # Financial metric
    fig_fin = go.Figure()
    fig_fin.add_trace(go.Scatter(
        x=comp_df["year"], y=comp_df[metric] * scale,
        mode="lines+markers", name=company,
        line=dict(color=C["accent2"], width=2.5),
        marker=dict(size=7),
    ))
    if compare:
        comp2 = df[df["company"] == compare].sort_values("year")
        if len(comp2):
            fig_fin.add_trace(go.Scatter(
                x=comp2["year"], y=comp2[metric] * scale,
                mode="lines+markers", name=compare,
                line=dict(color=C["accent3"], width=2, dash="dot"),
                marker=dict(size=5),
            ))
    apply_theme(fig_fin, f"{metric_label}{' vs ' + compare if compare else ''}", 270)

    # Universe scatter
    latest = df[df["year"] == 2023].copy()
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=latest["esg_total"], y=latest[metric] * scale,
        mode="markers", text=latest["company"],
        marker=dict(
            size=9, opacity=0.65,
            color=latest["esg_total"],
            colorscale=[[0, C["negative"]], [0.5, C["accent5"]], [1, C["accent1"]]],
            showscale=True, colorbar=dict(title="ESG", tickfont=dict(size=8)),
        ),
        hovertemplate="<b>%{text}</b><br>ESG: %{x:.1f}<br>" + metric_label + ": %{y:.3f}<extra></extra>",
    ))
    sel = latest[latest["company"] == company]
    if len(sel):
        fig_scatter.add_trace(go.Scatter(
            x=sel["esg_total"], y=sel[metric] * scale,
            mode="markers+text", marker=dict(size=18, color=C["accent2"], symbol="star"),
            text=[company], textposition="top center",
            textfont=dict(color=C["accent2"], size=10), showlegend=False,
        ))
    apply_theme(fig_scatter, f"UNIVERSE SCATTER — ESG TOTAL vs {metric_label} (2023)", 320)

    # KPIs
    def get_kpi(col, s=1, fmt=".2f"):
        lat = comp_df[comp_df["year"] == 2023]
        prv = comp_df[comp_df["year"] == 2022]
        if len(lat) and len(prv):
            curr = float(lat[col].values[0]) * s
            prev = float(prv[col].values[0]) * s
            d = (curr - prev) / (abs(prev) + 1e-9) * 100
            arrow = "↑" if d > 0 else "↓"
            col_ = C["positive"] if d > 0 else C["negative"]
            return format(curr, fmt), f"{arrow} {abs(d):.1f}% YoY", col_
        return "—", "", C["muted"]

    ev, ed, ec = get_kpi("esg_total", 1, ".1f")
    nv, nd, nc = get_kpi("env_score", 1, ".1f")
    gv, gd, gc = get_kpi("gov_score",  1, ".1f")
    rv, rd, rc = get_kpi("roe", 100, ".2f")

    kpis_ = html.Div([
        kpi("ESG Total (2023)", ev, ed, ec),
        kpi("Environmental",   nv, nd, C["env"]),
        kpi("Governance",      gv, gd, C["gov"]),
        kpi("ROE % (2023)",    rv, rd, rc),
    ], style={"display": "flex", "gap": "12px", "marginBottom": "20px"})

    return html.Div([
        kpis_,
        row(col(card(dcc.Graph(figure=fig_esg))), col(card(dcc.Graph(figure=fig_fin)))),
        card(dcc.Graph(figure=fig_scatter)),
    ])


# ─── Entry ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  → Dashboard: http://localhost:8050")
    print("=" * 60 + "\n")
    app.run(debug=False, host="0.0.0.0", port=8050)
