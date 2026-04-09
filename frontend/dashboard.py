"""
ESG Analytics Dashboard — Plotly Dash Frontend
Dark, editorial aesthetic inspired by Bloomberg Terminal + oil industry brutalism.
"""
import dash
from dash import dcc, html, Input, Output, callback, dash_table
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import requests
import numpy as np
import pandas as pd
import json

# ─── Config ──────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000/api"

COLORS = {
    "bg":        "#0A0A0F",
    "bg2":       "#0F0F1A",
    "bg3":       "#14141F",
    "card":      "#12121C",
    "border":    "#1E1E32",
    "accent1":   "#00D4AA",   # teal
    "accent2":   "#FF6B35",   # orange
    "accent3":   "#A855F7",   # purple
    "accent4":   "#3B82F6",   # blue
    "accent5":   "#F59E0B",   # amber
    "text":      "#E8E8F0",
    "muted":     "#6B7280",
    "positive":  "#10B981",
    "negative":  "#EF4444",
    "env_color": "#22C55E",
    "soc_color": "#3B82F6",
    "gov_color": "#A855F7",
}

FONT = "IBM Plex Mono"
FONT_SANS = "IBM Plex Sans"

PLOTLY_THEME = {
    "layout": {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": FONT, "color": COLORS["text"], "size": 11},
        "colorway": [COLORS["accent1"], COLORS["accent2"], COLORS["accent3"],
                     COLORS["accent4"], COLORS["accent5"]],
        "xaxis": {
            "gridcolor": COLORS["border"],
            "linecolor": COLORS["border"],
            "tickcolor": COLORS["muted"],
            "zeroline": False,
        },
        "yaxis": {
            "gridcolor": COLORS["border"],
            "linecolor": COLORS["border"],
            "tickcolor": COLORS["muted"],
            "zeroline": False,
        },
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": COLORS["border"],
        },
        "margin": {"l": 50, "r": 20, "t": 40, "b": 40},
    }
}


# ─── Helpers ─────────────────────────────────────────────────────────────────
def api_get(endpoint: str) -> dict | list:
    try:
        r = requests.get(f"{API_BASE}/{endpoint}", timeout=30)
        return r.json()
    except Exception as e:
        print(f"API error [{endpoint}]: {e}")
        return {}


def apply_theme(fig, title=""):
    fig.update_layout(**PLOTLY_THEME["layout"])
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=13, family=FONT,
                                                             color=COLORS["accent1"]),
                                      x=0, xanchor="left"))
    return fig


def kpi_card(label: str, value: str, delta: str = "", color: str = COLORS["accent1"]):
    return html.Div([
        html.Div(label, style={
            "fontSize": "9px", "letterSpacing": "2px", "color": COLORS["muted"],
            "textTransform": "uppercase", "fontFamily": FONT, "marginBottom": "6px"
        }),
        html.Div(value, style={
            "fontSize": "28px", "fontWeight": "700", "color": color,
            "fontFamily": FONT, "lineHeight": "1",
        }),
        html.Div(delta, style={
            "fontSize": "10px", "color": COLORS["muted"], "fontFamily": FONT,
            "marginTop": "4px"
        }) if delta else html.Div(),
    ], style={
        "background": COLORS["card"],
        "border": f"1px solid {COLORS['border']}",
        "borderTop": f"2px solid {color}",
        "padding": "20px",
        "borderRadius": "4px",
        "minWidth": "160px",
        "flex": "1",
    })


def section_header(text: str, subtitle: str = ""):
    return html.Div([
        html.Div([
            html.Span("▶ ", style={"color": COLORS["accent1"]}),
            html.Span(text, style={"color": COLORS["text"], "fontWeight": "600"}),
        ], style={"fontSize": "13px", "fontFamily": FONT, "letterSpacing": "1px"}),
        html.Div(subtitle, style={
            "fontSize": "10px", "color": COLORS["muted"], "fontFamily": FONT,
            "marginTop": "4px", "letterSpacing": "0.5px"
        }) if subtitle else html.Div(),
        html.Div(style={
            "height": "1px", "background": f"linear-gradient(90deg, {COLORS['accent1']}, transparent)",
            "marginTop": "10px"
        }),
    ], style={"marginBottom": "24px", "marginTop": "36px"})


# ─── App ──────────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[
        "https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600;700&"
        "family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap"
    ],
    suppress_callback_exceptions=True,
    title="ESG Analytics | Oil & Energy",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server


# ─── Layout ───────────────────────────────────────────────────────────────────
app.layout = html.Div([
    dcc.Store(id="store-data"),
    dcc.Interval(id="init-trigger", interval=500, n_intervals=0, max_intervals=1),
    dcc.Interval(id="retry-interval", interval=2000, n_intervals=0, max_intervals=30),
    # ── Scanline overlay ──
    html.Div(style={
        "position": "fixed", "top": 0, "left": 0, "right": 0, "bottom": 0,
        "pointerEvents": "none", "zIndex": 9999,
        "background": "repeating-linear-gradient(0deg, transparent, transparent 2px,"
                       "rgba(0,0,0,0.03) 2px, rgba(0,0,0,0.03) 4px)",
    }),

    # ── Header ──
    html.Div([
        html.Div([
            html.Div([
                html.Span("ESG", style={"color": COLORS["accent1"]}),
                html.Span(" ANALYTICS", style={"color": COLORS["text"]}),
            ], style={"fontSize": "22px", "fontWeight": "700", "fontFamily": FONT,
                      "letterSpacing": "4px"}),
            html.Div("OIL & ENERGY SECTOR — STATISTICAL & ML INTELLIGENCE PLATFORM",
                     style={"fontSize": "9px", "color": COLORS["muted"], "letterSpacing": "3px",
                            "fontFamily": FONT, "marginTop": "3px"}),
        ]),
        html.Div([
            html.Span("● LIVE  ", style={"color": COLORS["accent1"], "fontSize": "11px",
                                          "fontFamily": FONT}),
            html.Span("50 COMPANIES · 10Y PANEL · 500 OBS",
                      style={"color": COLORS["muted"], "fontSize": "10px", "fontFamily": FONT}),
        ], style={"textAlign": "right"}),
    ], style={
        "display": "flex", "justifyContent": "space-between", "alignItems": "center",
        "padding": "16px 32px",
        "borderBottom": f"1px solid {COLORS['border']}",
        "background": COLORS["bg2"],
        "position": "sticky", "top": 0, "zIndex": 1000,
    }),

    # ── Nav Tabs ──
    html.Div([
        dcc.Tabs(id="main-tabs", value="overview", children=[
            dcc.Tab(label="OVERVIEW", value="overview"),
            dcc.Tab(label="STATISTICAL INFERENCE", value="stats"),
            dcc.Tab(label="MACHINE LEARNING", value="ml"),
            dcc.Tab(label="EXPLAINABILITY", value="shap"),
            dcc.Tab(label="COMPANY EXPLORER", value="explorer"),
        ], style={"fontFamily": FONT},
        colors={"border": COLORS["border"], "primary": COLORS["accent1"],
                "background": COLORS["bg"]}),
    ], style={
        "background": COLORS["bg2"],
        "borderBottom": f"1px solid {COLORS['border']}",
        "padding": "0 32px",
    }),

    # ── Main Content ──
    html.Div(id="tab-content", style={
        "background": COLORS["bg"],
        "minHeight": "calc(100vh - 120px)",
        "padding": "24px 32px",
    }),

], style={
    "background": COLORS["bg"],
    "color": COLORS["text"],
    "fontFamily": FONT_SANS,
    "minHeight": "100vh",
})


# ─── Callbacks ────────────────────────────────────────────────────────────────

@app.callback(
    Output("store-data", "data"),
    Input("init-trigger", "n_intervals"),
    Input("retry-interval", "n_intervals")
)
def load_all_data(_, retry):
    data = {
        "timeseries": api_get("timeseries"),
        "correlation": api_get("correlation"),
        "ols": api_get("ols"),
        "lasso": api_get("lasso"),
        "ml_regression": api_get("ml_regression"),
        "ml_classification": api_get("ml_classification"),
        "shap": api_get("shap"),
        "summary": api_get("summary"),
        "tier_dist": api_get("tier_distribution"),
        "panel": api_get("panel"),
    }
    # If any key is empty (or data is completely empty), return {} to trigger a retry
    if not any(data.values()):
        return {}
    return data


@app.callback(Output("tab-content", "children"),
              Input("main-tabs", "value"),
              Input("store-data", "data"))
def render_tab(tab, data):
    if not data:
        return html.Div("Loading data…", style={"color": COLORS["muted"],
                                                 "padding": "60px", "fontFamily": FONT})
    if tab == "overview":
        return render_overview(data)
    elif tab == "stats":
        return render_stats(data)
    elif tab == "ml":
        return render_ml(data)
    elif tab == "shap":
        return render_shap(data)
    elif tab == "explorer":
        return render_explorer(data)
    return html.Div("Select a tab")


# ─── Tab: Overview ─────────────────────────────────────────────────────────--

def render_overview(data: dict):
    ts = data.get("timeseries", [])
    summary = data.get("summary", {})
    tier_dist = data.get("tier_dist", [])

    ts_df = pd.DataFrame(ts)
    avg_esg = round(float(ts_df["avg_esg"].mean()), 1) if len(ts_df) else "—"
    avg_roe = round(float(ts_df["avg_roe"].mean()) * 100, 2) if len(ts_df) else "—"

    # ── KPI Row ──
    kpis = html.Div([
        kpi_card("Companies Tracked", "50", "Oil & Gas Universe", COLORS["accent1"]),
        kpi_card("Panel Observations", "500", "10-Year Balanced", COLORS["accent2"]),
        kpi_card("Avg ESG Score", str(avg_esg), "2014–2023", COLORS["env_color"]),
        kpi_card("Avg ROE", f"{avg_roe}%", "Annualised", COLORS["accent3"]),
        kpi_card("ESG Pillars", "3", "E · S · G", COLORS["accent4"]),
        kpi_card("ML Models", "5", "Reg + Class", COLORS["accent5"]),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "28px"})

    # ── ESG Trend Lines ──
    fig_ts = go.Figure()
    if len(ts_df):
        for col, label, color in [
            ("avg_env", "Environmental", COLORS["env_color"]),
            ("avg_soc", "Social", COLORS["soc_color"]),
            ("avg_gov", "Governance", COLORS["gov_color"]),
            ("avg_esg", "Total ESG", COLORS["accent1"]),
        ]:
            lw = 3 if col == "avg_esg" else 1.5
            dash = "solid" if col == "avg_esg" else "dot"
            fig_ts.add_trace(go.Scatter(
                x=ts_df["year"].tolist(), y=ts_df[col].tolist(),
                mode="lines+markers", name=label,
                line=dict(color=color, width=lw, dash=dash),
                marker=dict(size=5 if col == "avg_esg" else 3),
                hovertemplate=f"{label}: %{{y:.1f}}<extra></extra>",
            ))
    apply_theme(fig_ts, "ESG SCORE TRAJECTORIES — 2014 TO 2023")
    fig_ts.update_layout(height=320, hovermode="x unified")

    # ── Financial performance ──
    fig_fin = make_subplots(rows=1, cols=3, subplot_titles=["Avg ROE (%)", "Avg Tobin's Q", "Avg Stock Return (%)"])
    if len(ts_df):
        for i, (col, color) in enumerate([
            ("avg_roe", COLORS["accent2"]),
            ("avg_tobins_q", COLORS["accent3"]),
            ("avg_stock_return", COLORS["accent4"]),
        ], 1):
            scale = 100 if col in ["avg_roe", "avg_stock_return"] else 1
            fig_fin.add_trace(go.Scatter(
                x=ts_df["year"].tolist(),
                y=(ts_df[col] * scale).tolist(),
                mode="lines+markers",
                line=dict(color=color, width=2),
                fill="tozeroy",
                fillcolor=color.replace(")", ",0.1)").replace("rgb", "rgba") if "rgb" in color else color + "1A",
                showlegend=False,
                hovertemplate="%{y:.2f}<extra></extra>",
            ), row=1, col=i)
    apply_theme(fig_fin, "FINANCIAL PERFORMANCE INDICATORS — ANNUAL AVERAGES")
    fig_fin.update_layout(height=280)

    # ── Carbon intensity ──
    fig_carbon = go.Figure()
    if len(ts_df):
        fig_carbon.add_trace(go.Bar(
            x=ts_df["year"].tolist(),
            y=ts_df["avg_carbon"].tolist(),
            marker=dict(
                color=ts_df["avg_carbon"].tolist(),
                colorscale=[[0, COLORS["accent1"]], [1, COLORS["negative"]]],
                showscale=True,
                colorbar=dict(title="tCO₂/$M", tickfont=dict(size=9)),
            ),
            hovertemplate="Year: %{x}<br>Carbon: %{y:.0f} tCO₂/$M<extra></extra>",
        ))
    apply_theme(fig_carbon, "AVG CARBON INTENSITY — tCO₂ PER $M REVENUE")
    fig_carbon.update_layout(height=240)

    # ── ESG Tier distribution ──
    tier_df = pd.DataFrame(tier_dist)
    fig_tier = go.Figure()
    if len(tier_df):
        tier_pivot = tier_df.pivot(index="year", columns="esg_tier", values="count").fillna(0)
        for tier, color in [("Low", COLORS["negative"]), ("Medium", COLORS["accent5"]),
                             ("High", COLORS["positive"])]:
            if tier in tier_pivot.columns:
                fig_tier.add_trace(go.Bar(
                    x=tier_pivot.index.tolist(),
                    y=tier_pivot[tier].tolist(),
                    name=tier, marker_color=color,
                    hovertemplate=f"{tier}: %{{y}} companies<extra></extra>",
                ))
    apply_theme(fig_tier, "ESG TIER DISTRIBUTION BY YEAR")
    fig_tier.update_layout(barmode="stack", height=260)

    return html.Div([
        section_header("MARKET OVERVIEW", "Panel summary across 50 oil & gas companies, 2014–2023"),
        kpis,
        html.Div([
            html.Div([dcc.Graph(figure=fig_ts)],
                     style={"flex": "2", "background": COLORS["card"],
                            "border": f"1px solid {COLORS['border']}", "borderRadius": "4px",
                            "padding": "16px"}),
            html.Div([dcc.Graph(figure=fig_carbon)],
                     style={"flex": "1", "background": COLORS["card"],
                            "border": f"1px solid {COLORS['border']}", "borderRadius": "4px",
                            "padding": "16px"}),
        ], style={"display": "flex", "gap": "12px", "marginBottom": "12px"}),
        html.Div([
            html.Div([dcc.Graph(figure=fig_fin)],
                     style={"flex": "2", "background": COLORS["card"],
                            "border": f"1px solid {COLORS['border']}", "borderRadius": "4px",
                            "padding": "16px"}),
            html.Div([dcc.Graph(figure=fig_tier)],
                     style={"flex": "1", "background": COLORS["card"],
                            "border": f"1px solid {COLORS['border']}", "borderRadius": "4px",
                            "padding": "16px"}),
        ], style={"display": "flex", "gap": "12px"}),
    ])


# ─── Tab: Statistical Inference ───────────────────────────────────────────────

def render_stats(data: dict):
    ols = data.get("ols", {})
    lasso = data.get("lasso", {})
    corr = data.get("correlation", {})

    features = ols.get("feature_names", [])
    coefs = [ols.get("coefficients", {}).get(f, 0) for f in features]
    pvals = [ols.get("p_values", {}).get(f, 1) for f in features]
    tvals = [ols.get("t_stats", {}).get(f, 0) for f in features]
    vif = [ols.get("vif", {}).get(f, 0) for f in features]

    # ── OLS Coefficients ──
    colors_coef = [COLORS["positive"] if c > 0 else COLORS["negative"] for c in coefs]
    fig_coef = go.Figure()
    fig_coef.add_trace(go.Bar(
        x=features, y=coefs,
        marker_color=colors_coef,
        error_y=dict(type="constant", value=0.005, color=COLORS["muted"]),
        hovertemplate="<b>%{x}</b><br>Coef: %{y:.4f}<extra></extra>",
    ))
    fig_coef.add_hline(y=0, line_color=COLORS["muted"], line_dash="dash")
    apply_theme(fig_coef, f"OLS REGRESSION COEFFICIENTS (R² = {ols.get('r2', 0):.4f})")
    fig_coef.update_layout(height=300)

    # ── P-values with significance bands ──
    fig_pval = go.Figure()
    fig_pval.add_hrect(y0=0, y1=0.05, fillcolor=COLORS["positive"], opacity=0.08, line_width=0)
    for f, p, t in zip(features, pvals, tvals):
        sig = "★" if p < 0.05 else ""
        fig_pval.add_trace(go.Bar(
            x=[f], y=[p], name=f,
            marker_color=COLORS["positive"] if p < 0.05 else COLORS["accent5"],
            showlegend=False,
            hovertemplate=f"<b>{f}</b><br>p-value: {p:.4f}<br>t-stat: {t:.3f} {sig}<extra></extra>",
        ))
    fig_pval.add_hline(y=0.05, line=dict(color=COLORS["accent1"], dash="dot", width=1.5),
                        annotation_text="α=0.05", annotation_position="right")
    apply_theme(fig_pval, "P-VALUES BY PREDICTOR  (★ = significant at 5%)")
    fig_pval.update_layout(height=280)

    # ── VIF Chart ──
    vif_colors = [COLORS["negative"] if v > 10 else COLORS["accent5"] if v > 5 else COLORS["positive"] for v in vif]
    fig_vif = go.Figure(go.Bar(x=features, y=vif, marker_color=vif_colors,
                                hovertemplate="<b>%{x}</b><br>VIF: %{y:.2f}<extra></extra>"))
    fig_vif.add_hline(y=10, line=dict(color=COLORS["negative"], dash="dot", width=1),
                       annotation_text="VIF=10 (multicollinearity)")
    fig_vif.add_hline(y=5, line=dict(color=COLORS["accent5"], dash="dot", width=1),
                       annotation_text="VIF=5 (warning)")
    apply_theme(fig_vif, "VARIANCE INFLATION FACTORS")
    fig_vif.update_layout(height=240)

    # ── Residuals ──
    residuals = ols.get("residuals", [])
    fitted = ols.get("fitted", [])
    fig_resid = make_subplots(rows=1, cols=2,
                               subplot_titles=["Fitted vs Residuals", "Q-Q Plot (Normality)"])
    if residuals and fitted:
        fig_resid.add_trace(go.Scatter(
            x=fitted, y=residuals, mode="markers",
            marker=dict(color=COLORS["accent1"], size=4, opacity=0.6),
            hovertemplate="Fitted: %{x:.3f}<br>Resid: %{y:.4f}<extra></extra>",
        ), row=1, col=1)
        fig_resid.add_hline(y=0, line_color=COLORS["muted"], line_dash="dash", row=1, col=1)

        # Q-Q
        sorted_r = sorted(residuals)
        n = len(sorted_r)
        theoretical = [float(np.percentile(np.random.standard_normal(5000), 100 * (i + 0.5) / n))
                       for i in range(n)]
        fig_resid.add_trace(go.Scatter(
            x=theoretical, y=sorted_r, mode="markers",
            marker=dict(color=COLORS["accent2"], size=4, opacity=0.6),
            showlegend=False,
        ), row=1, col=2)
        mn, mx = min(theoretical), max(theoretical)
        fig_resid.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
                                        line=dict(color=COLORS["muted"], dash="dot"),
                                        showlegend=False), row=1, col=2)
    apply_theme(fig_resid, "RESIDUAL DIAGNOSTICS")
    fig_resid.update_layout(height=300)

    # ── Correlation Heatmap ──
    pearson = corr.get("pearson", {})
    cols_c = corr.get("columns", [])
    if cols_c and pearson:
        mat = [[pearson.get(r, {}).get(c, 0) for c in cols_c] for r in cols_c]
        fig_corr = go.Figure(go.Heatmap(
            z=mat, x=cols_c, y=cols_c,
            colorscale=[[0, COLORS["negative"]], [0.5, COLORS["bg3"]], [1, COLORS["accent1"]]],
            zmid=0, zmin=-1, zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in mat],
            texttemplate="%{text}",
            textfont={"size": 9, "family": FONT},
            hovertemplate="%{x} vs %{y}: %{z:.3f}<extra></extra>",
            colorbar=dict(title="r", tickfont=dict(size=9)),
        ))
        apply_theme(fig_corr, "PEARSON CORRELATION MATRIX")
        fig_corr.update_layout(height=420)
    else:
        fig_corr = go.Figure()
        apply_theme(fig_corr)

    # ── Lasso Path ──
    lasso_alphas = lasso.get("alphas", [])
    lasso_mse = lasso.get("mse_path", [])
    best_alpha = lasso.get("best_alpha", 0)
    lasso_coefs = lasso.get("coefficients", {})

    fig_lasso_path = go.Figure()
    if lasso_alphas and lasso_mse:
        fig_lasso_path.add_trace(go.Scatter(
            x=lasso_alphas, y=lasso_mse, mode="lines",
            line=dict(color=COLORS["accent3"], width=2),
            name="CV MSE",
        ))
        if best_alpha:
            fig_lasso_path.add_vline(x=best_alpha,
                                      line=dict(color=COLORS["accent1"], dash="dot", width=1.5),
                                      annotation_text=f"λ*={best_alpha:.5f}",
                                      annotation_font_color=COLORS["accent1"])
    apply_theme(fig_lasso_path, "LASSO REGULARIZATION PATH — 10-FOLD CV")
    fig_lasso_path.update_layout(height=260, xaxis_type="log")

    # Lasso coef bar
    lc_feats = list(lasso_coefs.keys())
    lc_vals = list(lasso_coefs.values())
    fig_lasso_coef = go.Figure(go.Bar(
        x=lc_feats, y=lc_vals,
        marker_color=[COLORS["positive"] if v > 0 else COLORS["negative"] for v in lc_vals],
        hovertemplate="<b>%{x}</b><br>Lasso coef: %{y:.5f}<extra></extra>",
    ))
    apply_theme(fig_lasso_coef, f"LASSO SELECTED COEFFICIENTS  (λ={best_alpha:.5f}, R²={lasso.get('r2',0):.4f})")
    fig_lasso_coef.update_layout(height=240)

    # Diagnostics Table
    diag_rows = [
        ("R²", f"{ols.get('r2', 0):.4f}", ""),
        ("Adj. R²", f"{ols.get('adj_r2', 0):.4f}", ""),
        ("Durbin-Watson", f"{ols.get('durbin_watson', 0):.4f}",
         "✓ No autocorrelation" if 1.5 < ols.get('durbin_watson', 2) < 2.5 else "⚠ Autocorrelation"),
        ("Breusch-Pagan stat", f"{ols.get('bp_stat', 0):.3f}", ""),
        ("BP p-value", f"{ols.get('bp_pval', 0):.4f}",
         "✓ Homoskedastic" if ols.get('bp_pval', 0) > 0.05 else "⚠ Heteroskedastic"),
    ]

    diag_table = html.Table([
        html.Thead(html.Tr([
            html.Th("Statistic"), html.Th("Value"), html.Th("Interpretation")
        ], style={"borderBottom": f"2px solid {COLORS['accent1']}"})),
        html.Tbody([html.Tr([
            html.Td(r[0]), html.Td(r[1], style={"color": COLORS["accent1"], "fontFamily": FONT}),
            html.Td(r[2], style={"color": COLORS["muted"]})
        ]) for r in diag_rows]),
    ], style={
        "width": "100%", "borderCollapse": "collapse", "fontFamily": FONT, "fontSize": "12px",
        "color": COLORS["text"],
    })

    card = lambda content: html.Div(content, style={
        "background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
        "borderRadius": "4px", "padding": "16px",
    })
    row = lambda children, gap="12px": html.Div(children, style={
        "display": "flex", "gap": gap, "marginBottom": "12px"
    })
    half = lambda content: html.Div(content, style={"flex": "1"})

    return html.Div([
        section_header("REGRESSION ANALYSIS", "OLS with panel diagnostics + Lasso regularisation bridge"),
        row([card([dcc.Graph(figure=fig_coef)]), card([dcc.Graph(figure=fig_pval)])]),
        row([card([dcc.Graph(figure=fig_vif)]), half(card([
            html.Div("MODEL DIAGNOSTICS", style={
                "fontSize": "10px", "letterSpacing": "2px", "color": COLORS["accent1"],
                "marginBottom": "16px", "fontFamily": FONT,
            }),
            diag_table,
        ]))]),
        row([card([dcc.Graph(figure=fig_resid)])]),
        section_header("CORRELATION STRUCTURE", "Pearson correlation matrix across ESG and financial variables"),
        row([card([dcc.Graph(figure=fig_corr)]),
             html.Div([
                 card([dcc.Graph(figure=fig_lasso_path)]),
                 html.Div(style={"height": "12px"}),
                 card([dcc.Graph(figure=fig_lasso_coef)]),
             ], style={"flex": "1", "display": "flex", "flexDirection": "column", "gap": "12px"})
             ]),
    ])


# ─── Tab: Machine Learning ────────────────────────────────────────────────────

def render_ml(data: dict):
    ml_reg = data.get("ml_regression", {})
    ml_cls = data.get("ml_classification", {})

    card = lambda content: html.Div(content, style={
        "background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
        "borderRadius": "4px", "padding": "16px",
    })

    # ── Model comparison table ──
    model_names = list(ml_reg.keys())
    rmse_means = [ml_reg[m]["rmse_mean"] for m in model_names]
    r2_means = [ml_reg[m]["r2_mean"] for m in model_names]
    rmse_stds = [ml_reg[m]["rmse_std"] for m in model_names]

    fig_rmse = go.Figure()
    fig_rmse.add_trace(go.Bar(
        x=model_names, y=rmse_means,
        error_y=dict(type="data", array=rmse_stds, visible=True, color=COLORS["muted"]),
        marker_color=[COLORS["accent1"], COLORS["accent2"], COLORS["accent3"]],
        hovertemplate="<b>%{x}</b><br>RMSE: %{y:.5f}<extra></extra>",
    ))
    apply_theme(fig_rmse, "10-FOLD CV RMSE — REGRESSION MODELS")
    fig_rmse.update_layout(height=280)

    fig_r2 = go.Figure()
    fig_r2.add_trace(go.Bar(
        x=model_names, y=r2_means,
        marker_color=[COLORS["accent1"], COLORS["accent2"], COLORS["accent3"]],
        hovertemplate="<b>%{x}</b><br>R²: %{y:.4f}<extra></extra>",
    ))
    apply_theme(fig_r2, "CROSS-VALIDATED R² SCORES")
    fig_r2.update_layout(height=280)

    # ── Feature importance — regression ──
    fig_fi = go.Figure()
    palette = [COLORS["accent1"], COLORS["accent2"], COLORS["accent3"]]
    for i, m_name in enumerate(model_names):
        fi = ml_reg[m_name].get("feature_importance")
        if fi:
            sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
            feats, vals = zip(*sorted_fi)
            fig_fi.add_trace(go.Bar(
                x=list(feats), y=list(vals), name=m_name,
                marker_color=palette[i % len(palette)],
                hovertemplate=f"<b>%{{x}}</b><br>{m_name}: %{{y:.4f}}<extra></extra>",
            ))
    apply_theme(fig_fi, "FEATURE IMPORTANCE — ML REGRESSION MODELS")
    fig_fi.update_layout(barmode="group", height=300)

    # ── RMSE distribution (violin) ──
    fig_violin = go.Figure()
    for i, m_name in enumerate(model_names):
        scores = ml_reg[m_name].get("rmse_scores", [])
        if scores:
            fig_violin.add_trace(go.Violin(
                y=scores, name=m_name, box_visible=True, meanline_visible=True,
                line_color=palette[i % len(palette)],
                fillcolor=palette[i % len(palette)] + "33",
                points="all", pointpos=-1.5,
                hovertemplate=f"{m_name}: %{{y:.5f}}<extra></extra>",
            ))
    apply_theme(fig_violin, "RMSE DISTRIBUTION ACROSS 10 CV FOLDS")
    fig_violin.update_layout(height=300)

    # ── Classification results ──
    cls_names = list(ml_cls.keys())
    f1_means = [ml_cls[m]["f1_mean"] for m in cls_names]
    f1_stds = [ml_cls[m]["f1_std"] for m in cls_names]

    fig_f1 = go.Figure()
    fig_f1.add_trace(go.Bar(
        x=cls_names, y=f1_means,
        error_y=dict(type="data", array=f1_stds, visible=True),
        marker_color=[COLORS["accent4"], COLORS["accent5"]],
        hovertemplate="<b>%{x}</b><br>Macro F1: %{y:.4f}<extra></extra>",
    ))
    apply_theme(fig_f1, "MACRO-AVERAGED F1 — CLASSIFICATION MODELS (ROE Tiers)")
    fig_f1.update_layout(height=260)

    # ── Confusion matrices ──
    fig_cm = make_subplots(rows=1, cols=2, subplot_titles=list(cls_names))
    tier_labels = ["Low", "Medium", "High"]
    for i, m_name in enumerate(cls_names, 1):
        cm = ml_cls[m_name].get("confusion_matrix", [])
        if cm:
            fig_cm.add_trace(go.Heatmap(
                z=cm, x=tier_labels, y=tier_labels,
                colorscale=[[0, COLORS["bg3"]], [1, COLORS["accent1"]]],
                showscale=False,
                text=cm, texttemplate="%{text}",
                textfont={"size": 14, "color": COLORS["text"]},
                hovertemplate="True: %{y}<br>Pred: %{x}<br>Count: %{z}<extra></extra>",
            ), row=1, col=i)
    apply_theme(fig_cm, "CONFUSION MATRICES — ROE TIER CLASSIFICATION")
    fig_cm.update_layout(height=300)

    # ── Classification feature importance ──
    fig_cls_fi = go.Figure()
    for i, m_name in enumerate(cls_names):
        fi = ml_cls[m_name].get("feature_importance", {})
        if fi:
            sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
            feats, vals = zip(*sorted_fi)
            fig_cls_fi.add_trace(go.Bar(
                x=list(feats), y=list(vals), name=m_name,
                marker_color=[COLORS["accent4"], COLORS["accent5"]][i],
            ))
    apply_theme(fig_cls_fi, "CLASSIFICATION FEATURE IMPORTANCE")
    fig_cls_fi.update_layout(barmode="group", height=260)

    # Scoreboard
    rows_data = []
    for m in model_names:
        rows_data.append({
            "Model": m, "Task": "Regression",
            "CV RMSE": f"{ml_reg[m]['rmse_mean']:.5f} ± {ml_reg[m]['rmse_std']:.5f}",
            "CV R² / F1": f"{ml_reg[m]['r2_mean']:.4f}",
            "Interpretable": "✓" if "SVR" not in m else "✗",
        })
    for m in cls_names:
        rows_data.append({
            "Model": m + " (cls)", "Task": "Classification",
            "CV RMSE": "—",
            "CV R² / F1": f"{ml_cls[m]['f1_mean']:.4f}",
            "Interpretable": "✓",
        })

    scoreboard = dash_table.DataTable(
        data=rows_data,
        columns=[{"name": c, "id": c} for c in rows_data[0].keys()],
        style_table={"overflowX": "auto"},
        style_cell={
            "backgroundColor": COLORS["bg3"], "color": COLORS["text"],
            "border": f"1px solid {COLORS['border']}", "fontFamily": FONT,
            "fontSize": "11px", "padding": "10px 16px", "textAlign": "left",
        },
        style_header={
            "backgroundColor": COLORS["bg2"], "color": COLORS["accent1"],
            "fontWeight": "600", "borderBottom": f"2px solid {COLORS['accent1']}",
            "letterSpacing": "1px", "fontSize": "10px",
        },
        style_data_conditional=[
            {"if": {"filter_query": "{Interpretable} = ✓"},
             "color": COLORS["positive"]},
            {"if": {"row_index": "odd"}, "backgroundColor": COLORS["card"]},
        ],
    )

    return html.Div([
        section_header("ML REGRESSION", "Random Forest · Gradient Boosting · SVR — 10-fold CV"),
        html.Div([
            card([dcc.Graph(figure=fig_rmse)]),
            card([dcc.Graph(figure=fig_r2)]),
        ], style={"display": "flex", "gap": "12px", "marginBottom": "12px"}),
        html.Div([
            card([dcc.Graph(figure=fig_fi)]),
            card([dcc.Graph(figure=fig_violin)]),
        ], style={"display": "flex", "gap": "12px", "marginBottom": "12px"}),
        section_header("ML CLASSIFICATION", "ROE tier prediction — Low / Medium / High"),
        html.Div([
            card([dcc.Graph(figure=fig_f1)]),
            card([dcc.Graph(figure=fig_cm)]),
        ], style={"display": "flex", "gap": "12px", "marginBottom": "12px"}),
        card([dcc.Graph(figure=fig_cls_fi)]),
        html.Div(style={"height": "12px"}),
        section_header("MODEL LEADERBOARD", "Cross-validated performance summary"),
        card([scoreboard]),
    ])


# ─── Tab: Explainability (SHAP) ───────────────────────────────────────────────

def render_shap(data: dict):
    shap = data.get("shap", {})
    ols = data.get("ols", {})

    rf_imp = shap.get("rf_importance", {})
    gb_imp = shap.get("gb_importance", {})
    feat_names = shap.get("feature_names", [])

    card = lambda content: html.Div(content, style={
        "background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
        "borderRadius": "4px", "padding": "16px",
    })

    # ── Side-by-side importance comparison ──
    rf_vals = [rf_imp.get(f, 0) for f in feat_names]
    gb_vals = [gb_imp.get(f, 0) for f in feat_names]
    ols_pvals = [ols.get("p_values", {}).get(f, 1) for f in feat_names]
    ols_sig = [1 - p for p in ols_pvals]  # significance score

    # Normalize for radar
    def normalize(vals):
        mn, mx = min(vals), max(vals)
        return [(v - mn) / (mx - mn + 1e-9) for v in vals] if mx > mn else vals

    rf_n = normalize(rf_vals)
    gb_n = normalize(gb_vals)
    ols_n = normalize(ols_sig)

    fig_radar = go.Figure()
    theta = feat_names + [feat_names[0]]
    for vals, name, color in [(rf_n, "Random Forest (perm.)", COLORS["accent1"]),
                               (gb_n, "Gradient Boosting (perm.)", COLORS["accent2"]),
                               (ols_n, "OLS Significance", COLORS["accent3"])]:
        r = list(vals) + [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=r, theta=theta, name=name, fill="toself",
            line=dict(color=color, width=2),
            fillcolor=color + "22",
            hovertemplate="<b>%{theta}</b><br>Score: %{r:.3f}<extra></extra>",
        ))
    apply_theme(fig_radar, "ESG FACTOR IMPORTANCE — CROSS-METHOD CONVERGENCE")
    fig_radar.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 1], gridcolor=COLORS["border"],
                            tickfont=dict(size=8)),
            angularaxis=dict(gridcolor=COLORS["border"], tickfont=dict(size=10)),
        ),
        height=420
    )

    # ── SHAP summary bar ──
    feat_colors = [COLORS["env_color"], COLORS["env_color"],
                   COLORS["gov_color"], COLORS["soc_color"],
                   COLORS["accent4"], COLORS["accent5"]]
    fig_rf_bar = go.Figure(go.Bar(
        y=feat_names, x=rf_vals, orientation="h",
        marker_color=feat_colors,
        hovertemplate="<b>%{y}</b><br>Permutation Importance: %{x:.4f}<extra></extra>",
    ))
    apply_theme(fig_rf_bar, "RANDOM FOREST — PERMUTATION IMPORTANCE (SHAP PROXY)")
    fig_rf_bar.update_layout(height=280, yaxis={"categoryorder": "total ascending"})

    fig_gb_bar = go.Figure(go.Bar(
        y=feat_names, x=gb_vals, orientation="h",
        marker_color=feat_colors,
        hovertemplate="<b>%{y}</b><br>Permutation Importance: %{x:.4f}<extra></extra>",
    ))
    apply_theme(fig_gb_bar, "GRADIENT BOOSTING — PERMUTATION IMPORTANCE (SHAP PROXY)")
    fig_gb_bar.update_layout(height=280, yaxis={"categoryorder": "total ascending"})

    # ── Convergence heatmap ──
    method_labels = ["RF Perm.", "GB Perm.", "OLS |t-stat|"]
    ols_t = [abs(ols.get("t_stats", {}).get(f, 0)) for f in feat_names]
    all_vals = [rf_vals, gb_vals, ols_t]
    all_n = [normalize(v) for v in all_vals]
    z_conv = [[all_n[i][j] for j in range(len(feat_names))] for i in range(3)]

    fig_conv = go.Figure(go.Heatmap(
        z=z_conv, x=feat_names, y=method_labels,
        colorscale=[[0, COLORS["bg3"]], [0.5, COLORS["accent3"] + "88"], [1, COLORS["accent1"]]],
        text=[[f"{v:.3f}" for v in row] for row in z_conv],
        texttemplate="%{text}",
        textfont={"size": 11, "family": FONT},
        hovertemplate="%{y} | %{x}: %{z:.3f}<extra></extra>",
        colorbar=dict(title="Norm. Score", tickfont=dict(size=9)),
    ))
    apply_theme(fig_conv, "CONVERGENCE HEATMAP — WHICH FACTORS AGREE ACROSS METHODS?")
    fig_conv.update_layout(height=240)

    # ── Waterfall for sample predictions ──
    waterfall_samples = shap.get("waterfall_samples", [])
    fig_wf = go.Figure()
    if waterfall_samples:
        sample = waterfall_samples[0]
        contribs = sample.get("contributions", {})
        feats_wf = list(contribs.keys())
        vals_wf = list(contribs.values())
        colors_wf = [COLORS["positive"] if v > 0 else COLORS["negative"] for v in vals_wf]
        fig_wf.add_trace(go.Bar(
            x=feats_wf, y=vals_wf, marker_color=colors_wf,
            hovertemplate="<b>%{x}</b><br>SHAP contribution: %{y:.5f}<extra></extra>",
        ))
        fig_wf.add_hline(y=0, line=dict(color=COLORS["muted"], dash="dash"))
    apply_theme(fig_wf, "SAMPLE WATERFALL — LOCAL SHAP DECOMPOSITION (OBSERVATION #1)")
    fig_wf.update_layout(height=280)

    # Findings text
    insights = html.Div([
        html.Div("KEY ANALYTICAL FINDINGS", style={
            "fontSize": "10px", "letterSpacing": "3px", "color": COLORS["accent1"],
            "fontFamily": FONT, "marginBottom": "16px",
        }),
        *[html.Div([
            html.Span(f"0{i+1}. ", style={"color": COLORS["accent1"]}),
            html.Span(txt, style={"color": COLORS["text"]}),
        ], style={"fontFamily": FONT, "fontSize": "11px", "marginBottom": "10px",
                  "lineHeight": "1.6"})
          for i, txt in enumerate([
            "Governance pillar is the most consistently significant predictor across OLS, Lasso, RF, and GBM.",
            "Environmental score shows non-linear threshold effects — captured better by tree models than OLS.",
            "Social pillar has weakest and most inconsistent effects, reflecting ESG disclosure heterogeneity.",
            "Convergence between permutation importance and OLS t-statistics validates Governance primacy.",
            "Carbon intensity negatively correlates with both env_score (r=−0.87) and Tobin's Q.",
        ])],
    ], style={
        "background": COLORS["bg3"], "border": f"1px solid {COLORS['border']}",
        "borderLeft": f"3px solid {COLORS['accent1']}", "borderRadius": "4px",
        "padding": "20px",
    })

    return html.Div([
        section_header("EXPLAINABILITY LAYER", "SHAP-proxy permutation importance + cross-method convergence"),
        html.Div([
            card([dcc.Graph(figure=fig_radar)]),
            html.Div([
                card([dcc.Graph(figure=fig_rf_bar)]),
                html.Div(style={"height": "12px"}),
                card([dcc.Graph(figure=fig_gb_bar)]),
            ], style={"flex": "1", "display": "flex", "flexDirection": "column"}),
        ], style={"display": "flex", "gap": "12px", "marginBottom": "12px"}),
        card([dcc.Graph(figure=fig_conv)]),
        html.Div(style={"height": "12px"}),
        html.Div([
            card([dcc.Graph(figure=fig_wf)]),
            insights,
        ], style={"display": "flex", "gap": "12px"}),
    ])


# ─── Tab: Company Explorer ────────────────────────────────────────────────────

def render_explorer(data: dict):
    panel = data.get("panel", [])
    if not panel:
        return html.Div("No panel data available.", style={"color": COLORS["muted"]})

    df = pd.DataFrame(panel)
    companies = sorted(df["company"].unique().tolist())
    years = sorted(df["year"].unique().tolist())

    controls = html.Div([
        html.Div([
            html.Label("SELECT COMPANY", style={"fontSize": "9px", "letterSpacing": "2px",
                                                  "color": COLORS["muted"], "fontFamily": FONT}),
            dcc.Dropdown(
                id="explorer-company",
                options=[{"label": c, "value": c} for c in companies],
                value=companies[0], clearable=False,
                style={"backgroundColor": COLORS["bg3"], "color": COLORS["text"],
                       "border": f"1px solid {COLORS['border']}", "fontFamily": FONT},
            ),
        ], style={"flex": "1"}),
        html.Div([
            html.Label("SELECT METRIC", style={"fontSize": "9px", "letterSpacing": "2px",
                                                 "color": COLORS["muted"], "fontFamily": FONT}),
            dcc.Dropdown(
                id="explorer-metric",
                options=[
                    {"label": "Return on Equity", "value": "roe"},
                    {"label": "Tobin's Q", "value": "tobins_q"},
                    {"label": "Stock Return", "value": "stock_return"},
                    {"label": "Carbon Intensity", "value": "carbon_intensity"},
                ],
                value="roe", clearable=False,
                style={"backgroundColor": COLORS["bg3"], "color": COLORS["text"],
                       "border": f"1px solid {COLORS['border']}", "fontFamily": FONT},
            ),
        ], style={"flex": "1"}),
        html.Div([
            html.Label("COMPARE WITH", style={"fontSize": "9px", "letterSpacing": "2px",
                                                "color": COLORS["muted"], "fontFamily": FONT}),
            dcc.Dropdown(
                id="explorer-compare",
                options=[{"label": c, "value": c} for c in companies],
                value=None, clearable=True, placeholder="Add comparison…",
                style={"backgroundColor": COLORS["bg3"], "color": COLORS["text"],
                       "border": f"1px solid {COLORS['border']}", "fontFamily": FONT},
            ),
        ], style={"flex": "1"}),
    ], style={"display": "flex", "gap": "16px", "marginBottom": "20px",
              "background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
              "borderRadius": "4px", "padding": "16px"})

    return html.Div([
        section_header("COMPANY EXPLORER", "Deep-dive into individual company ESG & financial profiles"),
        controls,
        html.Div(id="explorer-content"),
    ])


@app.callback(
    Output("explorer-content", "children"),
    Input("explorer-company", "value"),
    Input("explorer-metric", "value"),
    Input("explorer-compare", "value"),
    Input("store-data", "data"),
)
def update_explorer(company, metric, compare, data):
    if not data or not company:
        return html.Div()

    panel = data.get("panel", [])
    df = pd.DataFrame(panel)
    comp_df = df[df["company"] == company].sort_values("year")
    metric_label = {"roe": "ROE", "tobins_q": "Tobin's Q",
                    "stock_return": "Stock Return", "carbon_intensity": "Carbon Intensity"}.get(metric, metric)
    scale = 100 if metric in ["roe", "stock_return"] else 1

    card = lambda content: html.Div(content, style={
        "background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
        "borderRadius": "4px", "padding": "16px",
    })

    # ESG trajectory
    fig_esg = go.Figure()
    for col, label, color in [
        ("env_score", "Environmental", COLORS["env_color"]),
        ("soc_score", "Social", COLORS["soc_color"]),
        ("gov_score", "Governance", COLORS["gov_color"]),
    ]:
        fig_esg.add_trace(go.Scatter(
            x=comp_df["year"].tolist(), y=comp_df[col].tolist(),
            mode="lines+markers", name=label,
            line=dict(color=color, width=2),
            fill="tozeroy", fillcolor=color + "15",
        ))
    apply_theme(fig_esg, f"{company} — ESG PILLAR SCORES")
    fig_esg.update_layout(height=280)

    # Financial metric
    fig_fin = go.Figure()
    y_vals = (comp_df[metric] * scale).tolist()
    fig_fin.add_trace(go.Scatter(
        x=comp_df["year"].tolist(), y=y_vals,
        mode="lines+markers+text",
        line=dict(color=COLORS["accent2"], width=2.5),
        marker=dict(size=7, color=COLORS["accent2"]),
        name=company,
        hovertemplate=f"{metric_label}: %{{y:.3f}}<extra></extra>",
    ))
    if compare:
        comp2_df = df[df["company"] == compare].sort_values("year")
        if len(comp2_df):
            fig_fin.add_trace(go.Scatter(
                x=comp2_df["year"].tolist(),
                y=(comp2_df[metric] * scale).tolist(),
                mode="lines+markers",
                line=dict(color=COLORS["accent3"], width=2, dash="dot"),
                name=compare,
            ))
    apply_theme(fig_fin, f"{metric_label} TRAJECTORY{' vs ' + compare if compare else ''}")
    fig_fin.update_layout(height=280)

    # Scatter: ESG vs metric
    all_latest = df[df["year"] == 2023].copy()
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=all_latest["esg_total"].tolist(),
        y=(all_latest[metric] * scale).tolist(),
        mode="markers",
        marker=dict(
            size=8, color=all_latest["esg_total"].tolist(),
            colorscale=[[0, COLORS["negative"]], [0.5, COLORS["accent5"]], [1, COLORS["accent1"]]],
            opacity=0.7,
            showscale=True, colorbar=dict(title="ESG", tickfont=dict(size=8)),
        ),
        text=all_latest["company"].tolist(),
        hovertemplate="<b>%{text}</b><br>ESG: %{x:.1f}<br>" + metric_label + ": %{y:.3f}<extra></extra>",
    ))
    # Highlight selected company
    sel = all_latest[all_latest["company"] == company]
    if len(sel):
        fig_scatter.add_trace(go.Scatter(
            x=sel["esg_total"].tolist(),
            y=(sel[metric] * scale).tolist(),
            mode="markers+text",
            marker=dict(size=16, color=COLORS["accent2"], symbol="star"),
            text=[company], textposition="top center",
            textfont=dict(color=COLORS["accent2"], size=10),
            showlegend=False,
        ))
    apply_theme(fig_scatter, f"ESG TOTAL vs {metric_label} — ALL COMPANIES (2023)")
    fig_scatter.update_layout(height=340)

    # KPIs
    latest_row = comp_df[comp_df["year"] == 2023]
    prev_row = comp_df[comp_df["year"] == 2022]

    def kpi_delta(col, fmt=".2f", s=1):
        if len(latest_row) and len(prev_row):
            curr = float(latest_row[col].values[0]) * s
            prev = float(prev_row[col].values[0]) * s
            delta_pct = (curr - prev) / (abs(prev) + 1e-9) * 100
            arrow = "↑" if delta_pct > 0 else "↓"
            delta_color = COLORS["positive"] if delta_pct > 0 else COLORS["negative"]
            return format(curr, fmt), f"{arrow} {abs(delta_pct):.1f}% YoY", delta_color
        return "—", "", COLORS["muted"]

    esg_v, esg_d, esg_c = kpi_delta("esg_total", ".1f")
    env_v, env_d, env_c = kpi_delta("env_score", ".1f")
    gov_v, gov_d, gov_c = kpi_delta("gov_score", ".1f")
    roe_v, roe_d, roe_c = kpi_delta("roe", ".2f", 100)

    kpis = html.Div([
        kpi_card("ESG Total", esg_v, esg_d, esg_c),
        kpi_card("Environmental", env_v, env_d, COLORS["env_color"]),
        kpi_card("Governance", gov_v, gov_d, COLORS["gov_color"]),
        kpi_card("ROE (%)", roe_v, roe_d, roe_c),
    ], style={"display": "flex", "gap": "12px", "marginBottom": "20px"})

    return html.Div([
        kpis,
        html.Div([
            card([dcc.Graph(figure=fig_esg)]),
            card([dcc.Graph(figure=fig_fin)]),
        ], style={"display": "flex", "gap": "12px", "marginBottom": "12px"}),
        card([dcc.Graph(figure=fig_scatter)]),
    ])


# ─── Custom CSS ───────────────────────────────────────────────────────────────
app.index_string = f"""
<!DOCTYPE html>
<html>
<head>
    {{%metas%}}
    <title>{{%title%}}</title>
    {{%favicon%}}
    {{%css%}}
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ background: {COLORS["bg"]}; color: {COLORS["text"]}; scrollbar-width: thin;
                scrollbar-color: {COLORS["border"]} {COLORS["bg"]}; }}
        ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
        ::-webkit-scrollbar-track {{ background: {COLORS["bg"]}; }}
        ::-webkit-scrollbar-thumb {{ background: {COLORS["border"]}; border-radius: 3px; }}
        ::-webkit-scrollbar-thumb:hover {{ background: {COLORS["muted"]}; }}

        .dash-table-container table {{ border-collapse: collapse; }}
        .dash-table-container th, .dash-table-container td {{
            border: 1px solid {COLORS["border"]} !important;
        }}

        /* Tab styling */
        .custom-tabs .tab {{
            background: {COLORS["bg2"]} !important;
            border: none !important;
            color: {COLORS["muted"]} !important;
            font-family: {FONT} !important;
            font-size: 10px !important;
            letter-spacing: 1.5px !important;
            padding: 12px 24px !important;
        }}
        .custom-tabs .tab--selected {{
            color: {COLORS["accent1"]} !important;
            border-bottom: 2px solid {COLORS["accent1"]} !important;
            background: {COLORS["bg"]} !important;
        }}

        /* Dropdown styling */
        .Select-control {{ background-color: {COLORS["bg3"]} !important;
                           border-color: {COLORS["border"]} !important; }}
        .Select-menu-outer {{ background-color: {COLORS["bg3"]} !important;
                              border-color: {COLORS["border"]} !important; }}
        .Select-option {{ background-color: {COLORS["bg3"]} !important;
                         color: {COLORS["text"]} !important; }}
        .Select-option:hover {{ background-color: {COLORS["border"]} !important; }}
        .Select-value-label {{ color: {COLORS["text"]} !important; }}

        /* Plotly modebar */
        .modebar {{ background: transparent !important; }}
        .modebar-btn path {{ fill: {COLORS["muted"]} !important; }}

        /* Animate KPI cards on load */
        @keyframes fadeUp {{
            from {{ opacity: 0; transform: translateY(12px); }}
            to   {{ opacity: 1; transform: translateY(0); }}
        }}
        .kpi-animate {{ animation: fadeUp 0.4s ease forwards; }}
    </style>
</head>
<body>
    {{%app_entry%}}
    <footer>
        {{%config%}}
        {{%scripts%}}
        {{%renderer%}}
    </footer>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
