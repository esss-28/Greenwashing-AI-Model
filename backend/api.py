"""
FastAPI Backend — ESG Analytics API
Runs once at startup, caches all results, serves JSON to the Dash frontend.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from data_engine import run_full_analysis

app = FastAPI(title="ESG Analytics API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CACHE: dict = {}


@app.on_event("startup")
async def startup_event():
    global CACHE
    print("Running full ESG analysis pipeline at startup...")
    CACHE = run_full_analysis()
    print("Analysis complete. API ready.")


@app.get("/api/health")
def health():
    return {"status": "ok", "data_loaded": len(CACHE) > 0}


@app.get("/api/summary")
def get_summary():
    df_records = CACHE.get("df", [])
    latest = CACHE.get("df_latest", [])
    return JSONResponse({
        "total_observations": len(df_records),
        "companies": len(CACHE.get("companies", [])),
        "years": CACHE.get("years", []),
        "avg_esg": round(sum(r["esg_total"] for r in df_records) / max(len(df_records), 1), 2),
        "avg_roe": round(sum(r["roe"] for r in df_records) / max(len(df_records), 1), 4),
        "latest_snapshot": latest,
    })


@app.get("/api/timeseries")
def get_timeseries():
    return JSONResponse(CACHE.get("timeseries", []))


@app.get("/api/correlation")
def get_correlation():
    return JSONResponse(CACHE.get("correlation", {}))


@app.get("/api/ols")
def get_ols():
    return JSONResponse(CACHE.get("ols", {}))


@app.get("/api/lasso")
def get_lasso():
    return JSONResponse(CACHE.get("lasso", {}))


@app.get("/api/ml_regression")
def get_ml_regression():
    return JSONResponse(CACHE.get("ml_regression", {}))


@app.get("/api/ml_classification")
def get_ml_classification():
    return JSONResponse(CACHE.get("ml_classification", {}))


@app.get("/api/shap")
def get_shap():
    return JSONResponse(CACHE.get("shap", {}))


@app.get("/api/panel")
def get_panel(company: str = None, year: int = None):
    records = CACHE.get("df", [])
    if company:
        records = [r for r in records if r["company"] == company]
    if year:
        records = [r for r in records if r["year"] == year]
    return JSONResponse(records)


@app.get("/api/tier_distribution")
def get_tier_distribution():
    return JSONResponse(CACHE.get("tier_distribution", []))


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
