"""Shared helpers for all Streamlit pages (cached data and model loading)."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import prep  # noqa: E402

MODELS = ROOT / "models"


@st.cache_data(show_spinner="Loading data...")
def load_data() -> pd.DataFrame:
    """Cleaned + engineered modelling table (built by the notebook).

    Falls back to rebuilding it from the raw CSV if the parquet file is missing.
    """
    if prep.PROCESSED.exists():
        return pd.read_parquet(prep.PROCESSED)
    return prep.build_dataset()


@st.cache_data(show_spinner=False)
def load_raw_sample(n: int = 20000) -> pd.DataFrame:
    """A sample of the raw CSV, used to show the data *before* cleaning."""
    if prep.raw_available():
        return prep.load_raw().sample(n, random_state=prep.RANDOM_STATE)
    return pd.DataFrame()


@st.cache_resource(show_spinner="Loading the final model (first start may take ~30 s)...")
def load_final_model() -> dict:
    """Load the saved final model; if the file is absent, rebuild it deterministically from metrics.json."""
    path = MODELS / "final_model.joblib"
    if path.exists():
        return joblib.load(path)
    import ast
    m = load_metrics()
    best = m["best_model"]
    params = ast.literal_eval(next(r["best params"] for r in m["search"] if r["model"] == best))
    model = prep.rebuild_final_model(load_data(), params)
    return {"model": model, "name": best, "threshold": m["thresholds"][best], "features": prep.ALL_FEATURES}


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads((MODELS / "metrics.json").read_text())


@st.cache_data(show_spinner=False)
def load_test_predictions() -> pd.DataFrame:
    return pd.read_parquet(MODELS / "test_predictions.parquet")


def page_header(title: str, subtitle: str = ""):
    st.set_page_config(page_title=f"Findex ML – {title}", page_icon="💳", layout="wide")
    st.title(title)
    if subtitle:
        st.caption(subtitle)
