"""Shared helpers for every page: paths, cached loading, colours, metrics and the preprocessing pipeline."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (confusion_matrix, precision_score, f1_score, fbeta_score,
                             roc_auc_score, average_precision_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
MODEL_DIR = APP_DIR / "model"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Colour meaning is fixed across the app: amber always means "non-live / at risk".
INK = "#1F2A44"
TEAL = "#2A7F75"
SLATE = "#6C8A96"
MIST = "#EEF2F3"
AMBER = "#D4870B"
CLASS_COLORS = {"Live outcome": SLATE, "Non-live outcome": AMBER}
MODEL_COLORS = {"Logistic Regression": SLATE, "Random Forest": TEAL, "XGBoost": AMBER}
PLOT_TEMPLATE = "simple_white"

DISCLAIMER = ("Educational project for a university Machine Learning module. It is not used by any shelter "
              "and must never decide an animal's outcome.")


def page_setup(title: str, icon: str = "🐾") -> None:
    st.set_page_config(page_title=f"{title} · Shelter Outcomes", page_icon=icon, layout="wide")
    st.markdown(
        """
        <style>
        h1, h2, h3 { color: #1F2A44; letter-spacing: -0.01em; }
        div[data-testid="stMetricValue"] { color: #1F2A44; }
        .risk-card { border-left: 6px solid var(--risk-color); background: #F6F8F8;
                     padding: 1.4rem 1.6rem; border-radius: 4px; margin: 0.5rem 0 1rem 0; }
        .risk-card .score { font-size: 3.2rem; font-weight: 700; line-height: 1; color: var(--risk-color); }
        .risk-card .verdict { font-size: 1.25rem; font-weight: 600; color: #1F2A44; margin-top: 0.4rem; }
        .risk-card .detail { color: #45546B; margin-top: 0.6rem; max-width: 62ch; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption(DISCLAIMER)


@st.cache_data(show_spinner="Loading cleaned data…")
def load_clean() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "shelter_clean.csv", parse_dates=["impound_dt"])
    df["outcome"] = np.where(df["non_live"] == 1, "Non-live outcome", "Live outcome")
    return df


@st.cache_data(show_spinner="Loading raw data…")
def load_raw() -> pd.DataFrame:
    path = sorted(RAW_DIR.glob("*Animal*Shelter*.csv"))[0]
    return pd.read_csv(path, low_memory=False)


@st.cache_data
def load_csv(name: str, folder: str = "model", **kwargs) -> pd.DataFrame:
    base = MODEL_DIR if folder == "model" else PROCESSED_DIR
    return pd.read_csv(base / name, **kwargs)


@st.cache_data
def load_json(name: str, folder: str = "model") -> dict:
    base = MODEL_DIR if folder == "model" else PROCESSED_DIR
    with open(base / name) as f:
        return json.load(f)


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    return joblib.load(MODEL_DIR / "final_model.joblib")


def metrics_at(y_true, proba, threshold: float) -> dict:
    """Threshold-dependent and threshold-free metrics for one set of predictions."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Recall (TPR)": tp / (tp + fn) if tp + fn else 0.0,
        "Specificity (TNR)": tn / (tn + fp) if tn + fp else 0.0,
        "Precision": precision_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "F2": fbeta_score(y_true, pred, beta=2, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "flagged_share": pred.mean(),
        "cm": np.array([[tn, fp], [fn, tp]]),
    }


def feature_list(cfg: dict) -> list:
    return cfg["skewed_counts"] + cfg["numeric"] + cfg["binary"] + cfg["categorical"]


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    """Same preprocessing as notebook section C.6."""
    count_pipe = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                           ("scale", StandardScaler())])
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                         ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
                         ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                  min_frequency=0.005, sparse_output=False))])
    return ColumnTransformer([("counts", count_pipe, cfg["skewed_counts"]),
                              ("num", num_pipe, cfg["numeric"]),
                              ("bin", "passthrough", cfg["binary"]),
                              ("cat", cat_pipe, cfg["categorical"])])


def as_model_input(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Give the model exactly the columns and types it was trained with."""
    X = df[feature_list(cfg)].copy()
    for c in cfg["categorical"]:
        X[c] = X[c].astype(str)
    return X
