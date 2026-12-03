import time

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import load_data, load_metrics, page_header, prep

page_header("3 · Model training (interactive)",
            "Train a model live on a sample of the data with your own preprocessing and hyper-parameters.")
df = load_data()

with st.sidebar:
    st.header("Training settings")
    algo = st.selectbox("Algorithm", ["Logistic Regression", "Random Forest", "Gradient Boosting"])
    n = st.slider("Sample size (respondents)", 5000, 40000, 20000, step=5000,
                  help="A sample keeps training fast on Streamlit Cloud. The notebook uses all data.")
    num_imp = st.selectbox("Numeric imputation", ["median", "mean"])
    scale = st.checkbox("Standard-scale numeric features", True)
    balanced = st.checkbox("class_weight = balanced", True)
    st.subheader("Hyper-parameters")
    if algo == "Logistic Regression":
        params = {"C": st.select_slider("C (inverse regularisation)", [0.01, 0.05, 0.1, 0.5, 1.0, 5.0], 0.1),
                  "l1_ratio": st.select_slider("l1_ratio (0 = L2, 1 = L1)", [0.0, 1.0], 0.0)}
    elif algo == "Random Forest":
        params = {"n_estimators": st.slider("n_estimators", 50, 300, 150, 50),
                  "max_depth": st.select_slider("max_depth", [4, 8, 12, 16, None], 12),
                  "min_samples_leaf": st.select_slider("min_samples_leaf", [1, 5, 20, 50], 20)}
    else:
        params = {"learning_rate": st.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2], 0.05),
                  "max_iter": st.slider("max_iter (boosting rounds)", 50, 400, 200, 50),
                  "max_depth": st.select_slider("max_depth", [2, 3, 5, None], 3)}
    go = st.button("Train model", type="primary")


def build(algo, params, num_imp, scale, balanced):
    num_steps = [("impute", SimpleImputer(strategy=num_imp, add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), prep.NUMERIC_FEATURES),
        ("bin", SimpleImputer(strategy="most_frequent", add_indicator=True), prep.BINARY_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), prep.CATEGORICAL_FEATURES)])
    cw = "balanced" if balanced else None
    if algo == "Logistic Regression":
        clf = LogisticRegression(solver="liblinear", max_iter=2000, class_weight=cw, random_state=42, **params)
    elif algo == "Random Forest":
        clf = RandomForestClassifier(class_weight=cw, n_jobs=-1, random_state=42, **params)
    else:
        clf = HistGradientBoostingClassifier(class_weight=cw, random_state=42, **params)
    return Pipeline([("pre", pre), ("clf", clf)])


if not go:
    st.info("Choose settings in the sidebar and press **Train model**.")
    st.subheader("Best hyper-parameters found in the notebook (RandomizedSearchCV, 3-fold CV, PR-AUC)")
    st.dataframe(pd.DataFrame(load_metrics()["search"]), hide_index=True, width="stretch")
    st.stop()

sample = df.sample(n, random_state=42)
X, y = sample[prep.ALL_FEATURES], sample[prep.TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
with st.spinner(f"Training {algo} on {len(X_tr):,} respondents..."):
    t0 = time.time()
    model = build(algo, params, num_imp, scale, balanced).fit(X_tr, y_tr)
    secs = time.time() - t0
proba = model.predict_proba(X_te)[:, 1]
pred = (proba >= 0.5).astype(int)

st.success(f"Trained in {secs:.1f} s; evaluated on {len(X_te):,} held-out respondents (threshold 0.5).")
c = st.columns(5)
c[0].metric("ROC-AUC", f"{roc_auc_score(y_te, proba):.3f}")
c[1].metric("PR-AUC", f"{average_precision_score(y_te, proba):.3f}")
c[2].metric("Recall", f"{recall_score(y_te, pred):.3f}")
c[3].metric("Precision", f"{precision_score(y_te, pred, zero_division=0):.3f}")
c[4].metric("F1", f"{f1_score(y_te, pred):.3f}")
fpr, tpr, _ = roc_curve(y_te, proba)
st.plotly_chart(px.area(x=fpr, y=tpr, labels={"x": "False positive rate", "y": "True positive rate"},
                        title="ROC curve"), width="stretch")
if not balanced:
    st.warning("Without class weighting the model rarely predicts the minority class at threshold 0.5 → low recall.")
