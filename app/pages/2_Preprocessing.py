import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from utils import load_data, load_raw_sample, page_header, prep

page_header("2 · Preprocessing choices", "From 144,090 raw survey records to a clean modelling table.")
df = load_data()
raw = load_raw_sample()

st.subheader("Step 1 – Cleaning pipeline")
steps = pd.DataFrame([
    ["Load raw CSV", "144,090 rows × 199 columns", "single official World Bank source"],
    ["Keep respondents asked fin24", "102,954 rows", "42 mostly high-income economies were not asked → structural missingness, cannot impute a target"],
    ["Drop 'don't know' / 'refused' (codes 8–9)", f"{len(df):,} rows", "non-substantive answers are not a valid label"],
    ["Build target cannot_raise = (fin24 == 7)", f"{100 * df[prep.TARGET].mean():.2f}% positive", "binary policy question"],
    ["Recode survey codes", "1=yes, 2=no → 1/0; DK/refused → NaN", "a 'don't know' is missing information, not a 'no'"],
    ["Correct age error", f"{int(df['age'].isna().sum())} ages set to NaN", "spike of 279 respondents at exactly 100 (vs 24 at 99) = top-code"],
    ["Check duplicates", "0 duplicate records / respondent ids", "avoid double counting"],
    ["Exclude leakage variables", "fin24a–fin24d removed", "follow-up questions answered after fin24"],
], columns=["Step", "Result", "Why"])
st.dataframe(steps, hide_index=True, width="stretch")

if not raw.empty:
    with st.expander("Raw age distribution (shows the spike at 100)"):
        st.plotly_chart(px.histogram(raw, x="age", nbins=86), width="stretch")

st.subheader("Step 2 – Missing values")
miss = (df[prep.ALL_FEATURES].isna().mean() * 100).sort_values(ascending=False)
miss = miss[miss > 0].rename("% missing").reset_index().rename(columns={"index": "feature"})
st.plotly_chart(px.bar(miss, x="feature", y="% missing", title="Missing values after recoding (before imputation)"),
                width="stretch")

c1, c2 = st.columns(2)
feat = c1.selectbox("Try an imputation strategy on a feature", ["age", "inc_q", "educ", "n_income_sources"])
strategy = c2.radio("Strategy", ["median", "mean", "most_frequent"], horizontal=True)
imp = SimpleImputer(strategy=strategy).fit(df[[feat]])
filled = imp.transform(df[[feat]]).ravel()
st.write(f"Imputed value for **{feat}** with **{strategy}**: `{imp.statistics_[0]:.2f}` "
         f"(fills {int(df[feat].isna().sum()):,} missing values). "
         "The final pipeline uses **median** for numeric features (robust to skew) and **most frequent** for binary "
         "features, plus a missing-indicator column, all fitted on the training set only.")

st.subheader("Step 3 – Scaling")
scaler_name = st.radio("Scaler", ["None", "StandardScaler (used)", "MinMaxScaler", "RobustScaler"], horizontal=True)
x = pd.Series(filled, name=feat)
scalers = {"StandardScaler (used)": StandardScaler(), "MinMaxScaler": MinMaxScaler(), "RobustScaler": RobustScaler()}
if scaler_name != "None":
    x = pd.Series(scalers[scaler_name].fit_transform(x.to_frame()).ravel(), name=feat)
c1, c2 = st.columns([2, 1])
c1.plotly_chart(px.histogram(x, nbins=40, title=f"{feat} after {scaler_name}"), width="stretch")
c2.write(x.describe().round(3))
st.caption("Scaling matters for Logistic Regression (gradient-based, regularised); tree models are scale-invariant.")

st.subheader("Step 4 – Encoding & feature engineering")
st.markdown("""
* `region` → **one-hot encoding** (7 dummy columns, no artificial order).
* Engineered features:
  * `digital_score` = internet + mobile phone + digital payment + mobile-money account (0–4)
  * `n_income_sources` = wages + government transfers + pensions + agricultural payments received (0–4)
  * `fin_activity` = formal account + saved + borrowed (0–3)
  * `young` = age < 25
""")
eng = st.selectbox("Engineered feature", ["digital_score", "n_income_sources", "fin_activity", "young"])
g = df.groupby(eng)[prep.TARGET].mean().mul(100).reset_index(name="% cannot raise")
st.plotly_chart(px.bar(g, x=eng, y="% cannot raise", title=f"Target rate by {eng}"), width="stretch")

st.subheader("Step 5 – Split")
st.markdown("Stratified **60 % train / 20 % validation / 20 % test** (random_state = 42). "
            "Validation is used only to choose the decision threshold; the test set is used once for the final comparison.")
