import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils import load_data, page_header, prep

page_header("1 · Data Exploration dashboard", "Filter the data and explore who is financially vulnerable.")
df = load_data()
T = prep.TARGET

# ---------------- filters ----------------
with st.sidebar:
    st.header("Filters")
    regions = st.multiselect("Region", sorted(df["region"].unique()), default=sorted(df["region"].unique()))
    pool = sorted(df.loc[df["region"].isin(regions), "economy"].unique())
    countries = st.multiselect("Economy (empty = all in selected regions)", pool)
    age_rng = st.slider("Age", 15, 99, (15, 99))
    weighted = st.checkbox("Use survey weights for rates", value=True,
                           help="The World Bank recommends weights so that each country sample represents its adult population.")

d = df[df["region"].isin(regions)]
if countries:
    d = d[d["economy"].isin(countries)]
d = d[d["age"].between(*age_rng) | d["age"].isna()]
if d.empty:
    st.warning("No data for this selection."); st.stop()


def rate(g):
    return 100 * (np.average(g[T], weights=g["wgt"]) if weighted else g[T].mean())


k1, k2, k3, k4 = st.columns(4)
k1.metric("Respondents", f"{len(d):,}")
k2.metric("Economies", d["economy"].nunique())
k3.metric("Cannot raise emergency funds", f"{rate(d):.1f}%")
k4.metric("Have a formal account", f"{100 * d['account_fin'].mean():.1f}%")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Rates by group", "Distributions", "Correlations", "World map", "Summary statistics"])

with tab1:
    c1, c2 = st.columns(2)
    for col, label, box in [("inc_q", "Income quintile (1 = poorest)", c1), ("educ", "Education (1 = primary or less)", c2),
                            ("digital_score", "Digital-inclusion score", c1), ("region", "Region", c2)]:
        g = d.groupby(col).apply(rate).reset_index(name="% cannot raise")
        g[col] = g[col].astype(str).str.replace(".0", "", regex=False)
        fig = px.bar(g, x=col, y="% cannot raise", title=f"Vulnerability by {label}", color_discrete_sequence=["#DD8452"])
        fig.update_xaxes(type="category")
        box.plotly_chart(fig, width="stretch")
    binf = st.selectbox("Compare yes/no groups for a binary feature", prep.BINARY_FEATURES,
                        format_func=lambda c: prep.FEATURE_LABELS.get(c, c))
    g = d.dropna(subset=[binf]).groupby(binf).apply(rate).reset_index(name="% cannot raise")
    g[binf] = g[binf].map({0: "No", 1: "Yes"})
    st.plotly_chart(px.bar(g, x=binf, y="% cannot raise", color=binf, title=prep.FEATURE_LABELS[binf]),
                    width="stretch")

with tab2:
    feat = st.selectbox("Feature", prep.NUMERIC_FEATURES, format_func=lambda c: prep.FEATURE_LABELS.get(c, c))
    c1, c2 = st.columns(2)
    lab = d[T].map({0: "Can raise", 1: "Cannot raise"})
    c1.plotly_chart(px.histogram(d, x=feat, color=lab, barmode="overlay", histnorm="percent",
                                 title=f"Distribution of {feat} by target"), width="stretch")
    c2.plotly_chart(px.box(d, x=lab, y=feat, color=lab, title=f"Box plot of {feat}"), width="stretch")

with tab3:
    cols = prep.NUMERIC_FEATURES + prep.BINARY_FEATURES + [T]
    corr = d[cols].corr()
    st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                              title="Correlation matrix"), width="stretch")
    st.dataframe(corr[T].drop(T).sort_values().round(3).rename("correlation with target"))

with tab4:
    g = d.groupby(["economy", "economycode"]).apply(rate).reset_index(name="% cannot raise")
    fig = px.choropleth(g, locations="economycode", color="% cannot raise", hover_name="economy",
                        color_continuous_scale="OrRd", title="Share of adults who cannot raise emergency funds")
    st.plotly_chart(fig, width="stretch")
    ca = g[g["economy"].isin(prep.CENTRAL_ASIA)]
    if not ca.empty:
        st.subheader("Central Asia")
        st.dataframe(ca[["economy", "% cannot raise"]].round(1), hide_index=True)

with tab5:
    s = d[prep.NUMERIC_FEATURES + prep.BINARY_FEATURES + [T]].describe().T
    s["variance"] = d[prep.NUMERIC_FEATURES + prep.BINARY_FEATURES + [T]].var()
    st.dataframe(s.round(3), width="stretch")
