"""Home page of the multi-page Streamlit app.

Run locally with:  streamlit run app/Home.py
"""
import numpy as np
import streamlit as st

from utils import load_data, load_metrics, page_header, prep

page_header("Financial vulnerability in the Global Findex 2025",
            "Who cannot raise emergency money within 30 days? An end-to-end machine-learning project.")

df = load_data()
metrics = load_metrics()
best = metrics["best_model"]
res = metrics["results"][best]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Respondents modelled", f"{len(df):,}")
c2.metric("Economies", df["economy"].nunique())
c3.metric("Cannot raise emergency funds", f"{100 * np.average(df[prep.TARGET], weights=df['wgt']):.1f}%",
          help="Survey-weighted share across the economies that were asked the question")
c4.metric(f"Final model: {best}", f"PR-AUC {res['PR-AUC']:.3f}", help=f"ROC-AUC {res['ROC-AUC']:.3f} on the held-out test set")

st.markdown("""
### The question
In the **Global Findex 2025** survey (World Bank, 2025) adults were asked:
*"Imagine that you have an emergency and need to pay 1/20 of your country's GNI per capita. What would be the
MAIN source of money you would use within the next 30 days?"* — one of the answers is
**"I could not come up with the money"**.

We build a classifier that predicts this answer from demographic, income, employment and
digital-inclusion characteristics, so that banks, fintechs, NGOs and governments can **target emergency-savings
products, cash transfers and financial-education programmes** at the people who need them most.

### How to use this app
| Page | What you can do |
|---|---|
| **1 Data Exploration** | interactive dashboard: filter by region/country, distributions, vulnerability rates, correlations, world map |
| **2 Preprocessing** | see every cleaning step, missing values before/after, and try different imputation / scaling choices |
| **3 Model Training** | train Logistic Regression, Random Forest or Gradient Boosting live with your own hyper-parameters |
| **4 Evaluation** | compare the tuned models on the test set: metrics table, ROC/PR curves, confusion matrix with a threshold slider |
| **5 Predict** | enter a person's profile and get the final model's risk score |

### Data source
World Bank Development Research Group (2025) *The Global Findex Database 2025: Connectivity and Financial
Inclusion in the Digital Economy* — individual-level world microdata, survey year 2024.
[microdata.worldbank.org/catalog/7860](https://microdata.worldbank.org/catalog/7860) (DOI 10.48529/bk9n-8r43).
""")
st.info("Use the sidebar on the left to move between pages.")
