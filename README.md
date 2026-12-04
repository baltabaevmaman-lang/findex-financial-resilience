# Predicting financial vulnerability with the Global Findex 2025 microdata

End-to-end machine-learning project for **6COSC017C-n Machine Learning and Data Analytics (CW1)**.

**Question:** which adults *cannot come up with emergency money* (1/20 of their country's GNI per capita within
30 days), and can we identify them from demographic, income, employment and digital-inclusion characteristics?

* **Data:** World Bank (2025) *The Global Findex Database 2025* – individual-level world microdata, survey year 2024
  (144,090 respondents, 199 variables, 140 economies). <https://microdata.worldbank.org/catalog/7860>,
  DOI [10.48529/bk9n-8r43](https://doi.org/10.48529/bk9n-8r43)
* **Task:** supervised binary classification, imbalanced target (6.2 % positive) — 99,641 respondents in 98 economies
* **Models:** Logistic Regression, Random Forest, Histogram Gradient Boosting (tuned with `RandomizedSearchCV`)
* **Live app:** <https://findex-vulnerability.streamlit.app>
* **Repository:** <https://github.com/baltabaevmaman-lang/findex-financial-resilience>

## Results (held-out test set, 19,929 respondents)

| Model | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| Baseline (Dummy) | 0.500 | 0.062 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.781 | 0.183 | 0.416 | 0.193 | 0.263 |
| Gradient Boosting | 0.793 | 0.205 | 0.393 | 0.218 | 0.281 |
| **Random Forest (final)** | **0.791** | **0.207** | 0.356 | 0.225 | 0.276 |

Thresholds were chosen on a separate validation set (max F1). PR-AUC is the primary metric because of class imbalance.

## Repository structure

```
├── app/                     Streamlit multi-page app
│   ├── Home.py              entry point
│   ├── utils.py             cached loaders shared by all pages
│   └── pages/               1 Data Exploration · 2 Preprocessing · 3 Model Training · 4 Evaluation · 5 Predict
├── data/
│   ├── raw/                 put the World Bank download here (not committed, see below)
│   └── processed/           cleaned modelling table used by the app (parquet)
├── models/                  final model, metrics and test-set predictions produced by the notebook
├── notebooks/
│   └── findex_financial_resilience.ipynb   load → EDA → preparation → training → evaluation
├── reports/figures/         figures exported by the notebook
├── src/prep.py              cleaning + feature engineering (shared by notebook and app)
├── requirements.txt         pinned dependencies
├── pyproject.toml, uv.lock  locked environment (uv)
├── Dockerfile               full containerisation of the app
└── LICENSE                  MIT (code only)
```

## Setup

Requires **Python 3.12+**.

### Option A – pip
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Option B – uv (exact locked versions)
```bash
uv sync --group notebook
```

### Option C – Docker
```bash
docker build -t findex-ml .
docker run -p 8501:8501 findex-ml   # open http://localhost:8501
```

## Get the data
The raw microdata are distributed free of charge by the World Bank Microdata Library after registration and are not
redistributed here. Download `WLD_2024_FINDEX_v02_M_CSV.zip` from
<https://microdata.worldbank.org/catalog/7860> → *Get Microdata*, and place the zip (or the extracted CSV) in
`data/raw/`. The code reads either form.

## Run the notebook
```bash
jupyter lab notebooks/findex_financial_resilience.ipynb
# or headless:
jupyter nbconvert --to notebook --execute --inplace notebooks/findex_financial_resilience.ipynb
```
Running the notebook (~5 min on 2 CPU cores) regenerates everything in `models/`, `data/processed/` and `reports/figures/`.
All random steps use `random_state=42`.

## Run the app
```bash
streamlit run app/Home.py
```
The app only needs `data/processed/` and `models/metrics.json`, which are committed, so it runs without the raw download.
The final Random Forest file (`models/final_model.joblib`, 12 MB) is not committed; if it is missing, the app refits it once
from the tuned hyper-parameters in `metrics.json` with the same split and `random_state=42`, which reproduces the notebook
model exactly (max. difference in predicted probabilities 2e-16).

### Deploy on Streamlit Community Cloud
1. Push this repository to GitHub.
2. Go to <https://share.streamlit.io> → *Create app* → choose the repository, branch `main`, main file `app/Home.py`.
3. Under *Advanced settings* select Python 3.12 or 3.13 → *Deploy*.

## Data citation and terms
Development Research Group, Finance and Private Sector Development Unit, World Bank (2025) *The Global Findex
Database 2025 (FINDEX 2025)*, Ref. WLD_2024_FINDEX_v02_M. Dataset downloaded from the World Bank Microdata Library,
<https://microdata.worldbank.org/catalog/7860>, 30 November 2026. Data collected by Gallup, Inc. as part of the Gallup World Poll.
Use follows the World Bank Microdata Library terms of use; no attempt is made to identify respondents.

## Licence
Code: MIT (see `LICENSE`). Data: World Bank, under the Microdata Library terms of use.
