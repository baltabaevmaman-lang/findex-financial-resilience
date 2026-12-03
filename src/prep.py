"""
Shared data-preparation code for the Findex 2025 financial-resilience project.

The same functions are used by the Jupyter notebook and by the Streamlit app,
so that both always apply exactly the same cleaning and feature engineering.

Target
------
fin24 = "What would be the MAIN source of money you would use to come up with
[1/20 of GNI per capita] within the next 30 days?"
    1 Savings, 2 Family/friends, 3 Money from working, 4 Loan,
    5 Selling assets, 6 Other source, 7 Could NOT come up with the money,
    8 Don't know, 9 Refused

cannot_raise = 1 if fin24 == 7 (financially vulnerable), 0 if fin24 in 1..6.
Codes 8/9 (non-substantive answers) and respondents who were not asked
(mostly high-income economies) are removed.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "findex_microdata_2025_labelled_update112425.csv"
RAW_ZIP = ROOT / "data" / "raw" / "WLD_2024_FINDEX_v02_M_CSV.zip"  # original World Bank download
PROCESSED = ROOT / "data" / "processed" / "findex_model_data.parquet"
MODELS_DIR = ROOT / "models"

TARGET = "cannot_raise"
RANDOM_STATE = 42

# Columns we keep from the 199 raw variables
RAW_COLUMNS = [
    "economy", "economycode", "regionwb", "wgt", "female", "age", "educ", "inc_q",
    "emp_in", "urbanicity", "account_fin", "account_mob", "saved", "borrowed",
    "fin2", "internet_use", "con1", "anydigpayment", "merchantpay_dig",
    "receive_wages", "receive_transfers", "receive_pensions", "receive_agriculture",
    "pay_utilities", "fh1", "fh2", "fh2a", "fin24",
]

# Human-readable descriptions (used in the app and the report)
FEATURE_LABELS = {
    "age": "Age (years)",
    "educ": "Education (1=primary or less, 2=secondary, 3=tertiary)",
    "inc_q": "Household income quintile within country (1=poorest, 5=richest)",
    "female": "Female",
    "in_workforce": "In the workforce",
    "rural": "Lives in a rural area",
    "account_fin": "Has a financial-institution account",
    "account_mob": "Has a mobile-money account",
    "saved": "Saved in the past 12 months",
    "borrowed": "Borrowed in the past 12 months",
    "debit_card": "Has a debit card",
    "internet_use": "Used the internet in the past 3 months",
    "mobile_phone": "Owns a mobile phone",
    "any_dig_payment": "Made or received a digital payment",
    "merchant_dig_pay": "Made a digital merchant payment",
    "recv_wages": "Received wage payments",
    "recv_transfers": "Received government transfers",
    "recv_pensions": "Received a government pension",
    "recv_agri": "Received payment for agricultural goods",
    "paid_utilities": "Paid a utility bill",
    "sent_dom_remit": "Sent a domestic remittance",
    "recv_dom_remit": "Received a domestic remittance",
    "recv_intl_remit": "Received an international remittance",
    "digital_score": "Digital-inclusion score (0-4, engineered)",
    "n_income_sources": "Number of income-payment types received (0-4, engineered)",
    "fin_activity": "Formal financial activity score (0-3, engineered)",
    "young": "Aged under 25 (engineered)",
    "region": "World Bank region",
}

NUMERIC_FEATURES = ["age", "educ", "inc_q", "digital_score", "n_income_sources", "fin_activity"]
BINARY_FEATURES = [
    "female", "in_workforce", "rural", "account_fin", "account_mob", "saved", "borrowed",
    "debit_card", "internet_use", "mobile_phone", "any_dig_payment", "merchant_dig_pay",
    "recv_wages", "recv_transfers", "recv_pensions", "recv_agri", "paid_utilities",
    "sent_dom_remit", "recv_dom_remit", "recv_intl_remit", "young",
]
CATEGORICAL_FEATURES = ["region"]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

CENTRAL_ASIA = ["Uzbekistan", "Kazakhstan", "Kyrgyz Republic", "Tajikistan"]


def raw_available() -> bool:
    return RAW_CSV.exists() or RAW_ZIP.exists()


def load_raw(path=None) -> pd.DataFrame:
    """Load the raw World Bank CSV (144,090 rows x 199 columns).

    Reads the unzipped CSV if present, otherwise reads directly from the original
    zip archive downloaded from the World Bank (pandas can read a zipped CSV).
    """
    if path is None:
        path = RAW_CSV if RAW_CSV.exists() else RAW_ZIP
    return pd.read_csv(path, low_memory=False)


def _yes_no(series: pd.Series) -> pd.Series:
    """Survey yes/no item: 1=yes, 2=no, 3=don't know, 4=refused -> 1 / 0 / NaN."""
    return series.map({1: 1.0, 2: 0.0})


def _received(series: pd.Series) -> pd.Series:
    """Payment items: 1-3 = received (account / cash / other), 4 = did not, 5 = don't know."""
    return series.map({1: 1.0, 2: 1.0, 3: 1.0, 4: 0.0})


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Select rows/columns, build the target and recode survey codes.

    Steps (each one is justified in the report):
      1. keep only respondents who were asked fin24 and gave a substantive answer
      2. build the binary target
      3. recode survey codes into 0/1, treating "don't know"/"refused" as missing
      4. correct the age outlier (spike at exactly 100 = top-code) by setting it to NaN
      5. drop exact duplicate rows (none expected, but checked)
    """
    # 5. duplicates are checked on the FULL raw record (all 199 columns + respondent id);
    #    after column selection two different people can legitimately look identical.
    df = df.drop_duplicates()
    d = df[RAW_COLUMNS].copy()

    # 1-2. target
    d = d[d["fin24"].between(1, 7)].copy()
    d[TARGET] = (d["fin24"] == 7).astype(int)

    # 3. recoding
    out = pd.DataFrame(index=d.index)
    out["economy"] = d["economy"]
    out["economycode"] = d["economycode"]
    out["wgt"] = d["wgt"]
    out["region"] = d["regionwb"].str.replace(r" \(excluding high income\)", "", regex=True)

    age = d["age"].astype(float)
    age[age >= 100] = np.nan  # 279 respondents coded exactly 100 vs 24 at 99 -> top-code / error
    out["age"] = age
    out["educ"] = d["educ"].where(d["educ"].between(1, 3))
    out["inc_q"] = d["inc_q"].where(d["inc_q"].between(1, 5))

    out["female"] = d["female"].map({1: 1.0, 2: 0.0})
    out["in_workforce"] = d["emp_in"].map({1: 1.0, 2: 0.0})
    out["rural"] = d["urbanicity"].map({1: 1.0, 2: 0.0})
    for c in ["account_fin", "account_mob", "saved", "borrowed", "internet_use"]:
        out[c] = d[c].astype(float)
    out["any_dig_payment"] = d["anydigpayment"].astype(float)
    out["merchant_dig_pay"] = d["merchantpay_dig"].astype(float)
    out["debit_card"] = _yes_no(d["fin2"])
    out["mobile_phone"] = _yes_no(d["con1"])
    out["recv_wages"] = _received(d["receive_wages"])
    out["recv_transfers"] = _received(d["receive_transfers"])
    out["recv_pensions"] = _received(d["receive_pensions"])
    out["recv_agri"] = _received(d["receive_agriculture"])
    out["paid_utilities"] = _received(d["pay_utilities"])
    out["sent_dom_remit"] = _yes_no(d["fh1"])
    out["recv_dom_remit"] = _yes_no(d["fh2"])
    out["recv_intl_remit"] = _yes_no(d["fh2a"])
    out[TARGET] = d[TARGET]
    return out.reset_index(drop=True)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering: compact, interpretable indices built from related items.

    NaN-safe: a score is the sum of the items that are observed (min_count=1).
    """
    d = df.copy()
    d["digital_score"] = d[["internet_use", "mobile_phone", "any_dig_payment", "account_mob"]].sum(axis=1, min_count=1)
    d["n_income_sources"] = d[["recv_wages", "recv_transfers", "recv_pensions", "recv_agri"]].sum(axis=1, min_count=1)
    d["fin_activity"] = d[["account_fin", "saved", "borrowed"]].sum(axis=1, min_count=1)
    d["young"] = np.where(d["age"].isna(), np.nan, (d["age"] < 25).astype(float))
    return d


def build_dataset(path=None) -> pd.DataFrame:
    """Raw CSV -> cleaned + engineered modelling table."""
    return engineer(clean(load_raw(path)))


def single_respondent_frame(values: dict) -> pd.DataFrame:
    """Turn a dict of user inputs (from the app) into a one-row frame with engineered features."""
    row = {c: np.nan for c in ALL_FEATURES}
    row.update(values)
    return engineer(pd.DataFrame([row]))[ALL_FEATURES]


# ---------------------------------------------------------------------------
# Modelling helpers (used by the app to rebuild the final model reproducibly)
# ---------------------------------------------------------------------------
def make_preprocessor():
    """Same ColumnTransformer as in the notebook (imputation + indicators, scaling, one-hot)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), NUMERIC_FEATURES),
        ("bin", SimpleImputer(strategy="most_frequent", add_indicator=True), BINARY_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    ])


def train_split(df):
    """Reproduce the notebook's stratified 60/20/20 split and return the training part."""
    from sklearn.model_selection import train_test_split

    X, y = df[ALL_FEATURES], df[TARGET]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE)
    return X_train, y_train


def rebuild_final_model(df, params: dict):
    """Refit the tuned Random Forest with the hyper-parameters selected in the notebook.

    The model file (~12 MB) is too large for some upload routes, so the app can rebuild it.
    With the same data, split, parameters and random_state the forest is identical.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline

    X_train, y_train = train_split(df)
    clf = RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE, **params)
    return Pipeline([("pre", make_preprocessor()), ("clf", clf)]).fit(X_train, y_train)
