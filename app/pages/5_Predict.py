import plotly.graph_objects as go
import streamlit as st

from utils import load_data, load_final_model, page_header, prep

page_header("5 · Predict for one person", "Inference with the final tuned model.")
bundle = load_final_model()
model, thr = bundle["model"], bundle["threshold"]
df = load_data()

yn = lambda label, default=False: 1.0 if st.checkbox(label, default) else 0.0

with st.form("profile"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Demographics**")
        region = st.selectbox("Region", sorted(df["region"].unique()),
                              index=sorted(df["region"].unique()).index("Europe & Central Asia"))
        age = st.slider("Age", 15, 99, 30)
        educ = st.radio("Education", [1, 2, 3], index=1, horizontal=True,
                        format_func={1: "Primary", 2: "Secondary", 3: "Tertiary"}.get)
        inc_q = st.select_slider("Income quintile in country", [1, 2, 3, 4, 5], 3)
        female = yn("Female"); rural = yn("Lives in rural area"); in_wf = yn("In the workforce", True)
    with c2:
        st.markdown("**Finance**")
        account_fin = yn("Has a bank / financial-institution account", True)
        account_mob = yn("Has a mobile-money account")
        debit = yn("Has a debit card", True); saved = yn("Saved in the past year")
        borrowed = yn("Borrowed in the past year")
        st.markdown("**Digital**")
        internet = yn("Uses the internet", True); phone = yn("Owns a mobile phone", True)
        digpay = yn("Made/received a digital payment", True); merch = yn("Paid a merchant digitally")
    with c3:
        st.markdown("**Payments received / made**")
        wages = yn("Receives wages", True); transfers = yn("Receives government transfers")
        pensions = yn("Receives a government pension"); agri = yn("Receives agricultural payments")
        utilities = yn("Pays utility bills", True)
        sent = yn("Sent a domestic remittance"); recv = yn("Received a domestic remittance")
        intl = yn("Received an international remittance")
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    x = prep.single_respondent_frame({
        "region": region, "age": age, "educ": educ, "inc_q": inc_q, "female": female, "rural": rural,
        "in_workforce": in_wf, "account_fin": account_fin, "account_mob": account_mob, "debit_card": debit,
        "saved": saved, "borrowed": borrowed, "internet_use": internet, "mobile_phone": phone,
        "any_dig_payment": digpay, "merchant_dig_pay": merch, "recv_wages": wages, "recv_transfers": transfers,
        "recv_pensions": pensions, "recv_agri": agri, "paid_utilities": utilities, "sent_dom_remit": sent,
        "recv_dom_remit": recv, "recv_intl_remit": intl})
    p = float(model.predict_proba(x)[:, 1][0])
    flag = p >= thr
    c1, c2 = st.columns([1, 2])
    c1.metric("Risk score", f"{p:.2f}", help="Model probability (class-weighted, so read it as a risk ranking)")
    c1.markdown(f"Decision threshold: **{thr:.2f}**")
    (c1.error if flag else c1.success)("Flagged as **financially vulnerable**" if flag else "**Not** flagged as vulnerable")
    gauge = go.Figure(go.Indicator(mode="gauge+number", value=p, gauge={
        "axis": {"range": [0, 1]}, "threshold": {"line": {"color": "red", "width": 4}, "value": thr}}))
    c2.plotly_chart(gauge, width="stretch")
    st.caption(f"Model: {bundle['name']}. Engineered features computed automatically: "
               f"digital_score={int(x['digital_score'][0])}, n_income_sources={int(x['n_income_sources'][0])}, "
               f"fin_activity={int(x['fin_activity'][0])}.")
    st.warning("Ethics note: this is a research prototype. It should support, not replace, human decisions, "
               "and must not be used to deny anyone credit or services.")
