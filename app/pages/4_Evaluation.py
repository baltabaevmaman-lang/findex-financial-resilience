import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from utils import load_metrics, load_test_predictions, page_header

page_header("4 · Model evaluation dashboard", "Tuned models compared on the untouched 20 % test set.")
m = load_metrics()
preds = load_test_predictions()
y = preds["y_true"]
models = [c for c in preds.columns if c != "y_true"]

st.subheader("Test-set metrics (threshold chosen on the validation set to maximise F1)")
res = pd.DataFrame(m["results"]).T
st.dataframe(res.style.format("{:.3f}").highlight_max(axis=0, subset=["ROC-AUC", "PR-AUC", "F1", "TPR (Recall)"],
                                                      color="#c6efce"), width="stretch")
st.success(f"**Final model: {m['best_model']}** — selected by the highest test PR-AUC (primary metric for an "
           f"imbalanced target with {100 * m['positive_rate']:.1f}% positives).")

c1, c2 = st.columns(2)
roc, pr = go.Figure(), go.Figure()
for name in models:
    fpr, tpr, _ = roc_curve(y, preds[name])
    roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} ({roc_auc_score(y, preds[name]):.3f})"))
    if "Dummy" in name:
        continue  # no-skill baseline is shown as the dashed horizontal line
    p, r, _ = precision_recall_curve(y, preds[name])
    pr.add_trace(go.Scatter(x=r, y=p, name=f"{name} ({average_precision_score(y, preds[name]):.3f})"))
roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="grey"), showlegend=False))
roc.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
pr.add_hline(y=y.mean(), line_dash="dash", line_color="grey", annotation_text="no-skill baseline")
pr.update_layout(title="Precision–Recall curves", xaxis_title="Recall", yaxis_title="Precision")
c1.plotly_chart(roc, width="stretch")
c2.plotly_chart(pr, width="stretch")

st.subheader("Threshold trade-off")
c1, c2 = st.columns([1, 2])
name = c1.selectbox("Model", [x for x in models if "Dummy" not in x],
                    index=[x for x in models if "Dummy" not in x].index(m["best_model"]))
thr = c1.slider("Decision threshold", 0.05, 0.95, float(round(m["thresholds"][name], 2)), 0.01)
pred = (preds[name] >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
c1.metric("Recall (TPR)", f"{recall_score(y, pred):.3f}")
c1.metric("Precision", f"{precision_score(y, pred, zero_division=0):.3f}")
c1.metric("Specificity (TNR)", f"{tn / (tn + fp):.3f}")
c1.metric("F1", f"{f1_score(y, pred):.3f}")
cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["True: can raise", "True: cannot raise"],
                  columns=["Pred: can raise", "Pred: cannot raise"])
c2.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion matrix"),
                width="stretch")
c2.caption("Lower threshold → find more vulnerable people (higher recall) but more false alarms (lower precision).")

st.subheader(f"Permutation importance – {m['best_model']}")
imp = pd.Series(m["permutation_importance"]).sort_values(ascending=True).tail(15)
st.plotly_chart(px.bar(imp, orientation="h", labels={"value": "drop in PR-AUC", "index": "feature"}),
                width="stretch")
