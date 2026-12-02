import ast

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from utils import AMBER, INK, MIST, MODEL_COLORS, PLOT_TEMPLATE, TEAL, load_csv, load_json, metrics_at, page_setup

page_setup("Model evaluation", "📊")
meta = load_json("model_metadata.json")
test = meta["test_metrics"]
comparison = load_csv("model_comparison.csv", index_col=0)
cv = load_csv("cv_summary.csv", index_col=0)
val_pred = load_csv("val_predictions.csv")
test_pred = load_csv("test_predictions.csv")
importance = load_csv("permutation_importance.csv")
fair_type = load_csv("fairness_animal_type.csv")
fair_sex = load_csv("fairness_sex.csv")
MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]
CHOSEN = meta["model_name"]

st.title("Model evaluation")
st.markdown(f"Three models were tuned with 5-fold cross-validation on 2017–2024, compared on 2025, and the "
            f"winner (**{CHOSEN}**, threshold **{meta['threshold']:.2f}**) was scored once on 2026.")

k = st.columns(5)
k[0].metric("Recall", f"{test['TPR (recall)']:.2f}", help="Share of non-live animals that were flagged")
k[1].metric("Specificity", f"{test['TNR (specificity)']:.2f}", help="Share of live-outcome animals not flagged")
k[2].metric("Precision", f"{test['precision']:.2f}", help="Share of flagged animals that had a non-live outcome")
k[3].metric("ROC-AUC", f"{test['ROC-AUC']:.3f}")
k[4].metric("PR-AUC", f"{test['PR-AUC']:.3f}", help=f"Random guessing ≈ {test_pred['y_true'].mean():.3f}")
st.caption(f"Test set: {len(test_pred):,} cats and dogs that arrived in 2026, never used for training or tuning.")

tab_cmp, tab_curves, tab_thr, tab_imp, tab_fair = st.tabs(
    ["Model comparison", "ROC and PR curves", "Threshold explorer", "Feature importance", "Fairness check"])

with tab_cmp:
    st.markdown("**Cross-validation on 2017–2024** (scoring: PR-AUC)")
    cv_view = cv.copy()
    cv_view["best_params"] = cv_view["best_params"].apply(
        lambda s: ", ".join(f"{k}={v}" for k, v in ast.literal_eval(s).items()))
    cv_view = cv_view.rename(columns={"cv_pr_auc": "CV PR-AUC", "cv_pr_auc_std": "Std across folds",
                                      "train_pr_auc": "Training PR-AUC", "overfit_gap": "Overfitting gap",
                                      "fit_minutes": "Search time (min)", "best_params": "Best settings"})
    st.dataframe(cv_view.style.format(precision=3), width="stretch")

    st.markdown("**Validation on 2025** (each model at its own tuned threshold)")
    cmp = comparison.rename(columns={"TPR (recall)": "Recall", "precision": "Precision", "threshold": "Threshold",
                                     "cv_pr_auc": "CV PR-AUC", "overfit_gap": "Overfitting gap"})
    st.dataframe(cmp.style.format(precision=3).highlight_max(subset=["PR-AUC"], color="#D7EBE8"),
                 width="stretch")

    long = comparison[["PR-AUC", "ROC-AUC", "F2", "TPR (recall)", "precision"]].reset_index(names="Model").melt(
        id_vars="Model", var_name="Metric", value_name="Score")
    fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group", template=PLOT_TEMPLATE,
                 color_discrete_map=MODEL_COLORS, text_auto=".2f")
    fig.update_layout(height=380, yaxis_range=[0, 1], margin=dict(l=10, r=10, t=20, b=10),
                      legend=dict(orientation="h", y=1.08, title=""))
    st.plotly_chart(fig, width="stretch")
    st.caption("Random Forest had the best cross-validated and validation PR-AUC. It also shows the largest gap "
               "between training and cross-validation scores, so it memorises part of the training data, but its "
               "validation score still beats the other two.")

with tab_curves:
    split = st.radio("Data", ["Validation (2025)", "Test (2026)"], horizontal=True)
    preds = val_pred if split.startswith("Validation") else test_pred
    y = preds["y_true"].to_numpy()
    roc_fig, pr_fig = go.Figure(), go.Figure()
    for name in MODELS:
        fpr, tpr, _ = roc_curve(y, preds[name])
        prec, rec, _ = precision_recall_curve(y, preds[name])
        width = 3.5 if name == CHOSEN else 2
        roc_fig.add_scatter(x=fpr, y=tpr, name=name, line=dict(color=MODEL_COLORS[name], width=width))
        pr_fig.add_scatter(x=rec, y=prec, name=name, line=dict(color=MODEL_COLORS[name], width=width))
    roc_fig.add_scatter(x=[0, 1], y=[0, 1], name="Random guess", line=dict(dash="dash", color=INK, width=1))
    pr_fig.add_hline(y=y.mean(), line_dash="dash", line_color=INK,
                     annotation_text=f"random guess {y.mean():.3f}", annotation_position="top right")
    roc_fig.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="Recall")
    pr_fig.update_layout(title="Precision–recall curve", xaxis_title="Recall", yaxis_title="Precision")
    left, right = st.columns(2)
    for col, fig in [(left, roc_fig), (right, pr_fig)]:
        fig.update_layout(template=PLOT_TEMPLATE, height=420, margin=dict(l=10, r=10, t=40, b=10),
                          legend=dict(orientation="h", y=-0.2))
        col.plotly_chart(fig, width="stretch")
    st.caption("With only about 7–8% positives, the precision–recall curve is the more honest picture: "
               "ROC curves look good even when many flagged animals are false alarms.")

with tab_thr:
    st.markdown("A model gives a score between 0 and 1; the threshold decides which scores become a flag. "
                "Lower thresholds catch more at-risk animals but raise more false alarms. "
                "The threshold was chosen on **2025** to maximise F2, which counts recall twice as much as precision.")
    left, right = st.columns([1, 2])
    model = left.selectbox("Model", MODELS, index=MODELS.index(CHOSEN))
    default_thr = float(comparison.loc[model, "threshold"])
    thr = left.slider("Threshold", 0.05, 0.95, default_thr, 0.01)
    m = metrics_at(val_pred["y_true"], val_pred[model], thr)
    left.metric("Recall", f"{m['Recall (TPR)']:.2f}")
    left.metric("Precision", f"{m['Precision']:.2f}")
    left.metric("Animals flagged", f"{m['flagged_share']:.0%}")
    left.caption(f"Tuned threshold for {model}: {default_thr:.2f}")

    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curve = pd.DataFrame([{k: v for k, v in metrics_at(val_pred["y_true"], val_pred[model], t).items()
                           if k in ["Recall (TPR)", "Precision", "F2"]} | {"Threshold": t} for t in grid])
    curve = curve.melt(id_vars="Threshold", var_name="Metric", value_name="Score")
    fig = px.line(curve, x="Threshold", y="Score", color="Metric", template=PLOT_TEMPLATE,
                  color_discrete_sequence=[AMBER, INK, TEAL])
    fig.add_vline(x=thr, line_dash="dash", line_color=INK)
    fig.update_layout(height=360, yaxis_range=[0, 1], margin=dict(l=10, r=10, t=20, b=10),
                      legend=dict(orientation="h", y=1.1, title=""))
    right.plotly_chart(fig, width="stretch")

    cm = m["cm"]
    fig = px.imshow(cm, text_auto=True, color_continuous_scale=[MIST, TEAL], template=PLOT_TEMPLATE,
                    x=["Predicted: live", "Predicted: non-live"], y=["Actual: live", "Actual: non-live"])
    fig.update_layout(coloraxis_showscale=False, height=300, margin=dict(l=10, r=10, t=20, b=10))
    right.plotly_chart(fig, width="stretch")
    right.caption(f"On 2025: {cm[1, 1]} of {cm[1].sum()} non-live animals flagged, "
                  f"with {cm[0, 1]} false alarms among {cm[0].sum():,} live-outcome animals.")

with tab_imp:
    imp = importance.sort_values("importance_mean").tail(15)
    fig = px.bar(imp, x="importance_mean", y="feature", orientation="h", error_x="importance_std",
                 template=PLOT_TEMPLATE, color_discrete_sequence=[TEAL],
                 labels={"importance_mean": "Drop in PR-AUC when the feature is shuffled", "feature": ""})
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Permutation importance on the 2026 test animals: each feature is shuffled in turn and the fall in "
               "PR-AUC is measured. The intake condition and the animal's age carry most of the signal.")

with tab_fair:
    st.markdown("Does the model work equally well for different groups? Results on the 2026 test animals at "
                f"threshold {meta['threshold']:.2f}.")
    fmt = {"recall": "{:.2f}", "precision": "{:.2f}", "false_positive_rate": "{:.2f}"}
    left, right = st.columns(2)
    left.markdown("**By animal type**")
    left.dataframe(fair_type.style.format(fmt), hide_index=True, width="stretch")
    right.markdown("**By recorded sex**")
    right.dataframe(fair_sex.style.format(fmt), hide_index=True, width="stretch")
    st.markdown(
        """
        - Cats are caught slightly more often than dogs and with fewer false alarms. Dogs have more false alarms
          (about 12% of live-outcome dogs are flagged), so a dog flag deserves a little more scepticism.
        - Male and female animals get similar recall. The "UNKNOWN" group is tiny and almost all of its animals
          died: an unknown sex usually means the animal arrived dead or dying, so it was **not** used as a feature.
        """
    )
