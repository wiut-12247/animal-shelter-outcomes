import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import AMBER, INK, PLOT_TEMPLATE, SLATE, TEAL, load_clean, load_csv, load_json, load_raw, page_setup

page_setup("Preprocessing", "🧹")
st.title("How the data was prepared")
st.markdown("Every step fixes a problem found while exploring the raw data. Steps that learn from the data "
            "(imputation, scaling, encoding) were fitted on the 2017–2024 training years only.")

log = load_csv("cleaning_log.csv", folder="processed")
cfg = load_json("feature_config.json", folder="processed")
clean = load_clean()
raw = load_raw()

tab_rows, tab_leak, tab_age, tab_missing, tab_features, tab_scale, tab_split = st.tabs(
    ["Rows removed", "Leakage", "Age error", "Missing values", "Features", "Scaling", "Train / validation / test"])

with tab_rows:
    fig = go.Figure(go.Funnel(y=log["step"], x=log["rows_after"], marker_color=TEAL,
                              textinfo="value+percent initial"))
    fig.update_layout(template=PLOT_TEMPLATE, height=340, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        """
        - **Cats and dogs only.** They make up most records and share comparable information; birds, livestock,
          wildlife and other animals follow different processes.
        - **Owner-requested euthanasia removed.** 92% of these animals were euthanised: the decision is made before
          they arrive, so there is nothing to predict.
        - **No rows were deleted for missing values or outliers.** Impossible values were corrected and gaps are
          handled inside the pipeline.
        """
    )

with tab_leak:
    st.markdown("These columns are only filled in **after** the outcome. Keeping them would let the model "
                "read the answer, so they were removed.")
    sub = raw[raw["Animal type"].isin(["CAT", "DOG"])]
    leak = pd.DataFrame({
        "Owner recorded (%)": sub.groupby("Outcome type")["Animal owner"].apply(lambda s: s.notna().mean() * 100),
        "Kennel = FREEZER (%)": sub.groupby("Outcome type")["Kennel number/location"].apply(
            lambda s: (s == "FREEZER").mean() * 100),
        "Neutered or spayed (%)": sub.groupby("Outcome type")["Sex of animal"].apply(
            lambda s: s.isin(["N", "S"]).mean() * 100),
    }).round(1)
    st.dataframe(leak, width="stretch")
    st.markdown(
        """
        | Column | Why it leaks |
        |---|---|
        | Animal owner | Recorded for 100% of adopted animals but about a third of euthanised ones: it is the **new** owner |
        | Kennel location | "FREEZER" means the animal has died |
        | Outcome subtype, outcome condition, departure date | They describe the outcome itself |
        | Neutered status (from the sex code) | The shelter neuters animals **before adoption**: 99.8% of adopted underage kittens and puppies are recorded as neutered, but only about 3% of those that died |
        """
    )

with tab_age:
    st.markdown("The text age column (\"Pet's age\") turned out to describe the animal's age on the **download "
                "date**, not at intake, so old records look years older than they were. The model uses the age "
                "calculated from the date of birth at intake instead.")
    imp = pd.to_datetime(raw["Impound date and time"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    dob = pd.to_datetime(raw["Pet's date of birth"], format="%Y/%m/%d %I:%M:%S %p", errors="coerce")
    years_txt = raw["Pet's age"].str.extract(r"(\d+)\s*YEAR")[0].astype(float)
    gap = (years_txt - (imp - dob).dt.days / 365.25).groupby(imp.dt.year).median().reset_index()
    gap.columns = ["year", "gap"]
    fig = px.bar(gap, x="year", y="gap", template=PLOT_TEMPLATE, color_discrete_sequence=[AMBER],
                 labels={"year": "Intake year", "gap": "Text age minus true age (years)"})
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")

with tab_missing:
    miss = (raw.isna().mean() * 100).round(2)
    miss = miss[miss > 0].sort_values()
    fig = px.bar(miss, orientation="h", template=PLOT_TEMPLATE, color_discrete_sequence=[AMBER],
                 labels={"value": "% of records missing", "index": ""})
    fig.update_layout(showlegend=False, height=420, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        """
        | Column | Decision |
        |---|---|
        | Surrender reason, acquired from | Only asked for owner surrenders, so other animals are labelled NOT SURRENDERED |
        | Bite history | Missing and "U" labelled UNKNOWN; having any record at all already signals higher risk |
        | Date of birth | Age left missing; filled with the training median inside the pipeline, plus a "missing" indicator |
        | Jurisdiction | Spelling variants merged (COUNTY / MONTG_CO, G-BURG, R / RO); missing labelled UNKNOWN |
        | Age columns in years and months | Not used: they disagree with the date of birth |
        """
    )

with tab_features:
    st.markdown(
        """
        | Feature | How it was made |
        |---|---|
        | `age_at_intake` | Intake date minus date of birth; negative ages and cats or dogs over 25 set to missing |
        | `prev_impounds` | Number of earlier impounds of the same animal (only past visits) |
        | `condition_group` | 62 intake conditions grouped into 9 groups by medical or behavioural meaning |
        | `primary_breed`, `mixed_breed` | First breed listed, and whether the animal is a mix |
        | `primary_colour`, `multi_colour` | First colour listed, and whether several colours are listed |
        | `has_collar` | Whether any collar or harness was described |
        | `intake_month`, `intake_weekday`, `intake_hour` | From the intake date and time |
        """
    )
    grp = clean.groupby("condition_group")["non_live"].agg(rate="mean", animals="size").reset_index()
    grp = grp[grp["animals"] >= 20].sort_values("rate")
    grp["rate_pct"] = grp["rate"] * 100
    fig = px.bar(grp, x="rate_pct", y="condition_group", orientation="h", template=PLOT_TEMPLATE,
                 color_discrete_sequence=[TEAL], hover_data={"animals": ":,"},
                 labels={"rate_pct": "Non-live outcome (%)", "condition_group": "Intake condition group"})
    fig.add_vline(x=clean["non_live"].mean() * 100, line_dash="dash", line_color=AMBER)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")

with tab_scale:
    feature = st.selectbox("Feature", cfg["skewed_counts"] + cfg["numeric"])
    vals = clean[feature].dropna().astype(float)
    transformed = np.log1p(vals) if feature in cfg["skewed_counts"] else vals
    transformed = (transformed - transformed.mean()) / transformed.std()
    left, right = st.columns(2)
    left.plotly_chart(px.histogram(vals, nbins=30, template=PLOT_TEMPLATE, color_discrete_sequence=[SLATE],
                                   title="Original values").update_layout(showlegend=False), width="stretch")
    right.plotly_chart(px.histogram(transformed, nbins=30, template=PLOT_TEMPLATE, color_discrete_sequence=[TEAL],
                                    title=("log(1 + x), then standardised" if feature in cfg["skewed_counts"]
                                           else "Standardised")).update_layout(showlegend=False), width="stretch")
    st.caption("Standardising gives mean 0 and standard deviation 1, so no feature dominates Logistic Regression "
               "because of its units. Tree models do not need it, but it does them no harm.")

with tab_split:
    split = clean.groupby(pd.cut(clean["impound_year"], [2016, 2024, 2025, 2026],
                                 labels=["Training (2017–2024)", "Validation (2025)", "Test (2026)"]),
                          observed=True)["non_live"].agg(animals="size", rate="mean").reset_index()
    split.columns = ["Set", "Animals", "Non-live rate"]
    split["Non-live rate"] = (split["Non-live rate"] * 100).round(2).astype(str) + "%"
    split["Used for"] = ["Fitting and cross-validated tuning", "Comparing models and choosing the threshold",
                         "One final, honest score"]
    st.dataframe(split, hide_index=True, width="stretch")
    st.caption("The split is by intake date, not random: the model learns from the past and is tested on the "
               "future, as it would be in real use. The non-live rate falls slightly over time, which a random "
               "split would hide.")
