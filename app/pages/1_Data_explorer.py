import pandas as pd
import plotly.express as px
import streamlit as st

from utils import AMBER, CLASS_COLORS, PLOT_TEMPLATE, TEAL, load_clean, page_setup

page_setup("Data explorer", "🔎")
df = load_clean()
df["age_band"] = pd.cut(df["age_at_intake"], [-0.01, 0.25, 1, 3, 7, 11, 30],
                        labels=["<3 months", "3-12 months", "1-3 years", "3-7 years", "7-11 years", "11+ years"])
df["age_band"] = df["age_band"].astype(str).replace("nan", "Unknown")

st.title("Data explorer")
st.markdown("Filter the cleaned shelter data and see how the non-live rate changes across groups of animals.")

with st.sidebar:
    st.header("Filter animals")
    types = st.multiselect("Animal type", ["CAT", "DOG"], default=["CAT", "DOG"])
    years = st.slider("Intake year", int(df["impound_year"].min()), int(df["impound_year"].max()),
                      (int(df["impound_year"].min()), int(df["impound_year"].max())))
    impound = st.multiselect("Impound type", sorted(df["impound_type"].unique()),
                             default=sorted(df["impound_type"].unique()))
    conditions = st.multiselect("Intake condition group", sorted(df["condition_group"].unique()),
                                default=sorted(df["condition_group"].unique()))

mask = (df["animal_type"].isin(types) & df["impound_year"].between(*years)
        & df["impound_type"].isin(impound) & df["condition_group"].isin(conditions))
view = df[mask]
if view.empty:
    st.warning("No animals match these filters. Select more groups or widen the year range in the sidebar.")
    st.stop()

overall = df["non_live"].mean()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Animals", f"{len(view):,}", f"{len(view) / len(df):.0%} of all")
c2.metric("Non-live outcomes", f"{view['non_live'].mean():.1%}",
          f"{(view['non_live'].mean() - overall) * 100:+.1f} pts vs all", delta_color="inverse")
c3.metric("Median age at intake", f"{view['age_at_intake'].median():.1f} years")
c4.metric("Returning animals", f"{(view['prev_impounds'] > 0).mean():.0%}")

tab_groups, tab_time, tab_dist, tab_table = st.tabs(
    ["Non-live rate by group", "Over time", "Distributions", "Data table"])

GROUPS = {
    "Intake condition group": "condition_group", "Age at intake": "age_band", "Animal type": "animal_type",
    "Impound type": "impound_type", "Intake subcategory": "intake_subcategory", "Bite history": "bite_history",
    "Animal control hold": "control_hold", "Size": "size", "Primary breed": "primary_breed",
    "Primary colour": "primary_colour", "Intake month": "intake_month", "Jurisdiction": "jurisdiction",
}
with tab_groups:
    left, right = st.columns([1, 3])
    label = left.selectbox("Compare by", list(GROUPS))
    min_n = left.number_input("Hide groups with fewer animals than", 0, 5000, 50, step=25)
    col = GROUPS[label]
    rates = view.groupby(col)["non_live"].agg(rate="mean", animals="size").reset_index()
    rates = rates[rates["animals"] >= min_n].sort_values("rate").tail(30)
    rates["rate_pct"] = rates["rate"] * 100
    rates[col] = rates[col].astype(str)
    fig = px.bar(rates, x="rate_pct", y=col, orientation="h", template=PLOT_TEMPLATE,
                 hover_data={"animals": ":,", "rate_pct": ":.1f"}, color_discrete_sequence=[TEAL],
                 labels={"rate_pct": "Non-live outcome (%)", col: label})
    fig.add_vline(x=overall * 100, line_dash="dash", line_color=AMBER,
                  annotation_text=f"all animals {overall:.1%}", annotation_position="top")
    fig.update_layout(height=max(320, 30 * len(rates)), margin=dict(l=10, r=10, t=40, b=10))
    right.plotly_chart(fig, width="stretch")
    if label == "Primary breed":
        right.caption("Showing the 30 breeds with the highest rates among those above the size limit.")

with tab_time:
    yearly = view.groupby(["impound_year", "animal_type"]).agg(
        intakes=("non_live", "size"), rate=("non_live", "mean")).reset_index()
    yearly["rate_pct"] = yearly["rate"] * 100
    left, right = st.columns(2)
    left.plotly_chart(px.bar(yearly, x="impound_year", y="intakes", color="animal_type", barmode="group",
                             template=PLOT_TEMPLATE, color_discrete_sequence=[TEAL, AMBER],
                             labels={"impound_year": "Year", "intakes": "Intakes", "animal_type": ""},
                             title="Intakes per year"), width="stretch")
    right.plotly_chart(px.line(yearly, x="impound_year", y="rate_pct", color="animal_type", markers=True,
                               template=PLOT_TEMPLATE, color_discrete_sequence=[TEAL, AMBER],
                               labels={"impound_year": "Year", "rate_pct": "Non-live (%)", "animal_type": ""},
                               title="Non-live rate per year"), width="stretch")
    st.caption("The models were trained on 2017–2024, validated on 2025 and tested on 2026.")

NUMERIC = {"Age at intake (years)": "age_at_intake", "Previous impounds": "prev_impounds",
           "Intake hour": "intake_hour"}
with tab_dist:
    left, right = st.columns([1, 3])
    num_label = left.selectbox("Feature", list(NUMERIC))
    normalise = left.toggle("Show as % within each outcome", value=True,
                            help="Non-live animals are only about 8% of the data, so raw counts hide their shape.")
    num_col = NUMERIC[num_label]
    fig = px.histogram(view, x=num_col, color="outcome", barmode="overlay", opacity=0.65, nbins=40,
                       histnorm="percent" if normalise else None, template=PLOT_TEMPLATE,
                       color_discrete_map=CLASS_COLORS, labels={num_col: num_label, "outcome": ""})
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08))
    right.plotly_chart(fig, width="stretch")
    right.dataframe(view.groupby("outcome")[num_col].agg(["mean", "median", "std"]).round(2), width="stretch")

with tab_table:
    shown = view.drop(columns=["outcome", "age_band"])
    st.dataframe(shown.head(500), width="stretch")
    st.caption(f"Showing the first 500 of {len(view):,} filtered animals.")
    st.download_button("Download filtered data as CSV", shown.to_csv(index=False),
                       file_name="filtered_animals.csv", mime="text/csv")
