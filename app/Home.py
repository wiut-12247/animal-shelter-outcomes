import streamlit as st

from utils import load_clean, load_csv, load_json, page_setup

page_setup("Overview")

clean = load_clean()
meta = load_json("model_metadata.json")
log = load_csv("cleaning_log.csv", folder="processed")
test = meta["test_metrics"]

st.title("Which shelter animals need extra help on arrival?")
st.markdown(
    "This app estimates, at the moment a cat or dog arrives at the shelter, how likely it is to have a "
    "**non-live outcome** (euthanasia or death in care). Flagging these animals early lets staff prioritise "
    "veterinary care, behaviour support, foster homes and rescue partners for them."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Shelter records in the source data", f"{int(log['rows_after'].iloc[0]):,}")
c2.metric("Cats and dogs analysed", f"{len(clean):,}")
c3.metric("Non-live outcomes", f"{clean['non_live'].mean():.1%}")
c4.metric("At-risk animals flagged by the model", f"{test['TPR (recall)']:.0%}",
          help="Recall on the 2026 test animals at the chosen decision threshold.")

st.divider()
left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("How to use this app")
    st.markdown(
        """
        | Page | What you can do |
        |---|---|
        | **Data explorer** | Filter animals and compare non-live rates across groups |
        | **Preprocessing** | See how the raw data was cleaned, which columns leaked the answer, and why |
        | **Model lab** | Train a model yourself on a sample and watch the results change |
        | **Model evaluation** | Compare the three tuned models and explore the decision threshold |
        | **Risk predictor** | Enter an animal's intake details and get a risk score |
        """
    )
with right:
    st.subheader("The data")
    st.markdown(
        "OAS – Animal Shelter Pathway, Montgomery County (Maryland) Office of Animal Services, published on the "
        "dataMontgomery open data portal. Licence: Public Domain. Snapshot downloaded on 2 December 2026."
    )
    st.markdown(
        f"Final model: **{meta['model_name']}**, decision threshold **{meta['threshold']:.2f}**. "
        f"On animals that arrived in 2026, which it never saw during development, it reached "
        f"ROC-AUC **{test['ROC-AUC']:.3f}** and PR-AUC **{test['PR-AUC']:.3f}**, against about "
        f"**0.07** for random guessing."
    )

st.divider()
st.subheader("Limitations")
st.markdown(
    """
    - The score shows risk based on what is known at intake. It cannot see how an animal responds to care,
      so it must support staff judgement, never replace it.
    - About one in three flagged animals actually had a non-live outcome; most flagged animals would have
      been fine, which is acceptable only because the response (extra attention) is cheap and helpful.
    - The model works slightly better for cats than for dogs, and the data comes from one county's shelter.
    """
)
