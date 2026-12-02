import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from utils import AMBER, TEAL, load_clean, load_csv, load_json, load_model, page_setup

page_setup("Risk predictor", "🩺")
meta = load_json("model_metadata.json")
opts = meta["categorical_options"]
threshold = meta["threshold"]
model = load_model()
clean = load_clean()
test_pred = load_csv("test_predictions.csv")
importance = load_csv("permutation_importance.csv")

st.title("Risk predictor")
st.markdown("Enter what is known when a cat or dog arrives. The final model returns a risk score for a "
            "**non-live outcome**. Fields are pre-filled with the most common values for the chosen animal type.")


def options_for(col, animal):
    """Values seen for this animal type, most common first, limited to what the model knows."""
    known = set(opts[col])
    counts = clean.loc[clean["animal_type"] == animal, col].astype(str).value_counts()
    ordered = [v for v in counts.index if v in known]
    return ordered + sorted(known - set(ordered) - {"UNKNOWN"}) if col not in ("primary_breed", "size") else ordered


animal = st.radio("Animal type", opts["animal_type"], horizontal=True)

with st.form("animal"):
    st.markdown("**Arrival**")
    a1, a2, a3 = st.columns(3)
    impound_type = a1.selectbox("Impound type", options_for("impound_type", animal))
    subcategory = a2.selectbox("Intake subcategory", options_for("intake_subcategory", animal))
    jurisdiction = a3.selectbox("Jurisdiction", options_for("jurisdiction", animal))
    b1, b2, b3 = st.columns(3)
    intake_date = b1.date_input("Intake date", dt.date(2026, 6, 15))
    intake_time = b2.time_input("Intake time", dt.time(14, 0))
    hold = b3.selectbox("Animal control hold", options_for("control_hold", animal))

    st.markdown("**Condition and history**")
    c1, c2, c3 = st.columns(3)
    condition = c1.selectbox("Intake condition group", options_for("condition_group", animal),
                             help="The intake condition recorded by staff, grouped into 9 groups.")
    bite = c2.selectbox("Bite history", opts["bite_history"], index=opts["bite_history"].index("UNKNOWN"),
                        format_func={"N": "No", "Y": "Yes", "UNKNOWN": "Not recorded"}.get)
    prev = c3.number_input("Previous impounds", 0, 20, 0,
                           help="How many times this animal has been at the shelter before")
    d1, d2 = st.columns(2)
    surrender = d1.selectbox("Surrender reason (owner surrenders only)", options_for("surrender_reason", animal))
    acquired = d2.selectbox("Where the owner got the animal", options_for("acquired_from", animal))

    st.markdown("**Description**")
    e1, e2, e3 = st.columns(3)
    age_known = e1.toggle("Date of birth known", value=True)
    age = e1.number_input("Age at intake (years)", 0.0, 25.0, 2.0, 0.25, disabled=not age_known)
    size = e2.selectbox("Size", options_for("size", animal))
    breed = e3.selectbox("Primary breed", options_for("primary_breed", animal))
    f1, f2, f3, f4 = st.columns(4)
    colour = f1.selectbox("Primary colour", options_for("primary_colour", animal))
    mixed = f2.checkbox("Mixed breed", value=True)
    multi = f3.checkbox("Several colours", value=False)
    collar = f4.checkbox("Wearing a collar or harness", value=False)
    submitted = st.form_submit_button("Estimate risk", type="primary")

if submitted:
    row = pd.DataFrame([{
        "prev_impounds": prev, "age_at_intake": age if age_known else np.nan, "intake_hour": intake_time.hour,
        "mixed_breed": int(mixed), "multi_colour": int(multi), "has_collar": int(collar),
        "animal_type": animal, "impound_type": impound_type, "intake_subcategory": subcategory,
        "condition_group": condition, "control_hold": hold, "jurisdiction": jurisdiction,
        "surrender_reason": surrender, "acquired_from": acquired, "bite_history": bite, "size": size,
        "primary_breed": breed, "primary_colour": colour, "intake_month": str(intake_date.month),
        "intake_weekday": intake_date.strftime("%A"),
    }])[meta["feature_columns"]]
    score = float(model.predict_proba(row)[:, 1][0])
    flagged = score >= threshold

    rf = test_pred[["y_true", meta["model_name"]]].rename(columns={meta["model_name"]: "score"})
    percentile = (rf["score"] < score).mean() * 100
    similar = rf.iloc[(rf["score"] - score).abs().argsort()[:300]]  # the 300 test animals with the closest scores

    color = AMBER if flagged else TEAL
    verdict = "Flag for extra support" if flagged else "No flag at this threshold"
    st.markdown(
        f"""
        <div class="risk-card" style="--risk-color: {color}">
          <div class="score">{score:.2f}</div>
          <div class="verdict">{verdict}</div>
          <div class="detail">The score is higher than for {percentile:.0f}% of the cats and dogs that arrived in
          2026. Among the 300 animals from 2026 with the closest scores
          ({similar['score'].min():.2f}–{similar['score'].max():.2f}),
          <b>{similar['y_true'].mean():.0%}</b> had a non-live outcome. Animals scoring {threshold:.2f} or more
          are flagged.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("The score ranks animals by risk; it is not an exact probability, because the model was trained "
               "with class weights that push scores upwards. Use the observed rate above as the real-world guide.")

    top = importance.sort_values("importance_mean", ascending=False).head(5)["feature"].tolist()
    st.caption("The features that matter most to this model overall are: " + ", ".join(f"`{f}`" for f in top) + ".")
else:
    st.info("Fill in the details and select **Estimate risk**. Try changing the intake condition group or the "
            "age to see how much the score moves.")

st.warning("This tool is for learning only. A score must never decide an animal's outcome; at most it can "
           "suggest which animals might benefit from earlier veterinary or behaviour support.")
