"""A small Streamlit page on top of simulate.py. Start it with:

    streamlit run streamlit_app.py
"""

import pandas as pd
import streamlit as st

from simulate import WARNING, load_params, run

st.set_page_config(page_title="Drug dosage simulator")
st.warning(WARNING)
st.title("Drug dosage simulator")

params = load_params()
size = st.slider("Dose, compared with the study's average dose", 0.5, 1.5, 1.0, 0.1)
st.caption("In the study each person took one dose, 0.85 to 1.02 times the average. "
           "Other doses, and repeated doses, were not measured.")
every = st.slider("Hours between doses", 4.0, 24.0, 8.0, 0.5)
count = st.slider("Number of doses", 1, 12, 6)
end = st.slider("Hours shown", 24, 168, 72, 12)
missed = st.multiselect("Doses to skip, in this model only", range(1, count + 1),
                        format_func=lambda n: f"Dose {n}")

visit, levels, numbers = run(params["together"], params["average_dose_mg"], size, every, count, end, missed)
st.line_chart(pd.DataFrame({"Hours": visit, "Level in blood, mg/L": levels}),
              x="Hours", y="Level in blood, mg/L")
st.write(f"Highest level: {numbers['highest']:.1f} mg/L at {numbers['highest_at']:.1f} hours.")
if numbers["before_last"] is not None:
    st.write(f"Just before the last dose: {numbers['before_last']:.1f} mg/L. "
             f"That is {numbers['steady_share']:.0%} of the level it would settle at.")
st.caption("Repeated doses are the model's prediction. The data covers one dose per person.")
