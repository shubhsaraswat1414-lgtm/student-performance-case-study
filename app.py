from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().with_name("student_performance_model.joblib")
SIMULATED_STUDY_HOURS_MAX = 25


@st.cache_resource(show_spinner=False)
def load_pipeline():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Student Performance Predictor")
st.title("Student Performance Predictor")
st.write("Estimate a student’s performance category before their final results are available.")

with st.form("student_details"):
    st.subheader("Student details")
    st.caption("The starting values are a fictional example. Edit them to try another student.")

    left, right = st.columns(2)
    with left:
        attendance = st.number_input(
            "Attendance (%)", min_value=0.0, max_value=100.0, value=65.0,
            step=0.1, format="%.1f", key="attendance_pct",
        )
        assignments = st.number_input(
            "Assignments completed (%)", min_value=0.0, max_value=100.0, value=60.0,
            step=0.1, format="%.1f", key="assignment_completion_pct",
        )
    with right:
        internal_marks = st.number_input(
            "Internal marks (out of 30)", min_value=0.0, max_value=30.0, value=14.0,
            step=0.1, format="%.1f", key="internal_marks",
        )
        previous_score = st.number_input(
            "Previous term score (%)", min_value=0.0, max_value=100.0, value=58.0,
            step=0.1, format="%.1f", key="previous_score_pct",
        )
    study_hours = st.number_input(
        "Study hours per week", min_value=0.0, max_value=168.0, value=4.0,
        step=0.1, format="%.1f", key="study_hours_per_week",
    )
    submitted = st.form_submit_button("Predict performance", type="primary")

if submitted:
    student = {
        "attendance_pct": attendance,
        "internal_marks": internal_marks,
        "assignment_completion_pct": assignments,
        "previous_score_pct": previous_score,
        "study_hours_per_week": study_hours,
    }

    if any(value is None for value in student.values()):
        st.error("Enter all five student details and submit the form again.")
    elif study_hours > SIMULATED_STUDY_HOURS_MAX:
        st.warning(
            f"The simulation covers up to {SIMULATED_STUDY_HOURS_MAX} study hours per week. "
            "Enter a value within that range to get a prediction."
        )
    else:
        try:
            model = load_pipeline()
        except FileNotFoundError:
            st.error("The model file is missing. Keep the saved model next to app.py.")
        else:
            category = model.predict(pd.DataFrame([student]))[0]
            st.subheader("Predicted category")
            show_result = {"Needs Support": st.warning, "Satisfactory": st.info, "Strong": st.success}
            show_result[category](category)

st.caption("Tuned support vector machine trained on fictional records. Use the estimate to guide a mentor check-in.")
