import pandas as pd
import joblib
import streamlit as st

st.set_page_config(page_title="Student Risk Predictor")
st.title("Student Performance Predictor")
st.caption("A screening aid that flags students who may need extra support. "
           "It is not a verdict on any student.")

model = joblib.load("model.pkl")
data = pd.read_csv("student-mat.csv", sep=";")
X_cols = data.drop(columns=["G1", "G2", "G3"]).columns
defaults = {c: data[c].mode()[0] for c in X_cols}   # typical value for anything we don't ask

st.subheader("Student details")
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 15, 22, 17)
    studytime = st.select_slider("Weekly study time (1 = <2h, 4 = >10h)", [1, 2, 3, 4], value=2)
    failures = st.select_slider("Past class failures", [0, 1, 2, 3], value=0)
    absences = st.slider("Absences", 0, 40, 4)
    higher = st.selectbox("Wants higher education?", ["yes", "no"])
with col2:
    Medu = st.select_slider("Mother's education (0-4)", [0, 1, 2, 3, 4], value=2)
    Fedu = st.select_slider("Father's education (0-4)", [0, 1, 2, 3, 4], value=2)
    goout = st.select_slider("Going out with friends (1-5)", [1, 2, 3, 4, 5], value=3)
    schoolsup = st.selectbox("Extra school support?", ["no", "yes"])
    famsup = st.selectbox("Family educational support?", ["yes", "no"])

threshold = st.slider("Alert sensitivity (lower = flags more students)", 0.2, 0.6, 0.4, 0.05)

if st.button("Predict"):
    row = dict(defaults)
    row.update(age=age, studytime=studytime, failures=failures, absences=absences,
               higher=higher, Medu=Medu, Fedu=Fedu, goout=goout,
               schoolsup=schoolsup, famsup=famsup)
    row_df = pd.DataFrame([row])[list(X_cols)]
    fail_prob = model.predict_proba(row_df)[0][0]    # index 0 = probability of failing
    st.metric("Estimated chance of failing", f"{fail_prob:.0%}")
    if fail_prob >= threshold:
        st.warning("Flagged: this student may benefit from a check-in or extra support.")
    else:
        st.success("Not flagged at this sensitivity.")
    st.caption("Fields not shown use typical values from the dataset.")