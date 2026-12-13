# Student Performance Predictor

A screening aid that estimates a student's chance of failing the final maths grade, so a school can offer extra support early. Built for SVC Buildathon 2026 (AI-Powered Education & Career Intelligence Platform).

It is a decision-support tool, not a verdict on any student.

## What it does
- Takes a student's background details (study time, past failures, absences, family support, etc.)
- Estimates the chance of failing (final grade below 10 out of 20)
- Flags the student if the chance is above an adjustable alert level

## Dataset
UCI Machine Learning Repository, "Student Performance" (Paulo Cortez, 2008): 395 maths students from two Portuguese secondary schools. File used: `student-mat.csv`. Source: https://archive.ics.uci.edu/dataset/320/student+performance

## Method
- The earlier period grades (G1, G2) are removed on purpose, because they almost give away the final grade. Without them the model works like a real early-warning tool.
- Model: Random Forest classifier with balanced class weights.
- Predicting the exact grade was only slightly better than guessing the average (average error 3.15 vs 3.65 marks), so the project predicts pass/fail instead.
- At alert level 0.4 on the test set, the model caught roughly 60-70% of failing students at roughly 40-45% precision. The test set is small (79 students), so these figures can shift.

## How to run
1. Install Python 3.12 or newer.
2. Install dependencies: `python -m pip install -r requirements.txt`
3. Train and save the model: `python train_final.py`
4. Start the app: `python -m streamlit run app.py`

## Files
- `app.py`: the Streamlit app
- `train_final.py`: trains and saves `model.pkl`
- `explore.py`, `train.py`, `classify.py`, `improve.py`: the experiments that led to the final model
- `student-mat.csv`: dataset

## Limitations
Small dataset, one country, and only a modest gain over the baseline. It should be used as a prompt for a conversation with a student, never as a decision on its own.
