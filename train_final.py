import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_score, recall_score

df = pd.read_csv("student-mat.csv", sep=";")
df["pass"] = (df["G3"] >= 10).astype(int)
X = df.drop(columns=["G3", "G1", "G2", "pass"])
y = df["pass"]

cat_cols = X.select_dtypes(exclude="number").columns.tolist()
pre = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
    remainder="passthrough")
model = Pipeline([
    ("pre", pre),
    ("rf", RandomForestClassifier(random_state=42, class_weight="balanced"))])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
model.fit(X_train, y_train)

fail_prob = model.predict_proba(X_test)[:, 0]
flagged = fail_prob >= 0.4
is_fail = (y_test == 0)
print("At threshold 0.4: caught", round(recall_score(is_fail, flagged), 2),
      "| precision", round(precision_score(is_fail, flagged), 2))

joblib.dump(model, "model.pkl")
print("Model saved as model.pkl")