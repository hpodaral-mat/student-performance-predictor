import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("student-mat.csv", sep=";")
df["pass"] = (df["G3"] >= 10).astype(int)    # 1 = pass, 0 = fail
df = pd.get_dummies(df, drop_first=True)

X = df.drop(columns=["G3", "G1", "G2", "pass"])   # no earlier grades
y = df["pass"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(random_state=42).fit(X_train, y_train)
pred = model.predict(X_test)
print("Model accuracy:", round(accuracy_score(y_test, pred), 2))

base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("Baseline accuracy (always guess 'pass'):",
      round(accuracy_score(y_test, base.predict(X_test)), 2))

print(classification_report(y_test, pred, target_names=["fail", "pass"]))