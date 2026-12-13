import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score

df = pd.read_csv("student-mat.csv", sep=";")
df["pass"] = (df["G3"] >= 10).astype(int)
df = pd.get_dummies(df, drop_first=True)

X = df.drop(columns=["G3", "G1", "G2", "pass"])
y = df["pass"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(random_state=42, class_weight="balanced").fit(X_train, y_train)
fail_prob = model.predict_proba(X_test)[:, 0]   # column 0 = probability of failing
is_fail = (y_test == 0)

for t in [0.5, 0.4, 0.3, 0.25]:
    flagged = fail_prob >= t
    print(f"threshold {t}: flagged {flagged.sum()} students | "
          f"caught {recall_score(is_fail, flagged):.2f} of real fails | "
          f"precision {precision_score(is_fail, flagged, zero_division=0):.2f}")