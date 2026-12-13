import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("student-mat.csv", sep=";")
df = pd.get_dummies(df, drop_first=True)  # turn text columns (yes/no, GP/MS) into numbers

def run(drop_cols, label):
    X = df.drop(columns=drop_cols)   # the facts we give the model
    y = df["G3"]                     # the answer we want it to predict
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)      # the model learns from the training students
    pred = model.predict(X_test)     # it predicts the students it hasn't seen
    print(label, "- average error:", round(mean_absolute_error(y_test, pred), 2), "marks")

run(["G3"], "With G1 and G2")
run(["G3", "G1", "G2"], "Without G1 and G2")
from sklearn.dummy import DummyRegressor

X = df.drop(columns=["G3", "G1", "G2"])
y = df["G3"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
print("Baseline (always guess the average) - average error:",
      round(mean_absolute_error(y_test, baseline.predict(X_test)), 2), "marks")