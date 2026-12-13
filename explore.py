import pandas as pd

df = pd.read_csv("student-mat.csv", sep=";")
print(df.shape)
print(df.head())
print(df.isnull().sum().sum(), "missing values")
print(df["G3"].describe())
print(df[["studytime", "failures", "absences", "G3"]].corr()["G3"])