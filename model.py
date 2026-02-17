import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "dataset", "kidney_disease.csv")

print("Looking for file at:", DATA_PATH)

df = pd.read_csv(DATA_PATH)

df.fillna(method="ffill", inplace=True)

le = LabelEncoder()
for col in df.columns:
    df[col] = le.fit_transform(df[col])

X = df.drop("classification", axis=1)
y = df["classification"]

model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

pickle.dump(model, open("ckd_model.pkl", "wb"))

print("Model trained successfully")

import joblib
joblib.dump(model,"ckd_model.pkl")
print("Model saved successfully!")
