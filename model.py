import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# -------------------------------
# 1. Locate dataset safely
# -------------------------------

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(base_dir, "dataset", "cleaned_ckd.csv")

# -------------------------------
# 2. Load dataset
# -------------------------------

df = pd.read_csv(dataset_path)

# Fix column names (remove extra quotes and spaces)
df.columns = df.columns.str.replace("'", "").str.strip()

print("Available Columns:")
print(df.columns)

# -------------------------------
# 3. Clean data
# -------------------------------

# Replace '?' with NaN
df.replace("?", np.nan, inplace=True)

# Convert numeric columns safely
for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors='ignore')

# Drop rows with missing values
df.dropna(inplace=True)

# -------------------------------
# 4. Select ONLY 13 features
# -------------------------------

selected_features = [
    'age', 'bp', 'al', 'su', 'bgr',
    'bu', 'sc', 'sod', 'pot',
    'hemo', 'pcv', 'wbcc', 'rbcc'
]

X = df[selected_features]

# Target column (your dataset uses 'class')
y = df['class']

# Convert target to binary
y = y.str.strip()  # remove spaces
y = y.map({'ckd': 1, 'notckd': 0})

# -------------------------------
# 5. Train model
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# -------------------------------
# 6. Save model inside model folder
# -------------------------------

model_path = os.path.join(os.path.dirname(__file__), "CKD_model.pkl")
pickle.dump(model, open(model_path, "wb"))

print("Model trained successfully.")
print("Model expects:", model.n_features_in_, "features.")
