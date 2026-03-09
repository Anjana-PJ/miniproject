import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

# -------------------------------
# 1. Locate dataset
# -------------------------------

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_path = os.path.join(base_dir, "dataset", "cleaned_ckd.csv")

# -------------------------------
# 2. Load dataset
# -------------------------------

df = pd.read_csv(dataset_path)

df.columns = df.columns.str.replace("'", "").str.strip()

# Replace '?' with NaN
df.replace("?", np.nan, inplace=True)

# Convert numeric safely
for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors='ignore')

# -------------------------------
# 3. Select Features
# -------------------------------

selected_features = [
    'age', 'bp', 'al', 'su', 'bgr',
    'bu', 'sc', 'sod', 'pot',
    'hemo', 'pcv', 'wbcc', 'rbcc'
]

X = df[selected_features]
y = df['class']

# Convert target to binary
y = y.str.strip()
y = y.map({'ckd': 1, 'notckd': 0})

# Remove rows where target became NaN
valid_indices = y.notna()
X = X[valid_indices]
y = y[valid_indices]
# -------------------------------
# 4. Handle Missing Values (Better than dropna)
# -------------------------------

imputer = SimpleImputer(strategy="median")
X = imputer.fit_transform(X)

# -------------------------------
# 5. Train-Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 6. Hyperparameter Tuning
# -------------------------------

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5]
}

grid = GridSearchCV(RandomForestClassifier(random_state=42),
                    param_grid,
                    cv=5)

grid.fit(X_train, y_train)
model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)

# -------------------------------
# 7. Evaluation
# -------------------------------

train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

print("Train Accuracy:", accuracy_score(y_train, train_pred))
print("Test Accuracy:", accuracy_score(y_test, test_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, test_pred))
print("ROC AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:,1]))

# -------------------------------
# 8. Save Model + Imputer
# -------------------------------

model_path = os.path.join(os.path.dirname(__file__), "CKD_model.pkl")
imputer_path = os.path.join(os.path.dirname(__file__), "imputer.pkl")

pickle.dump(model, open(model_path, "wb"))
pickle.dump(imputer, open(imputer_path, "wb"))

print("Model trained and saved successfully.")
