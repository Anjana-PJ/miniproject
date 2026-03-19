import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV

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
df.replace("?", np.nan, inplace=True)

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
y = df['class'].str.strip().map({'ckd': 1, 'notckd': 0})

valid_indices = y.notna()
X = X[valid_indices]
y = y[valid_indices]

# -------------------------------
# 4. Handle Missing Values
# -------------------------------
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

# -------------------------------
# 5. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y, test_size=0.2, random_state=42
)

# -------------------------------
# 6. Hyperparameter Tuning
# -------------------------------
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5
)
grid.fit(X_train, y_train)
best_rf = grid.best_estimator_

# -------------------------------
# 7. Probability Calibration
# -------------------------------
calibrated_model = CalibratedClassifierCV(best_rf, cv=5)
calibrated_model.fit(X_train, y_train)
model = calibrated_model

# -------------------------------
# 8. Evaluation
# -------------------------------
print("Best Parameters :", grid.best_params_)
print("Train Accuracy  :", accuracy_score(y_train, model.predict(X_train)))
print("Test Accuracy   :", accuracy_score(y_test, model.predict(X_test)))
print("Confusion Matrix:\n", confusion_matrix(y_test, model.predict(X_test)))
print("ROC AUC         :", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

# -------------------------------
# 9. Save Model + Raw RF + Imputer
# -------------------------------
model_dir = os.path.dirname(os.path.abspath(__file__))

# Calibrated model — used for accurate probability prediction
pickle.dump(model,   open(os.path.join(model_dir, "CKD_model.pkl"), "wb"))

# Raw Random Forest — used for SHAP explainability
pickle.dump(best_rf, open(os.path.join(model_dir, "rf_model.pkl"),  "wb"))

# Imputer — used for handling missing values
pickle.dump(imputer, open(os.path.join(model_dir, "imputer.pkl"),   "wb"))

print("\nAll files saved:")
print("  CKD_model.pkl — calibrated model for predictions")
print("  rf_model.pkl  — raw Random Forest for SHAP")
print("  imputer.pkl   — median imputer")
