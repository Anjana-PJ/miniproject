import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("cleaned_ckd.csv")

# Clean column names
df.columns = df.columns.str.strip().str.replace("'", "")

# =========================
# CHECK DATASET
# =========================
print("\nDataset Shape:", df.shape)
print("\nClass Distribution BEFORE encoding:")
print(df["class"].value_counts())

# =========================
# ENCODE CATEGORICAL COLUMNS
# =========================
for col in df.columns:
    if df[col].dtype == object:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

# =========================
# SHUFFLE DATASET
# =========================
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# =========================
# SPLIT FEATURES + TARGET
# =========================
X = df.drop("class", axis=1)
y = df["class"]

# =========================
# TRAIN TEST SPLIT (SAFE)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# =========================
# TRAIN MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# =========================
# EVALUATION
# =========================
y_pred = model.predict(X_test)

print("\nModel trained successfully!\n")

print("Accuracy:", round(accuracy_score(y_test,y_pred)*100,2),"%\n")

print("Confusion Matrix:\n",confusion_matrix(y_test,y_pred),"\n")

print("Classification Report:\n",classification_report(y_test,y_pred))

print("Classes learned:",model.classes_)

# =========================
# SAVE MODEL + COLUMN ORDER
# =========================
joblib.dump(model,"model.pkl")
joblib.dump(list(X.columns),"columns.pkl")

print("\nModel + Columns saved successfully!")