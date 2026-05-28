"""
train_model.py
─────────────────────────────────────────────────────────────
Trains a Random Forest classifier on the Pima Indians Diabetes
dataset and saves the model + scaler to /model/.

Run once before launching the Streamlit app:
    python train_model.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, confusion_matrix
)

# ── 1. Load data ────────────────────────────────────────────────────────────────
print("📦  Loading dataset …")
DATA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
)
COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]

df = pd.read_csv(DATA_URL, names=COLS)
print(f"    Shape: {df.shape}")


# ── 2. Handle zero-values (physiologically impossible) ──────────────────────────
zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in zero_cols:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

print("✅  Missing values imputed with median")


# ── 3. Split ────────────────────────────────────────────────────────────────────
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")


# ── 4. Scale ────────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)


# ── 5. Hyperparameter tuning ────────────────────────────────────────────────────
print("\n🔍  Running GridSearchCV (this may take ~30 sec) …")
param_grid = {
    "n_estimators":      [100, 200],
    "max_depth":         [6, 10, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf":  [1, 2],
    "class_weight":      ["balanced", None],
}

rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(
    rf, param_grid,
    cv=5, scoring="roc_auc",
    n_jobs=-1, verbose=0
)
grid_search.fit(X_train_sc, y_train)

best_model = grid_search.best_estimator_
print(f"    Best params: {grid_search.best_params_}")


# ── 6. Evaluate ─────────────────────────────────────────────────────────────────
y_pred  = best_model.predict(X_test_sc)
y_proba = best_model.predict_proba(X_test_sc)[:, 1]

acc     = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)
cv_acc  = cross_val_score(best_model, X_train_sc, y_train, cv=5, scoring="accuracy").mean()

print("\n📊  Evaluation Results")
print(f"    Test Accuracy : {acc:.4f}")
print(f"    ROC-AUC       : {roc_auc:.4f}")
print(f"    CV Accuracy   : {cv_acc:.4f}")
print("\n    Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))
print("    Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature importances
feat_imp = pd.Series(best_model.feature_importances_, index=X.columns)
print("\n    Feature Importances:")
print(feat_imp.sort_values(ascending=False).to_string())


# ── 7. Save model & scaler ───────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

with open("model/diabetes_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("model/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\n✅  Model saved → model/diabetes_model.pkl")
print("✅  Scaler saved → model/scaler.pkl")
print("\n🚀  Now run:  streamlit run app.py")
