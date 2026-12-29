"""Training model churn.  Jalankan: python train.py"""
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Baca dan bersihkan data
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df = df.drop(columns="customerID")

X = df.drop(columns="Churn")
y = (df["Churn"] == "Yes").astype(int)

num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 2. Preprocessing
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# 3. Tiga model beserta hyperparameter yang dicoba
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000),
        {"model__C": [0.01, 0.1, 1, 10]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {"model__n_estimators": [100, 300],
         "model__max_depth": [5, 10, None],
         "model__min_samples_leaf": [1, 5]},
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=42),
        {"model__n_estimators": [100, 200],
         "model__learning_rate": [0.05, 0.1],
         "model__max_depth": [2, 3]},
    ),
}

# 4. Tuning dengan 5-fold cross-validation
results = {}
for name, (model, grid) in models.items():
    search = GridSearchCV(
        Pipeline([("prep", prep), ("model", model)]),
        grid, cv=5, scoring="roc_auc", n_jobs=-1,
    )
    search.fit(X_train, y_train)
    results[name] = search
    print(f"\n{name}")
    print("Parameter terbaik:", search.best_params_)
    print(f"ROC-AUC (CV): {search.best_score_:.4f}")

# 5. Pilih model terbaik dari skor CV, lalu evaluasi di data uji
best_name = max(results, key=lambda n: results[n].best_score_)

for name, search in results.items():
    proba = search.predict_proba(X_test)[:, 1]
    print(f"\n{name} - data uji, ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
    print(classification_report(y_test, search.predict(X_test)))

print("Model terbaik:", best_name)

# 6. Simpan untuk app.py
joblib.dump(results[best_name].best_estimator_, "model.joblib")

meta = {
    "best_model": best_name,
    "cat": {c: sorted(X[c].unique().tolist()) for c in cat_cols},
    "num": {c: {"max": float(X[c].max()), "median": float(X[c].median())}
            for c in num_cols},
}
with open("meta.json", "w") as f:
    json.dump(meta, f, indent=2)
