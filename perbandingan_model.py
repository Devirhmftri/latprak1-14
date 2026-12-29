import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

# 1. Load data (dataset publik: Telco Customer Churn, format CSV)
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.drop(columns=["customerID"])
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Preprocessing
num_cols = X.select_dtypes(include="number").columns
cat_cols = X.select_dtypes(exclude="number").columns
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# 3. Model + grid hyperparameter (minimal 2 model, di sini 3)
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, class_weight="balanced"),
        {"clf__C": [0.01, 0.1, 1, 10]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        {"clf__n_estimators": [100, 300],
         "clf__max_depth": [5, 10, None],
         "clf__min_samples_leaf": [1, 5]},
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=42),
        {"clf__n_estimators": [100, 200],
         "clf__learning_rate": [0.05, 0.1],
         "clf__max_depth": [2, 3]},
    ),
}

# 4. Tuning dengan cross-validation (5-fold), lalu evaluasi di data uji
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows, best_models = [], {}

for name, (clf, grid) in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    rows.append({
        "Model": name,
        "Best Params": gs.best_params_,
        "CV ROC-AUC": round(gs.best_score_, 4),
        "Test ROC-AUC": round(roc_auc_score(y_test, proba), 4),
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall (churn)": round(recall_score(y_test, pred), 4),
        "F1": round(f1_score(y_test, pred), 4),
    })
    best_models[name] = best
    print(f"{name} selesai | CV AUC = {gs.best_score_:.4f}")

# 5. Tabel perbandingan + simpan model terbaik untuk Streamlit
hasil = pd.DataFrame(rows).sort_values("Test ROC-AUC", ascending=False)
print(hasil.drop(columns="Best Params").to_string(index=False))
hasil.to_csv("hasil_perbandingan_model.csv", index=False)

terbaik = hasil.iloc[0]["Model"]
joblib.dump(best_models[terbaik], "model_terbaik.joblib")
print("Model terbaik:", terbaik)
