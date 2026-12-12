"""Train and evaluate the five classifiers, then save them for the web app."""
import json
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from generate_dataset import FEATURES_CAT, FEATURES_NUM, TARGET

DATA = "data/synthetic_aml_transactions.csv"


def preprocessor():
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, FEATURES_NUM), ("cat", cat, FEATURES_CAT)])


def build_models():
    return {
        "SVM": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=42),
        "Naive Bayes": GaussianNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                min_samples_leaf=2, n_jobs=-1, random_state=42),
    }


def main():
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv(DATA)
    X, y = df[FEATURES_NUM + FEATURES_CAT], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    results = {}
    for name, clf in build_models().items():
        pipe = Pipeline([("prep", preprocessor()), ("clf", clf)]).fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
        results[name] = {
            "accuracy": round(accuracy_score(y_te, pred), 4),
            "precision": round(precision_score(y_te, pred, zero_division=0), 4),
            "recall": round(recall_score(y_te, pred, zero_division=0), 4),
            "f1": round(f1_score(y_te, pred, zero_division=0), 4),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        }
        joblib.dump(pipe, f"models/{name.replace(' ', '_').lower()}.joblib")
        r = results[name]
        print(f"{name:20s} acc={r['accuracy']:.3f} prec={r['precision']:.3f} "
              f"rec={r['recall']:.3f} f1={r['f1']:.3f}")

    best = max(results, key=lambda m: results[m]["f1"])
    meta = {"results": results, "best_model": best,
            "train_rows": len(X_tr), "test_rows": len(X_te),
            "laundering_share": round(float(y.mean()), 4)}
    with open("models/metrics.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nBest model by F1: {best}")


if __name__ == "__main__":
    main()
