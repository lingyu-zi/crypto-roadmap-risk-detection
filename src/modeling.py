from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd


def evaluate_model(y_true, y_pred, model_name="Model"):
    """Return accuracy, precision, recall, and F1 as a dict and print a summary."""
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred)

    print(f"\n── {model_name} ──")
    print(f"  Accuracy : {acc:.3f}  Precision: {prec:.3f}  Recall: {rec:.3f}  F1: {f1:.3f}")
    print(f"  Confusion Matrix:\n{cm}")

    return {"model": model_name, "accuracy": round(acc, 3),
            "precision": round(prec, 3), "recall": round(rec, 3), "f1_score": round(f1, 3)}


def train_logistic_regression(X_train, y_train, random_state=42, max_iter=1000):
    model = LogisticRegression(random_state=random_state, max_iter=max_iter, solver="lbfgs")
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train, y_train, n_estimators=100, random_state=42):
    model = GradientBoostingClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def build_comparison_table(results_list):
    """Build a DataFrame comparing model results, sorted by F1-score descending."""
    df = pd.DataFrame(results_list)
    return df.sort_values("f1_score", ascending=False).reset_index(drop=True)
