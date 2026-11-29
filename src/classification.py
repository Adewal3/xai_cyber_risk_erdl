"""
Component 2: XGBoost Threat Classification Engine
(Thesis Chapter 3, section 3.3.2)

Trains a multi-class XGBoost classifier with cross-validation, and evaluates
it against baseline classifiers (Logistic Regression, Random Forest) as
specified in the Chapter 3 evaluation strategy (section 3.6).
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV

RANDOM_SEED = 42


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tune_hyperparameters: bool = False,
    n_iter: int = 20,
) -> xgb.XGBClassifier:
    """
    Train the primary XGBoost multi-class classifier.

    If tune_hyperparameters=True, runs a RandomizedSearchCV with 5-fold
    stratified cross-validation (per Chapter 3, section 3.3.2). Randomized
    rather than exhaustive grid search is used deliberately to keep total
    runtime reasonable on laptop-scale hardware.
    """
    base_model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(np.unique(y_train)),
        tree_method="hist",  # CPU-efficient histogram method; no GPU required
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    if not tune_hyperparameters:
        base_model.fit(X_train, y_train)
        return base_model

    param_distributions = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [4, 6, 8, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    search = RandomizedSearchCV(
        base_model,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="f1_weighted",
        cv=cv,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print("Best parameters:", search.best_params_)
    return search.best_estimator_


def train_baselines(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """
    Train baseline classifiers (Logistic Regression, Random Forest) for
    comparison against XGBoost, per Chapter 3 section 3.6.
    """
    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1
        ),
    }
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
    return models


def evaluate_model(
    model, X_test: pd.DataFrame, y_test: pd.Series, class_names: list = None
) -> dict:
    """
    Compute accuracy, precision, recall, F1 (weighted), AUC-ROC, and the
    per-class classification report, per Chapter 3 section 3.6.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    try:
        metrics["auc_roc_ovr_weighted"] = roc_auc_score(
            y_test, y_proba, multi_class="ovr", average="weighted"
        )
    except ValueError as e:
        metrics["auc_roc_ovr_weighted"] = None
        print(f"AUC-ROC could not be computed: {e}")

    metrics["confusion_matrix"] = confusion_matrix(y_test, y_pred)
    metrics["classification_report"] = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    )

    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision_weighted']:.4f}")
    print(f"Recall:    {metrics['recall_weighted']:.4f}")
    print(f"F1:        {metrics['f1_weighted']:.4f}")
    if metrics["auc_roc_ovr_weighted"] is not None:
        print(f"AUC-ROC:   {metrics['auc_roc_ovr_weighted']:.4f}")
    print("\n" + metrics["classification_report"])

    return metrics
