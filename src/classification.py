"""
Component 2: XGBoost Threat Classification Engine

Trains a multi-class XGBoost classifier with cross-validation, and evaluates
it against baseline classifiers (Logistic Regression, Random Forest).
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
    stratified cross-validation. Randomized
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
    comparison against XGBoost.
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
    per-class classification report.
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


def plot_confusion_matrix(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_names: list,
    out_path: str = None,
    title: str = None,
):
    """
    Plot a row-normalised confusion matrix for the test set, showing the
    proportion of each true class assigned to each predicted class. Cells
    below 1% are left unlabelled to keep the chart readable.
    """
    import matplotlib.pyplot as plt

    y_pred = model.predict(X_test)

    # CICIDS2017 web attack labels contain a broken character in place of
    # the dash (e.g. "Web Attack � Brute Force"); replace it for display.
    class_labels = [str(c).replace("�", "-") for c in class_names]

    cm = confusion_matrix(y_test, y_pred, labels=range(len(class_labels)))
    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    if title is None:
        title = f"Confusion Matrix: XGBoost Classifier (Test Set, n = {len(y_test):,})"

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm_normalized, cmap="Blues", vmin=0, vmax=1)

    ax.set_xticks(range(len(class_labels)))
    ax.set_yticks(range(len(class_labels)))
    ax.set_xticklabels(class_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_labels, fontsize=8)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold")

    for i in range(len(class_labels)):
        for j in range(len(class_labels)):
            val = cm_normalized[i, j]
            if val > 0.01:
                color = "white" if val > 0.5 else "black"
                ax.text(j, i, f"{val:.0%}", ha="center", va="center", color=color, fontsize=7)

    plt.colorbar(im, ax=ax, label="Proportion of true class")
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
        print(f"Saved confusion matrix to {out_path}")
    plt.show()
    return cm
