"""
Component 3: XAI Explanation Module
(Thesis Chapter 3, section 3.3.3)

Applies SHAP TreeExplainer for global and local feature-attribution
explanations, and LIME for complementary local surrogate explanations.

Design choice (state this explicitly in Chapter 4): global SHAP summary
plots are computed on a representative subsample rather than the full test
set, since SHAP's computational cost scales with both rows and features.
This is standard practice for laptop-scale hardware and does not affect the
validity of per-instance (local) explanations, which are always computed
on the specific instance being explained.
"""

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

RANDOM_SEED = 42
DEFAULT_SHAP_SAMPLE_SIZE = 3000


def build_shap_explainer(model) -> shap.TreeExplainer:
    """
    Build a SHAP TreeExplainer for the trained XGBoost model. TreeExplainer
    is used (not KernelExplainer) because it is exact and polynomial-time
    for tree ensembles, per Chapter 2 section 2.1.4.
    """
    return shap.TreeExplainer(model)


def compute_global_shap_values(
    explainer: shap.TreeExplainer,
    X: pd.DataFrame,
    sample_size: int = DEFAULT_SHAP_SAMPLE_SIZE,
):
    """
    Compute SHAP values on a representative subsample for global
    feature-importance analysis (summary plots, bar plots).
    """
    if len(X) > sample_size:
        X_sample = X.sample(n=sample_size, random_state=RANDOM_SEED)
    else:
        X_sample = X
    shap_values = explainer.shap_values(X_sample)
    return shap_values, X_sample


def plot_global_shap_summary(shap_values, X_sample: pd.DataFrame, class_index: int, out_path: str):
    """
    Save a SHAP summary (beeswarm) plot for a given class to out_path.
    For multi-class XGBoost, shap_values is a list of arrays (one per class);
    for binary classification, adapt indexing accordingly.
    """
    import matplotlib.pyplot as plt

    plt.figure()
    if isinstance(shap_values, list):
        values = shap_values[class_index]
    elif shap_values.ndim == 3:
        values = shap_values[:, :, class_index]
    else:
        values = shap_values
    shap.summary_plot(values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP summary plot to {out_path}")


def top_shap_features(shap_values, feature_names: list, class_index: int, top_n: int = 10) -> pd.DataFrame:
    """
    Return the top_n features by mean absolute SHAP value for a given class.
    Used by Component 4 to drive the recommendation-mapping lookup.
    """
    if isinstance(shap_values, list):
        values = shap_values[class_index]
    elif shap_values.ndim == 3:
        values = shap_values[:, :, class_index]
    else:
        values = shap_values
    mean_abs = np.abs(values).mean(axis=0)
    ranking = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return ranking


def explain_single_instance_shap(explainer: shap.TreeExplainer, instance: pd.DataFrame):
    """
    Compute local SHAP values for a single instance (one row DataFrame).
    Used in the ERDL pipeline to produce the per-instance explanation that
    feeds Component 4's recommendation mapping and Component 6's audit record.
    """
    return explainer.shap_values(instance)


def build_lime_explainer(
    X_train: pd.DataFrame, class_names: list, feature_names: list = None
) -> LimeTabularExplainer:
    """
    Build a LIME tabular explainer, fit on the training distribution.
    """
    return LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=feature_names or list(X_train.columns),
        class_names=class_names,
        mode="classification",
        random_state=RANDOM_SEED,
    )


def explain_single_instance_lime(
    explainer: LimeTabularExplainer, model, instance: pd.Series, num_features: int = 10
):
    """
    Generate a LIME explanation for a single instance. `instance` should be
    a 1-D array/Series of feature values (not a full DataFrame row with index).
    """
    exp = explainer.explain_instance(
        instance.values if hasattr(instance, "values") else instance,
        model.predict_proba,
        num_features=num_features,
    )
    return exp


def shap_value_consistency(
    explainer: shap.TreeExplainer,
    X: pd.DataFrame,
    feature_names: list,
    class_index: int,
    n_subsamples: int = 5,
    subsample_size: int = 500,
) -> pd.DataFrame:
    """
    Assess SHAP value stability by computing SHAP values across repeated
    random subsamples of the test set and measuring the variance of each
    feature's mean absolute SHAP value across runs, per Chapter 3 section 3.6.
    """
    records = []
    for i in range(n_subsamples):
        sample = X.sample(n=min(subsample_size, len(X)), random_state=RANDOM_SEED + i)
        values = explainer.shap_values(sample)
        if isinstance(values, list):
            values = values[class_index]
        elif values.ndim == 3:
            values = values[:, :, class_index]
        records.append(np.abs(values).mean(axis=0))

    stacked = np.vstack(records)
    result = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": stacked.mean(axis=0),
            "std_abs_shap": stacked.std(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    return result
