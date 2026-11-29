"""
Component 1: Multi-Source Data Ingestion and Preprocessing Module
(Thesis Chapter 3, section 3.3.1)

Loads raw CICIDS2017 CSV files, cleans them, encodes labels, scales features,
applies SMOTE to the training set, and returns a train/test split ready for
Component 2 (classification).

Hybrid-cloud telemetry sources beyond CICIDS2017 (AD, IAM, CloudTrail, WAF, etc.)
are represented conceptually in the thesis architecture diagram but are not
ingested here; this module is scoped to the CICIDS2017 experimental demonstration.
"""

import glob
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

RANDOM_SEED = 42


def load_raw_cicids2017(raw_dir: str) -> pd.DataFrame:
    """
    Load and concatenate all CICIDS2017 daily CSV files from raw_dir.

    Raises a clear error if no CSVs are found, so a missing dataset fails
    loudly instead of silently producing an empty pipeline.
    """
    csv_paths = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not csv_paths:
        raise FileNotFoundError(
            f"No CSV files found in '{raw_dir}'. Download CICIDS2017 "
            "(MachineLearningCSV.zip) from https://www.unb.ca/cic/datasets/ids-2017.html "
            "and unzip the daily CSVs into this folder."
        )

    frames = []
    for path in csv_paths:
        df = pd.read_csv(path, low_memory=False)
        # CICIDS2017 CSVs have leading whitespace in column names.
        df.columns = df.columns.str.strip()
        frames.append(df)
        print(f"Loaded {os.path.basename(path)}: {df.shape[0]:,} rows")

    combined = pd.concat(frames, ignore_index=True)
    print(f"\nTotal combined: {combined.shape[0]:,} rows, {combined.shape[1]} columns")
    return combined


def clean_data(df: pd.DataFrame, label_col: str = "Label") -> pd.DataFrame:
    """
    Handle infinite values, missing values, and duplicate rows.
    """
    df = df.copy()

    # Replace inf/-inf (common in Flow Bytes/s and Flow Packets/s columns) with NaN, then drop.
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna()
    print(f"Dropped {before - len(df):,} rows with missing/infinite values "
          f"({len(df):,} rows remaining)")

    before = len(df)
    df = df.drop_duplicates()
    print(f"Dropped {before - len(df):,} duplicate rows ({len(df):,} rows remaining)")

    # Downcast to float32 to reduce memory footprint on laptop-scale RAM.
    df[numeric_cols] = df[numeric_cols].astype(np.float32, errors="ignore")

    return df


def encode_and_scale(
    df: pd.DataFrame, label_col: str = "Label"
) -> tuple[pd.DataFrame, pd.Series, LabelEncoder, MinMaxScaler]:
    """
    Encode the label column and Min-Max scale all numeric features to [0, 1].
    """
    df = df.copy()

    label_encoder = LabelEncoder()
    y = pd.Series(label_encoder.fit_transform(df[label_col]), name=label_col)
    print("Label classes:", dict(zip(label_encoder.classes_, range(len(label_encoder.classes_)))))

    X = df.drop(columns=[label_col])
    feature_cols = X.select_dtypes(include=[np.number]).columns
    X = X[feature_cols]

    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols, index=X.index)

    return X_scaled, y, label_encoder, scaler


def split_and_balance(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    smote_sampling_strategy: str = "auto",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train/test split, then apply SMOTE to the TRAINING set only
    (the test set must stay in its natural, imbalanced form to represent
    realistic deployment conditions, per Chapter 3 section 3.6 evaluation strategy).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
    )
    print(f"Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
    print("Train class distribution before SMOTE:\n", y_train.value_counts())

    smote = SMOTE(sampling_strategy=smote_sampling_strategy, random_state=RANDOM_SEED)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    print("Train class distribution after SMOTE:\n", pd.Series(y_train_bal).value_counts())

    return X_train_bal, X_test, y_train_bal, y_test


def run_preprocessing_pipeline(
    raw_dir: str, label_col: str = "Label", test_size: float = 0.2
):
    """
    Convenience wrapper that runs the full Component 1 pipeline end to end.
    """
    raw_df = load_raw_cicids2017(raw_dir)
    clean_df = clean_data(raw_df, label_col=label_col)
    X, y, label_encoder, scaler = encode_and_scale(clean_df, label_col=label_col)
    X_train, X_test, y_train, y_test = split_and_balance(X, y, test_size=test_size)
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "label_encoder": label_encoder,
        "scaler": scaler,
        "feature_names": list(X.columns),
    }


if __name__ == "__main__":
    result = run_preprocessing_pipeline(raw_dir="../data/raw")
    print("\nPreprocessing complete.")
    print("Feature count:", len(result["feature_names"]))
