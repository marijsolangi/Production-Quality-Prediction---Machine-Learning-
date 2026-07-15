"""
Production Quality Prediction - Preprocessing Module
Author: Muhammad Marij
Email: mohammedmarij@gmail.com

Refactored preprocessing functions for production use.
Import these in scripts or notebooks for reusable data cleaning.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib


def load_stratified_sample(csv_path, sample_size=100000, random_state=42):
    """Load a stratified sample preserving class distribution."""
    response_df = pd.read_csv(csv_path, usecols=['Response'])
    defect_rate = response_df['Response'].mean()

    n_defective = int(sample_size * defect_rate)
    n_good = sample_size - n_defective

    defective_indices = response_df[response_df['Response'] == 1].index.tolist()
    good_indices = response_df[response_df['Response'] == 0].index.tolist()

    np.random.seed(random_state)
    sampled_defective = np.random.choice(defective_indices, size=n_defective, replace=False)
    sampled_good = np.random.choice(good_indices, size=n_good, replace=False)

    sampled_indices = sorted(list(sampled_defective) + list(sampled_good))
    skip_rows = [i+1 for i in range(len(response_df)) if i not in sampled_indices]

    df = pd.read_csv(csv_path, skiprows=skip_rows)
    df.columns = pd.read_csv(csv_path, nrows=0).columns
    return df


def clean_data(df, missing_threshold=0.9):
    """Drop high-missing features and separate X/y."""
    missing_pct = df.isnull().sum() / len(df)
    features_to_keep = missing_pct[missing_pct <= missing_threshold].index.tolist()
    features_to_keep = [f for f in features_to_keep if f != 'Response']

    X = df[features_to_keep].copy()
    y = df['Response'].copy()

    # Median imputation
    medians = X.median()
    X = X.fillna(medians)

    return X, y, medians, features_to_keep


def remove_low_variance(X, threshold=0.01):
    """Remove near-zero variance features."""
    selector = VarianceThreshold(threshold=threshold)
    X_var = selector.fit_transform(X)
    kept_features = X.columns[selector.get_support()].tolist()
    return pd.DataFrame(X_var, columns=kept_features, index=X.index), kept_features


def split_and_scale(X, y, test_size=0.2, random_state=42):
    """Stratified split + StandardScaler."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    return (pd.DataFrame(X_train_s, columns=X.columns, index=X_train.index),
            pd.DataFrame(X_test_s, columns=X.columns, index=X_test.index),
            y_train, y_test, scaler)


def apply_smote(X_train, y_train, random_state=42):
    """Apply SMOTE to training data only."""
    smote = SMOTE(random_state=random_state)
    return smote.fit_resample(X_train, y_train)
