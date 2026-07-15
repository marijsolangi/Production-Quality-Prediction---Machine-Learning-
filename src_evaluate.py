"""
Production Quality Prediction - Evaluation Module
Author: Muhammad Marij
Email: mohammedmarij@gmail.com
"""

from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, average_precision_score,
    confusion_matrix, classification_report
)
import pandas as pd


def evaluate_model(model, X_test, y_test):
    """Compute all imbalance-appropriate metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1': f1_score(y_test, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, y_prob),
        'PR-AUC': average_precision_score(y_test, y_prob),
        'MCC': matthews_corrcoef(y_test, y_pred)
    }
