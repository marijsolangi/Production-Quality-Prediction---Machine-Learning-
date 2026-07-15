"""
Production Quality Prediction - Training Module
Author: Muhammad Marij
Email: mohammedmarij@gmail.com
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import joblib


def get_models():
    """Return dictionary of models to train."""
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, 
                                 random_state=42, n_jobs=-1, eval_metric='logloss')
    }


def train_with_strategy(model, X_train, y_train, strategy='class_weight'):
    """Train model with specified imbalance strategy."""
    if strategy == 'class_weight' and hasattr(model, 'class_weight'):
        model.set_params(class_weight='balanced')
    model.fit(X_train, y_train)
    return model
