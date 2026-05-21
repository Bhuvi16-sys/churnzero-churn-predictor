import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score, roc_auc_score
import xgboost as xgb
import optuna
import logging
from src.config import RANDOM_STATE

logger = logging.getLogger(__name__)

def train_baseline_xgb(X_train, y_train, X_val, y_val, is_classification=True):
    """Trains a baseline XGBoost model."""
    if is_classification:
        model = xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss')
    else:
        model = xgb.XGBRegressor(random_state=RANDOM_STATE)
        
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model

def evaluate_model(model, X_val, y_val, is_classification=True):
    """Evaluates the trained model on validation data."""
    preds = model.predict(X_val)
    if is_classification:
        acc = accuracy_score(y_val, preds)
        try:
            probs = model.predict_proba(X_val)[:, 1]
            auc = roc_auc_score(y_val, probs)
        except Exception:
            auc = None
        return {"accuracy": acc, "auc": auc}
    else:
        rmse = mean_squared_error(y_val, preds, squared=False)
        return {"rmse": rmse}

def optimize_xgb(X_train, y_train, X_val, y_val, is_classification=True, n_trials=50):
    """Uses Optuna to find the best hyperparameters for XGBoost."""
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'random_state': RANDOM_STATE
        }
        
        if is_classification:
            model = xgb.XGBClassifier(**params, eval_metric='logloss')
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            preds = model.predict(X_val)
            return accuracy_score(y_val, preds)
        else:
            model = xgb.XGBRegressor(**params)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            preds = model.predict(X_val)
            return mean_squared_error(y_val, preds, squared=False)
            
    study = optuna.create_study(direction="maximize" if is_classification else "minimize")
    study.optimize(objective, n_trials=n_trials)
    
    return study.best_params, study.best_value

def train_rf_classifier(X_train, y_train):
    """Trains a RandomForestClassifier with balanced class weights."""
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model

def train_imbalanced_xgb(X_train, y_train, X_val, y_val):
    """Trains an XGBClassifier with scale_pos_weight calculated from target distribution."""
    # scale_pos_weight = sum(negative) / sum(positive)
    neg_count = sum(y_train == 0)
    pos_count = sum(y_train == 1)
    scale_pos_weight = neg_count / pos_count
    
    model = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight, 
        random_state=RANDOM_STATE, 
        eval_metric='logloss'
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model

def calculate_pr_auc(y_true, y_probs):
    """Calculates the Precision-Recall AUC (PR-AUC) score."""
    from sklearn.metrics import precision_recall_curve, auc
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    return auc(recall, precision)

def optimize_threshold_by_cost(y_true, y_probs):
    """Loops through thresholds from 0.01 to 0.99 to find the threshold that minimizes cost.
    Cost model:
      - False Negative (FN) cost = ₹40,000
      - False Positive (FP) cost = ₹500
    """
    from sklearn.metrics import confusion_matrix
    
    best_threshold = 0.5
    min_cost = float('inf')
    best_fn = 0
    best_fp = 0
    
    cost_fn = 40000
    cost_fp = 500
    
    results = []
    
    # Generate thresholds from 0.01 to 0.99
    thresholds = np.arange(0.01, 1.00, 0.01)
    
    for th in thresholds:
        preds = (y_probs >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        
        cost = (fn * cost_fn) + (fp * cost_fp)
        results.append((th, cost, fn, fp))
        
        if cost < min_cost:
            min_cost = cost
            best_threshold = th
            best_fn = fn
            best_fp = fp
            
    return best_threshold, min_cost, best_fn, best_fp, results


