import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class FrustrationScoreTransformer(BaseEstimator, TransformerMixin):
    """Calculates frustration score: (total_complaints * escalation_count) + unresolved_complaint_count."""
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_arr = np.asarray(X)
        total_complaints = np.nan_to_num(X_arr[:, 0], nan=0.0)
        escalation_count = np.nan_to_num(X_arr[:, 1], nan=0.0)
        unresolved_complaint_count = np.nan_to_num(X_arr[:, 2], nan=0.0)
        
        frustration_score = (total_complaints * escalation_count) + unresolved_complaint_count
        return frustration_score.reshape(-1, 1)

class BalanceDrainTransformer(BaseEstimator, TransformerMixin):
    """Creates a binary flag if balance_decline_percentage > 10."""
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_arr = np.asarray(X)
        balance_decline_percentage = np.nan_to_num(X_arr[:, 0], nan=0.0)
        
        is_balance_drain = (balance_decline_percentage > 10.0).astype(float)
        return is_balance_drain.reshape(-1, 1)

class DigitalDecayTransformer(BaseEstimator, TransformerMixin):
    """Calculates digital decay: last_login_days / (total_digital_logins + 1)."""
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_arr = np.asarray(X)
        last_login_days = np.nan_to_num(X_arr[:, 0], nan=0.0)
        total_digital_logins = np.nan_to_num(X_arr[:, 1], nan=0.0)
        
        digital_decay = last_login_days / (total_digital_logins + 1.0)
        return digital_decay.reshape(-1, 1)
