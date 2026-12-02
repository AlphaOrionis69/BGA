"""Shared importable model wrappers for the hierarchical BGA + XAI pipeline."""

from sklearn.preprocessing import LabelEncoder
import xgboost as xgb


class LabelEncodedXGB:
    """Wrapper around XGBClassifier to support string class labels and TreeExplainer cleanly across pickle/joblib."""

    def __init__(self, **xgb_params):
        self.xgb_params = xgb_params
        self.le = LabelEncoder()
        self.model = xgb.XGBClassifier(**xgb_params)
        self.classes_ = None

    def fit(self, X, y):
        y_enc = self.le.fit_transform(y)
        self.classes_ = self.le.classes_
        self.model.fit(X, y_enc)
        return self

    def predict(self, X):
        return self.le.inverse_transform(self.model.predict(X))

    def predict_proba(self, X):
        return self.model.predict_proba(X)
