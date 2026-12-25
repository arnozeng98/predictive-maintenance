"""Candidate models: rule-based baseline, logistic regression and LightGBM."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from pdm.config import SEED
from pdm.features import CATEGORICAL, FEATURES, NUMERIC


class RuleBaseline:
    """Approximates current practice: prioritise positions with repeated / severe fault messages."""

    name = "rule_baseline"

    def fit(self, X: pd.DataFrame, y: pd.Series, **_) -> "RuleBaseline":
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        score = X.faults_7d.fillna(0) + 2 * X.severe_faults_7d.fillna(0) + 0.1 * X.faults_30d.fillna(0)
        p = 1 - np.exp(-0.2 * score.to_numpy())
        return np.c_[1 - p, p]


def _clip(x):
    return np.clip(x, -20, 20)


class LogisticModel:
    """Linear baseline: median imputation + missing indicators, winsorising, scaling, one-hot categories."""

    name = "logistic_regression"

    def __init__(self):
        numeric = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("clip", FunctionTransformer(_clip, feature_names_out="one-to-one")),
            ]
        )
        pre = ColumnTransformer(
            [("num", numeric, NUMERIC), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]
        )
        self.pipe = Pipeline(
            [("pre", pre), ("clf", LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=3000))]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series, **_) -> "LogisticModel":
        self.pipe.fit(X[FEATURES], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(X[FEATURES])


class LightGBMModel:
    """Gradient-boosted trees: native missing-value handling and categoricals; imbalance via class weighting."""

    name = "lightgbm"

    def __init__(self, **params):
        defaults = dict(
            n_estimators=3000,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=200,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            scale_pos_weight=10.0,
            metric="average_precision",
            random_state=SEED,
            verbose=-1,
        )
        defaults.update(params)
        self.clf = lgb.LGBMClassifier(**defaults)

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val: pd.DataFrame | None = None, y_val: pd.Series | None = None) -> "LightGBMModel":
        kwargs = {}
        if X_val is not None:
            kwargs = dict(eval_X=(X_val[FEATURES],), eval_y=(y_val,), callbacks=[lgb.early_stopping(200, verbose=False)])
        self.clf.fit(X[FEATURES], y, categorical_feature=CATEGORICAL, **kwargs)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(X[FEATURES])

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Per-row SHAP values (log-odds) from LightGBM's built-in TreeSHAP; last column is the bias."""
        contrib = self.clf.booster_.predict(X[FEATURES], pred_contrib=True)
        return pd.DataFrame(contrib, columns=FEATURES + ["bias"], index=X.index)
