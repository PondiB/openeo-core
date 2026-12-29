"""XGBoost backend – estimator builder for the MLModel layer.

This module is **internal**.  Users should use the openEO process functions
(``mlm_class_xgboost``, ``ml_fit``, ``ml_predict``) from
``openeo_core.model.base``.
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Any

import numpy as np
import pandas as pd


def import_xgboost() -> Any:
    """Import xgboost, loading PyTorch first on macOS when it is installed.

    The two wheels use separate copies of the OpenMP runtime there, and
    PyTorch deadlocks if XGBoost's copy was loaded first.
    """
    if sys.platform == "darwin" and importlib.util.find_spec("torch") is not None:
        import torch  # noqa: F401
    import xgboost

    return xgboost


class LabelEncodedXGBClassifier:
    """``XGBClassifier`` that accepts any class labels.

    XGBoost itself only accepts the integers ``0..n_classes-1``.
    """

    def __init__(self, **params: Any) -> None:
        self.classifier = import_xgboost().XGBClassifier(**params)
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LabelEncodedXGBClassifier":
        if pd.isna(y).any():
            raise ValueError("The target contains missing labels.")
        self.classes_, encoded = np.unique(y, return_inverse=True)
        self.classifier.fit(X, encoded)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.classes_ is None:
            raise RuntimeError("Model has not been fitted.")
        return self.classes_[self.classifier.predict(X).astype(int)]


def build_xgboost_estimator(
    *,
    task: str,
    learning_rate: float = 0.15,
    max_depth: int = 5,
    min_child_weight: float = 1,
    subsample: float = 0.8,
    min_split_loss: float = 1,
    seed: int | None = None,
) -> Any:
    """Build an XGBoost estimator from openEO parameters.

    Parameters
    ----------
    task : str
        ``"classification"`` or ``"regression"``.
    learning_rate
        Step size shrinkage (eta).
    max_depth
        Maximum tree depth.
    min_child_weight
        Minimum sum of instance weight needed in a child.
    subsample
        Subsample ratio of training instances.
    min_split_loss
        Minimum loss reduction (maps to XGBoost ``gamma``).
    seed
        Random seed (maps to ``random_state``).
    """
    common: dict[str, Any] = {
        "learning_rate": learning_rate,
        "max_depth": max_depth,
        "min_child_weight": min_child_weight,
        "subsample": subsample,
        "gamma": min_split_loss,  # XGBoost's name for min_split_loss
        "random_state": seed,
    }

    if task == "classification":
        return LabelEncodedXGBClassifier(**common)
    elif task == "regression":
        return import_xgboost().XGBRegressor(**common)
    else:
        raise ValueError(f"Unknown task {task!r}")
