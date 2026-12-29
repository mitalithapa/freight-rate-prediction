"""Fixed CPU configurations for the freight comparison."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .features import CATEGORIES

SEED = 42
THREADS = 4
FAMILIES = ("Ridge", "Huber", "Forest", "HistGB", "CatBoost", "LightGBM", "XGBoost")


def design(family, x, z, target):
    x, z = x.copy(), z.copy()
    if family in ("Ridge", "Huber"):
        # Allow each equipment type its own slope and account for a fixed load fee.
        for frame in (x, z):
            for equipment in sorted(x.equipment.unique()):
                term = "distance" if target == "total" else "inv_distance"
                frame["slope_" + equipment] = frame[term] * (frame.equipment == equipment)
    if family in ("Ridge", "Huber", "Forest"):
        enc = ColumnTransformer([
            ("cities", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
            ("scaled", StandardScaler(), [c for c in x if c not in CATEGORIES]),
        ], sparse_threshold=0.0 if family == "Forest" else 1.0)
        return enc.fit_transform(x), enc.transform(z)
    if family in ("HistGB", "LightGBM", "XGBoost"):
        for col in CATEGORIES:
            levels = pd.CategoricalDtype(sorted(x[col].unique()))
            x[col] = x[col].astype(levels)
            z[col] = z[col].astype(levels)
    return x, z


def estimator(family):
    if family == "Ridge":
        return Ridge(alpha=10, solver="lsqr", tol=1e-6)
    if family == "Huber":
        return HuberRegressor(epsilon=1.35, max_iter=500, alpha=1.0)
    if family == "Forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=120, min_samples_leaf=20,
            max_features=.8, n_jobs=THREADS, random_state=SEED)
    if family == "HistGB":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(loss="absolute_error", learning_rate=.075,
            max_iter=300, max_leaf_nodes=31, min_samples_leaf=40, early_stopping=False,
            categorical_features="from_dtype", random_state=SEED)
    if family == "CatBoost":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=300, learning_rate=.075, depth=6,
            loss_function="MAE", cat_features=CATEGORIES, random_seed=SEED,
            verbose=False, allow_writing_files=False, thread_count=THREADS)
    if family == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=300, learning_rate=.075, num_leaves=31,
            min_child_samples=40, objective="regression_l1", n_jobs=THREADS,
            random_state=SEED, verbosity=-1, deterministic=True, force_col_wise=True)
    if family == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, learning_rate=.075, max_depth=6,
            objective="reg:absoluteerror", tree_method="hist", enable_categorical=True,
            random_state=SEED, n_jobs=THREADS)
    raise ValueError(family)


def forecast(family, target, train, x, z):
    distance = train.distance.to_numpy()
    y = train.posted_rate.to_numpy()
    test_distance = z.distance.to_numpy()
    if family == "Median":
        by_type = (train.posted_rate / train.distance).groupby(train.equipment).median()
        return z.equipment.map(by_type).fillna(np.median(y / distance)).to_numpy() * test_distance
    if target not in ("total", "rpm"):
        raise ValueError(target)
    a, b = design(family, x, z, target)
    weights = np.ones(len(y))
    if target == "rpm":
        y = y / distance
        # Normalized mileage weights turn absolute rate errors into dollar errors.
        weights = distance / distance.mean()
    scale = np.median(y) if family in ("Ridge", "Huber") else 1.0
    model = estimator(family)
    with threadpool_limits(limits=THREADS):
        model.fit(a, y / scale, sample_weight=weights)
        pred = model.predict(b) * scale
    if target == "rpm":
        pred = pred * test_distance
    return np.maximum(pred, 0.01)
