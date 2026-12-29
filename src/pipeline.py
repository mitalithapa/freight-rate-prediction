"""Fit the selected model components and save the preprocessing needed at inference."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .features import CATEGORIES, training_stats, transform
from .models import THREADS, estimator


def linear_features(x, equipment):
    z = x.copy()
    for item in equipment:
        z["slope_" + item] = z.inv_distance * (z.equipment == item)
    return z


class RateModel:
    def __init__(self, variant, config):
        self.variant = variant
        self.config = config
        self.share = config["cat_share"]
        if not 0 <= self.share <= 1:
            raise ValueError("Invalid blend weight")

    def fit(self, train):
        self.stats = training_stats(train)
        x = transform(self.stats, train, self.variant)
        weights = (train.distance / train.distance.mean()).to_numpy()
        y = (train.posted_rate / train.distance).to_numpy()
        if self.share > 0:
            self.cat = estimator("CatBoost").set_params(**self.config["catboost"])
            self.cat.fit(x, y, sample_weight=weights)
        if self.share < 1:
            self.equipment = sorted(train.equipment.unique())
            a = linear_features(x, self.equipment)
            self.encoder = ColumnTransformer([
                ("cities", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
                ("scaled", StandardScaler(), [c for c in a if c not in CATEGORIES])
            ], sparse_threshold=1.0)
            self.scale = np.median(y)
            self.huber = estimator("Huber")
            with threadpool_limits(limits=THREADS):
                self.huber.fit(self.encoder.fit_transform(a), y/self.scale, sample_weight=weights)
        return self

    def components(self, frame):
        x = transform(self.stats, frame, self.variant)
        distance = x.distance.to_numpy()
        predictions = {}
        if self.share > 0:
            predictions["CatBoost"] = np.maximum(.01, self.cat.predict(x) * distance)
        if self.share < 1:
            a = self.encoder.transform(linear_features(x, self.equipment))
            predictions["Huber"] = np.maximum(.01, self.huber.predict(a) * self.scale * distance)
        return predictions

    def predict(self, frame):
        pred = self.components(frame)
        result = self.share * pred.get("CatBoost", 0.) + (1-self.share) * pred.get("Huber", 0.)
        if not np.isfinite(result).all() or (result <= 0).any():
            raise ValueError("Invalid predicted price")
        return result
