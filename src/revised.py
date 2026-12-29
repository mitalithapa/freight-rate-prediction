"""Robust freight rate regression with separate price trend and market terms."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .features import transform, training_stats, CATEGORIES
from .models import THREADS


class TrendRate:
    """Fit a mileage-weighted Huber objective with a small ridge penalty.

    The cutoff is in dollars per mile. Ten reweighting steps limit the
    influence of very large deviations without removing any observations.
    """
    def __init__(self, mode="quarter", penalty=2.0, space="city", cutoff=.035):
        self.mode = mode
        self.penalty = penalty
        self.space = space
        self.cutoff = cutoff

    def design(self, frame, fit=False):
        x = transform(self.stats, frame, "standard")
        date = pd.to_datetime(frame.date)
        x["log_miles"] = np.log(x.distance)
        if self.space == "city":
            x = x.drop(columns=[c for c in x if c.endswith(("_lat", "_lon"))])
        if self.mode != "market":
            x["elapsed"] = (date - self.start).dt.days
        if self.mode in ("quarter", "calendar"):
            remaining = (date.dt.to_period("Q").dt.end_time - date).dt.days
            x["quarter_end"] = (1 - remaining / 21).clip(lower=0)
        if self.mode == "calendar":
            x = x.drop(columns=["market","missing_market"])
        cats, num = x[CATEGORIES], x.drop(columns=CATEGORIES)
        if fit:
            self.enc = OneHotEncoder(handle_unknown="ignore").fit(cats)
            self.scale = StandardScaler().fit(num)
        return hstack([self.enc.transform(cats), csr_matrix(self.scale.transform(num))],
                      format="csr")

    def fit(self, train):
        self.stats = training_stats(train)
        self.start = pd.to_datetime(train.date).min()
        x = self.design(train, fit=True)
        y = (train.posted_rate / train.distance).to_numpy()
        miles = train.distance.to_numpy() / 1000.
        weights = miles.copy()
        with threadpool_limits(limits=THREADS):
            for _ in range(10):
                self.model = Ridge(alpha=self.penalty, solver="lsqr", tol=1e-7,
                                   max_iter=500).fit(x, y, sample_weight=weights)
                residual = np.abs(y - self.model.predict(x))
                weights = miles / np.maximum(1., residual / self.cutoff)
        return self

    def predict(self, frame):
        return np.maximum(.01, self.model.predict(self.design(frame))*frame.distance.to_numpy())
