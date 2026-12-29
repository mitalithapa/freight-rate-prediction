"""Build features with preprocessing statistics learned only on training loads."""

import numpy as np
import pandas as pd

CATEGORIES = ["pickup", "delivery", "equipment", "weekday"]


def training_stats(train):
    valid = train.weight.where(train.weight > 0)
    return {"equipment": valid.groupby(train.equipment).median().to_dict(),
            "weight": valid.median(), "market": train.market_index.median()}


def features(train, frame, variant="standard"):
    return transform(training_stats(train), frame, variant)


def transform(stats, frame, variant="standard"):
    if variant not in {"standard", "quote", "chart", "no_market"}:
        raise ValueError(variant)
    x = frame[["pickup", "delivery", "equipment", "distance"]].copy()
    date = pd.to_datetime(frame.date)
    x["weekday"] = date.dt.weekday.astype(str)
    x["weekend"] = date.dt.weekday.ge(5).astype(int)
    x["month_end"] = (date.dt.days_in_month - date.dt.day < 3).astype(int)
    weight = frame.weight.where(frame.weight > 0)
    x["missing_weight"] = weight.isna().astype(int)
    x["weight"] = weight.fillna(frame.equipment.map(stats["equipment"])).fillna(stats["weight"])
    x["inv_distance"] = 1 / frame.distance
    if variant != "chart":
        for axis in ("lat", "lon"):
            for end in ("pickup", "delivery"):
                name = f"{end}_{axis}"
                x[name] = frame[name]
            x["delta_" + axis] = frame["delivery_" + axis] - frame["pickup_" + axis]
    if variant in ("standard", "quote"):
        x["missing_market"] = frame.market_index.isna().astype(int)
        x["market"] = frame.market_index.fillna(stats["market"])
    if variant == "quote":
        x["quote"] = frame.quote_signal
    if not np.isfinite(x.drop(columns=CATEGORIES).to_numpy()).all():
        raise ValueError("Missing or nonfinite engineered feature")
    return x
