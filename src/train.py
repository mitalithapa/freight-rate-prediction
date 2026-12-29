"""Replay the last historical window, then refit the submission and chart models."""

import json
import joblib
import numpy as np
import pandas as pd

from .audit import DATA
from .benchmark import score
from .pipeline import RateModel
from .revised import TrendRate

ROOT = DATA.parent
OUT = ROOT / "outputs"
MODELS = ROOT / "models"


def metrics(frame, prediction):
    y = frame.posted_rate.to_numpy()
    return {"n": len(frame), **score(y, np.asarray(prediction)),
            "under_pct": float(100 * np.mean(np.asarray(prediction) < y))}


def evaluate(train, test, config):
    if train.date.max() >= test.date.min():
        raise ValueError("Overlapping holdout")
    pred = {}
    pred["revised"] = TrendRate().fit(train).predict(test.drop(columns="posted_rate"))
    median = (train.posted_rate/train.distance).groupby(train.equipment).median()
    pred["baseline"] = (test.distance * test.equipment.map(median)).to_numpy()
    for variant, spec in config.items():
        fitted = RateModel(variant, spec).fit(train)
        pred[variant] = fitted.predict(test)
        if variant == "standard":
            pred.update(fitted.components(test))
    report = {key: metrics(test, values) for key, values in pred.items()}
    result = test[["load_id", "date", "equipment", "distance", "posted_rate"]].assign(**pred)
    result.to_csv(OUT / "holdout.csv", index=False)
    for title, key in [("month", result.date.str[:7]), ("equipment", result.equipment),
                       ("miles", pd.cut(result.distance, [0, 500, 1500, np.inf],
                                        labels=["1-500", "501-1500", "1501+"]))]:
        report[title] = {str(k): metrics(g, g.revised)
                         for k, g in result.groupby(key, observed=True)}
    err = (result.posted_rate - result.revised).abs()
    top = err.nlargest(int(np.ceil(len(err)*.01)))
    report["tail"] = dict(n=len(top), absolute_fraction=top.sum()/err.sum(),
                          squared_fraction=(top**2).sum()/(err**2).sum())
    return report


def main():
    for folder in [OUT, MODELS]:
        folder.mkdir(exist_ok=True)
    config = json.loads((ROOT / "selection.json").read_text())
    raw = pd.read_csv(DATA / "train_test.csv")
    if len(raw) != 48000 or raw.date.max() != "2025-10-31" or not raw.load_id.is_unique:
        raise ValueError("Unexpected development sample")
    early = raw.date < "2025-09-01"
    report = evaluate(raw[early], raw[~early], config)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)
    for variant, estimator in [("submission", TrendRate()),
                               ("chart", RateModel("chart",config["chart"]))]:
        model = estimator.fit(raw)
        joblib.dump(model, MODELS / f"{variant}.joblib", compress=3)
        print(f"Fitted {variant} on {len(raw):,} loads", flush=True)


if __name__ == "__main__":
    main()
