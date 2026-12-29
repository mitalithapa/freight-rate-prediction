"""Select RPM models on pre-September windows. Run benchmark commands first."""
import json
import numpy as np
import pandas as pd

from .audit import DATA
from .benchmark import OUT, splits, score
from .models import estimator
from .features import features

ROOT = DATA.parent
GRID = [(4, .10), (6, .075), (8, .055)]
ROUNDS = (150, 300, 500)
SHARES = (0., .25, .50, .75, 1.)


def select(table):
    near = table[table.mae <= 1.01 * table.mae.min()]
    return near.sort_values(["cities", "rmse"]).iloc[0]


def measure(frame, names):
    rows = []
    timed = frame.split != "Cities"
    for name in names:
        for w in SHARES:
            if not w and rows:
                continue
            est = w * frame[name] + (1 - w) * frame.Huber
            if not np.isfinite(est).all():
                raise ValueError("Predictions missing or nonfinite")
            loss = (est - frame.posted_rate).abs()
            rows.append(dict(cat=name if w else "none", share=w,
                             **score(frame.posted_rate[timed], est[timed]),
                             cities=loss[~timed].mean(),
                             may_jun=loss[frame.split=="May-Jun"].mean(),
                             jul_aug=loss[frame.split=="Jul-Aug"].mean()))
    return pd.DataFrame(rows).sort_values("mae")


def cached(family, variant):
    df = pd.read_csv(OUT / f"{family}_rpm_{variant}.csv")
    if df.date.max() >= "2025-09-01":
        raise ValueError("Benchmark includes reserved dates")
    return df.set_index(["split", "load_id"], verify_integrity=True)


def main():
    raw = pd.read_csv(DATA / "train_test.csv")
    raw = raw[raw.date < "2025-09-01"]
    params, blocks = {}, []
    for label, train, check in splits(raw):
        x = features(train, train)
        z = features(train, check)
        block = check[["load_id", "posted_rate"]].assign(split=label)
        for depth, lr in GRID:
            print(label, depth, lr, flush=True)
            model = estimator("CatBoost").set_params(depth=depth, learning_rate=lr,
                                                      iterations=max(ROUNDS))
            model.fit(x, train.posted_rate / train.distance,
                      sample_weight=train.distance / train.distance.mean())
            for n in ROUNDS:
                key = f"d{depth}_{n}"
                params[key] = dict(depth=depth, learning_rate=lr, iterations=n)
                block[key] = np.maximum(.01, model.predict(z, ntree_end=n) * check.distance)
        blocks.append(block)
    data = pd.concat(blocks).set_index(["split", "load_id"], verify_integrity=True)
    data["Huber"] = cached("Huber", "standard").prediction
    data["original"] = cached("CatBoost", "standard").prediction
    np.testing.assert_allclose(data.d6_300, data.original, rtol=1e-6)
    table = measure(data.reset_index(), params)
    chart = cached("Huber", "chart").rename(columns={"prediction":"Huber"})
    chart["d6_300"] = cached("CatBoost", "chart").prediction
    small = measure(chart.reset_index(), ["d6_300"])
    config = {}
    for task, results in [("standard", table), ("chart", small)]:
        best = select(results)
        print(task, results.round(3).to_string(index=False), flush=True)
        config[task] = dict(catboost=params.get(best["cat"]), cat_share=float(best.share))
        results.to_csv(ROOT / "outputs" / f"tuning_{task}.csv", index=False)
    print(config)
    (ROOT / "selection.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
