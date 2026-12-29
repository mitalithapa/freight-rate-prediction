"""Run the predefined development comparison. No final models are saved."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd

from .audit import DATA
from .features import features
from .models import FAMILIES, SEED, forecast

OUT = DATA.parent / "outputs" / "benchmark"
SPLITS = [("May-Jun", "2025-05-01", "2025-07-01"),
          ("Jul-Aug", "2025-07-01", "2025-09-01")]
SPECS = [("Median", "rpm")] + [(f, t) for f in FAMILIES for t in ("total", "rpm")]


def splits(data):
    for name, start, end in SPLITS:
        train = data[data.date < start]
        check = data[(data.date >= start) & (data.date < end)]
        yield name, train, check
    pool = sorted(set(train.pickup) | set(train.delivery))
    cities = np.random.default_rng(SEED).choice(pool, 4, replace=False)
    print("Withheld cities:", ", ".join(sorted(cities)), flush=True)
    def touches(frame):
        return frame.pickup.isin(cities) | frame.delivery.isin(cities)
    yield "Cities", train[~touches(train)], check[touches(check)]


def score(truth, pred):
    err = pred - truth
    return {"mae": np.mean(np.abs(err)), "rmse": np.sqrt(np.mean(err**2)),
            "bias": np.mean(err), "median_ae": np.median(np.abs(err)),
            "r2": 1 - np.sum(err**2) / np.sum((truth - np.mean(truth))**2)}


def run(data, family, target, variant="standard"):
    key = f"{family}_{target}_{variant}"
    rows = []
    for name, train, check in splits(data):
        start = perf_counter()
        if train.date.max() >= check.date.min() or check.date.max() >= "2025-09-01":
            raise ValueError("Invalid time split")
        x, z = features(train, train, variant), features(train, check, variant)
        pred = forecast(family, target, train, x, z)
        if not np.isfinite(pred).all() or (pred <= 0).any():
            raise ValueError("Invalid prediction")
        rows.append(check[["load_id", "date", "posted_rate", "distance", "equipment"]]
                    .assign(split=name, prediction=pred))
        print(key, name, len(train), len(check),
              f"MAE {np.abs(pred - check.posted_rate).mean():.2f} ({perf_counter()-start:.1f}s)",
              flush=True)
    pd.concat(rows).to_csv(OUT / (key + ".csv"), index=False)


def summarize():
    summary, monthly = [], []
    files = sorted(OUT.glob("*_*_*.csv"))
    reference = None
    for path in files:
        family, target, variant = path.stem.split("_", 2)
        frame = pd.read_csv(path).sort_values(["split", "load_id"])
        identity = frame[["split", "load_id", "date", "posted_rate"]].reset_index(drop=True)
        if reference is None:
            reference = identity
        pd.testing.assert_frame_equal(reference, identity)
        timed = frame[frame.split != "Cities"]
        if timed.load_id.duplicated().any() or timed.date.max() >= "2025-09-01":
            raise ValueError("Invalid comparison rows")
        row = dict(family=family, target=target, variant=variant,
                   **score(timed.posted_rate, timed.prediction))
        for label, group in frame.groupby("split"):
            row[label] = (group.posted_rate - group.prediction).abs().mean()
        summary.append(row)
        for month, group in timed.groupby(timed.date.str[:7]):
            monthly.append(dict(model=path.stem, month=month, n=len(group),
                                **score(group.posted_rate, group.prediction)))
    result = pd.DataFrame(summary).sort_values("mae")
    result.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(monthly).to_csv(OUT / "monthly.csv", index=False)
    print(result.round(3).to_string(index=False))
    eligible = result[result.variant == "standard"]
    if len(eligible) == len(SPECS):
        tied = eligible[eligible.mae <= 1.01 * eligible.mae.min()]
        print("Selection rule leader:", tied.sort_values(["Cities", "rmse"]).iloc[0].to_dict())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+", choices=["Median", *FAMILIES])
    parser.add_argument("--targets", nargs="+", choices=["rpm", "total"])
    parser.add_argument("--variants", nargs="+", default=["standard"],
                        choices=["standard", "no_market", "quote", "chart"])
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if not args.summary_only:
        data = pd.read_csv(DATA / "train_test.csv")
        data = data[data.date < "2025-09-01"].copy()
        for family, target in SPECS:
            if args.families and family not in args.families:
                continue
            if args.targets and target not in args.targets:
                continue
            for variant in args.variants:
                run(data, family, target, variant)
    summarize()


if __name__ == "__main__":
    main()
