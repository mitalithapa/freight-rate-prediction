"""Sensitivity of the rate-per-mile shortlist to a different set of withheld cities."""

import argparse

import numpy as np
import pandas as pd

from .audit import DATA
from .benchmark import OUT, score
from .features import features
from .models import SEED, FAMILIES, forecast


def groups(train):
    cities = sorted(set(train.pickup) | set(train.delivery))
    rng = np.random.default_rng(SEED)
    for _ in range(4):
        sample = sorted(rng.choice(cities, 4, replace=False))
        yield sample
        cities = sorted(set(cities).difference(sample))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("families", nargs="+", choices=FAMILIES)
    args = parser.parse_args()
    df = pd.read_csv(DATA / "train_test.csv")
    before = df[df.date < "2025-07-01"]
    after = df[(df.date >= "2025-07-01") & (df.date < "2025-09-01")]
    OUT.mkdir(parents=True, exist_ok=True)
    for family in args.families:
        results = []
        for i, cities in enumerate(groups(before), start=1):
            train = before[~before.pickup.isin(cities) & ~before.delivery.isin(cities)]
            test = after[after.pickup.isin(cities) | after.delivery.isin(cities)]
            pred = forecast(family, "rpm", train, features(train, train), features(train, test))
            metrics = score(test.posted_rate, pred)
            print(family, i, cities, len(test), round(metrics["mae"], 2), flush=True)
            results.append(dict(group=i, cities=", ".join(cities), n=len(test),
                                family=family, **metrics))
        pd.DataFrame(results).to_csv(OUT / f"cities_{family}.csv", index=False)


if __name__ == "__main__":
    main()
