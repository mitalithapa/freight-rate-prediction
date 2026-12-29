"""Forward predictions for the revised approaches, with no target-derived inputs at prediction."""
import pandas as pd

from .replay import OUT, DATA, windows
from .revised import TrendRate

SPECS = {
    "index_only": {"mode": "market"},
    "linear_trend": {"mode": "trend"},
    "no_index": {"mode": "calendar"},
    "coordinates": {"space": "coordinates"},
    "robust": {},
    "moderate": {"cutoff": .10},
    "wide": {"cutoff": .25},
}


def main():
    raw = pd.read_csv(DATA / "train_test.csv")
    rows = []
    for name, train, test in windows(raw):
        block = test[["load_id","posted_rate"]].assign(fold=name)
        print(name, flush=True)
        for key, spec in SPECS.items():
            model = TrendRate(**spec).fit(train)
            block[key] = model.predict(test.drop(columns="posted_rate"))
            err = block[key] - block.posted_rate
            print(key, "MAE %.2f  bias %+.2f  under %.1f%%" %
                  (err.abs().mean(), err.mean(), 100*err.lt(0).mean()), flush=True)
        rows.append(block)
    OUT.mkdir(exist_ok=True)
    pd.concat(rows).to_csv(OUT / "challengers.csv",index=False)


if __name__ == "__main__":
    main()
