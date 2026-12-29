"""Read-only checks for the freight inputs. Run with python -m src.audit."""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def coverage(reference, future):
    """Count rows whose directed city pair or either endpoint is new."""
    cities = set(reference.pickup) | set(reference.delivery)
    pairs = ["pickup", "delivery"]
    known = pd.MultiIndex.from_frame(reference[pairs])
    routes = pd.MultiIndex.from_frame(future[pairs])
    new_city = ~future.pickup.isin(cities) | ~future.delivery.isin(cities)
    return {
        "new_routes_rows": int((~routes.isin(known)).sum()),
        "new_city_rows": int(new_city.sum()),
        "new_cities": len((set(future.pickup) | set(future.delivery)) - cities),
    }


def check_ids(future, template):
    for frame in (future, template):
        if frame.load_id.isna().any() or not frame.load_id.is_unique:
            raise ValueError("Missing or duplicate load_id")
    if set(future.load_id) != set(template.load_id):
        raise ValueError("Template and validation IDs differ")


def rank_corr(a, b):
    return a.rank().corr(b.rank())


def main():
    train = pd.read_csv(DATA / "train_test.csv")
    future = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    december = pd.read_csv(DATA / "december_chart_inputs.csv")
    check_ids(future, template)
    if len(future) != 12000 or len(train) != 48000:
        raise ValueError("Unexpected number of loads")
    dates = pd.date_range("2025-12-01", periods=31).strftime("%Y-%m-%d")
    if sorted(december.date) != list(dates):
        raise ValueError("Invalid December dates")
    if train.date.max() >= future.date.min():
        raise ValueError("Development and prediction periods overlap")
    for name, frame in (("Development", train), ("Prediction", future)):
        print(name, len(frame), frame.date.min(), frame.date.max())
        print("Missing weights", frame.weight.isna().sum(),
              "negative weights", frame.weight.lt(0).sum(),
              "missing market index", frame.market_index.isna().sum())
        print("Distinct routes", frame.groupby(["pickup", "delivery"]).ngroups)
        print("Month    Spearman(quote, miles)  Spearman(quote, dollars/mile)")
        for month, group in frame.groupby(frame.date.str[:7]):
            q = group.quote_signal
            rate = "withheld"
            if "posted_rate" in group:
                rate = f"{rank_corr(q, group.posted_rate / group.distance):+.3f}"
            print(f"{month}  {rank_corr(q, group.distance):+.3f}                  {rate}")
    early = train.date < "2025-09-01"
    print("September and October", coverage(train[early], train[~early]))
    print("November and December", coverage(train, future))


if __name__ == "__main__":
    main()
