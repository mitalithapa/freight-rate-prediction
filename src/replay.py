"""Replay both original specifications on the same later windows as the challengers."""
import json
import pandas as pd

from .audit import DATA
from .city_checks import groups
from .pipeline import RateModel

ROOT = DATA.parent
OUT = ROOT / "outputs"


def windows(frame):
    month = pd.to_datetime(frame.date).dt.month
    for first in (5, 7, 9, 6, 8):
        yield f"M{first}", frame[month < first], frame[month.between(first, first + 1)]
    for i, cities in enumerate(groups(frame[month < 7]), start=1):
        flag = frame.pickup.isin(cities) | frame.delivery.isin(cities)
        yield f"C{i}", frame[(month < 7) & ~flag], frame[month.between(7, 8) & flag]


def replay(raw, config):
    blocks = []
    for label, train, test in windows(raw):
        print("Replaying", label, flush=True)
        if train.date.max() >= test.date.min():
            raise ValueError("Invalid time ordering")
        block = test[["load_id","date","posted_rate","distance","equipment"]].copy()
        block["fold"] = label
        for task in ("standard", "chart"):
            block[task] = RateModel(task, config[task]).fit(train).predict(test)
        prices = (train.posted_rate / train.distance).groupby(train.equipment).median()
        block["baseline"] = test.distance * test.equipment.map(prices)
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def main():
    raw = pd.read_csv(DATA / "train_test.csv")
    config = json.loads((ROOT / "selection.json").read_text())
    OUT.mkdir(exist_ok=True)
    replay(raw, config).to_csv(OUT / "original_replay.csv", index=False)


if __name__ == "__main__":
    main()
