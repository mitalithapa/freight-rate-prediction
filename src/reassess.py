"""Summarize rolling-origin errors without counting overlapping windows twice."""
import pandas as pd
import numpy as np
from .replay import OUT, ROOT
from .challengers import SPECS
from .benchmark import score

PRIMARY = ["M5", "M7", "M9"]
CITY = ["C1","C2","C3","C4"]
CHECKS = ["M6","M8"]


def stat(data, name):
    actual, estimated = data.posted_rate, data[name]
    return dict(n=len(actual), **score(actual, estimated),
                under_pct=100*(estimated < actual).mean(),
                low=int((estimated < actual).sum()),
                median_error=(estimated - actual).median())


def combine():
    old = pd.read_csv(OUT / "original_replay.csv")
    trial = pd.read_csv(OUT / "challengers.csv")
    df = old.merge(trial, on=["fold", "load_id", "posted_rate"], validate="one_to_one")
    if len(df) != len(old) or len(df) != len(trial) or df.isna().any().any():
        raise ValueError("Incomplete fold coverage")
    for first in ["chart", "standard"]:
        df[f"half_{first}"] = (df[first]+df.robust)/2
    return df


def main():
    df = combine()
    timed = df[df.fold.isin(PRIMARY)]
    if timed.load_id.duplicated().any() or len(timed) != 28890:
        raise ValueError("Primary windows must include every May–October row exactly once")
    rows = []
    for name in ["baseline", "standard", "chart", *SPECS, "half_chart", "half_standard"]:
        for fold, chunk in [("pooled", timed), *df.groupby("fold")]:
            rows.append(dict(model=name, fold=fold, **stat(chunk, name)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "comparison.csv",index=False)
    summary = result.pivot(index="model",columns="fold",values="mae")
    summary["city_mean"] = summary[CITY].mean(axis=1)
    summary["worst_window"] = summary[PRIMARY].max(axis=1)
    summary = summary.join(result[result.fold == "pooled"].set_index("model")[
        ["bias","under_pct","rmse","median_ae","r2"]]).sort_values("pooled")
    print(summary.round(2).to_string())
    eligible = summary[summary.pooled <= summary.pooled.min()*1.01]
    leader = eligible.sort_values(["city_mean","rmse"]).index[0]
    print("Within 1% then mean city MAE:",leader)
    print(result[result.fold == "M9"].sort_values("mae").round(3).to_string(index=False))
    print("Monthly errors")
    print(timed.groupby(timed.date.str[:7]).apply(
        lambda g:pd.Series(stat(g,leader)),include_groups=False).round(3))
    summary.to_csv(OUT / "ranking.csv")
    (ROOT / "docs" / "rolling_results.md").write_text(
        "# Rolling model comparison\n\n"
        "Dollar MAE by first test month. M5 is May and June, M7 is July and August, "
        "and M9 is September and October. Only those windows contribute to pooled MAE. "
        "M6 and M8 are overlapping sensitivity checks. City MAE averages four separate "
        "groups withheld from January through June training and tested in July and August. "
        "The review used previously inspected months. Scores are retrospective.\n\n"
        "| Model | M5 | M7 | M9 | Pooled | M6 | M8 | City MAE | Priced low |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"+
        "".join(f"| {n} | {r.M5:.2f} | {r.M7:.2f} | {r.M9:.2f} | {r.pooled:.2f} | "
                f"{r.M6:.2f} | {r.M8:.2f} | {r.city_mean:.2f} | {r.under_pct:.1f}% |\n"
                for n, r in summary.iterrows())+
        "\nThe initial 75% CatBoost blend is standard. The six-input December model is chart. "
        "The revised rate regressions use mileage weights, shipment features and city indicators. "
        "Index_only omits elapsed days and the quarter-end term. Linear_trend adds elapsed days. "
        "Robust adds a quarter-end ramp. Moderate and wide increase the Huber cutoff from $0.035 "
        "to $0.10 or $0.25 per mile. Coordinates adds endpoint geography to robust, while no_index "
        "removes market information. Half blends average robust with the indicated initial model. "
        "Baseline uses the equipment-specific median price per mile.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
