"""Produce shareable aggregate results without committing load-level output."""

from math import ceil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .benchmark import OUT, SPECS
from .models import SEED

DOCS = OUT.parents[1] / "docs"
NAMES = {"HistGB": "Histogram boosting", "Median": "Equipment median", "Forest": "Random forest",
         "Ridge": "Ridge", "Huber": "Huber", "CatBoost": "CatBoost",
         "LightGBM": "LightGBM", "XGBoost": "XGBoost"}


def predictions(row):
    path = OUT / f"{row.family}_{row.target}_{row.variant}.csv"
    data = pd.read_csv(path, parse_dates=["date"])
    data = data[data.split != "Cities"].set_index("load_id").sort_index()
    data["error"] = (data.prediction - data.posted_rate).abs()
    return data


def paired_gap(first, second):
    # Keep the same loads in both models and resample weeks within each fold.
    pd.testing.assert_frame_equal(first[["date", "posted_rate", "split"]],
                                  second[["date", "posted_rate", "split"]])
    rng = np.random.default_rng(SEED)
    difference = first.error - second.error
    totals = np.zeros(5000)
    counts = np.zeros(5000)
    for _, frame in first.groupby("split"):
        week = (frame.date - frame.date.min()).dt.days // 7
        blocks = difference.loc[frame.index].groupby(week).agg(["sum", "size"])
        idx = rng.integers(len(blocks), size=(len(totals), len(blocks)))
        totals += blocks["sum"].to_numpy()[idx].sum(axis=1)
        counts += blocks["size"].to_numpy()[idx].sum(axis=1)
    low, high = np.quantile(totals / counts, [.025, .975])
    return difference.mean(), low, high


def plot(best, leader):
    blue, teal, ink = "#2855A1", "#007567", "#122B43"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), dpi=160)
    fig.subplots_adjust(left=.212, right=.97, top=.72, bottom=.17, wspace=.14)
    fig.text(.04,.91,"Freight price errors by model",color=ink,fontsize=19,weight="bold")
    fig.text(.04,.844,"Mean absolute error in dollars per shipment. Shorter bars indicate smaller errors.",
             color="#44596B", fontsize=11)
    labels = [NAMES[f] for f in best.family]
    for i, (ax, col, title) in enumerate(zip(axes, ["mae", "Cities"],
            ["May–August  ·  19,367 loads", "Withheld cities  ·  1,465 loads"])):
        ax.set_title(title, loc="left", pad=12, fontsize=11, color=ink, weight="bold")
        values = best[col].to_numpy()
        for j, (name, val) in enumerate(zip(best.family, values)):
            color = teal if name == leader.family else blue if name != "Median" else "#95A6B4"
            ax.barh(j, val, height=.47, color=color)
            ax.text(val+5, j, f"${val:.2f}", va="center", color=ink, fontsize=9.5)
        ax.set_yticks(range(len(labels)), labels if i == 0 else [""] * len(labels))
        ax.invert_yaxis()
        ax.set_xlim(0, 405)
        ax.set_xticks([0,100,200,300], ["$0","$100","$200","$300"])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor=ink)
        ax.grid(axis="x", color="#E0E7EC")
        ax.set_axisbelow(True)
    fig.text(.04,.046,f"Teal highlights {leader.family}. Each row uses the same target in both comparisons. "
             "The city test is scored separately.", fontsize=9.5, color="#44596B")
    fig.savefig(DOCS / "benchmark.png")
    plt.close(fig)


def main():
    table = pd.read_csv(OUT / "summary.csv").sort_values("mae")
    main_rows = table[table.variant == "standard"]
    if set(zip(main_rows.family, main_rows.target)) != set(SPECS):
        raise ValueError("Run the full benchmark first")
    contenders = main_rows[main_rows.mae <= main_rows.mae.min()*1.01]
    leader = contenders.sort_values(["Cities", "rmse"]).iloc[0]
    best = main_rows.drop_duplicates("family").copy()
    if best[best.family == leader.family].iloc[0].target != leader.target:
        best = pd.concat([best[best.family != leader.family], leader.to_frame().T]).sort_values("mae")
    runner = best[best.family != leader.family].iloc[0]
    p = predictions(leader)
    q = predictions(runner)
    gap, lo, hi = paired_gap(p, q)
    base = main_rows[main_rows.family == "Median"].iloc[0]
    tail = p.error.nlargest(ceil(.01 * len(p)))
    plot(best, leader)
    lines = [
        "# Freight price benchmark",
        "",
        f"**Advance {leader.family} to the final historical check "
        f"({'dollars per mile' if leader.target=='rpm' else 'total dollars'}).** "
        f"MAE was ${leader.mae:.2f} per shipment, {1-leader.mae/base.mae:.1%} below the "
        f"equipment median baseline. Median absolute error was ${leader.median_ae:.2f}.",
        "",
        "![Mean absolute errors across models](benchmark.png)", "",
        "## Why this model", "",
        f"{runner.family} had the lowest standard pooled MAE at ${runner.mae:.2f}. "
        f"{leader.family} was within the prespecified 1% margin and reduced error "
        f"by ${runner.Cities-leader.Cities:.2f} on the withheld cities. "
        "The weekly interval below crosses zero, so the pooled scores alone cannot resolve the choice. "
        "The city tests matter because 1,447 of the 12,000 final shipments involve a new city.",
        "",
        "For all seven fitted model families, predicting dollars per mile and multiplying by mileage "
        "outperformed predicting the total directly on pooled MAE. Ridge had the lowest pooled RMSE. "
        "Histogram boosting had the lowest first-group city MAE among the standard models. "
        "The assessment does not disclose the final metric.", "",
        "## Evaluation design", "",
        "All candidates used the same rows. They trained on January–April and predicted May–June "
        "(9,696 loads), then trained on January–June and predicted July–August (9,671). "
        "The pooled score gives equal weight to each of the 19,367 validation shipments. "
        "The benchmark excluded September through December.",
        "",
        "The geography test removed every January–June shipment involving Bakersfield, Indianapolis, "
        "Montgomery or Phoenix from training. It scored only the 1,465 July–August loads involving "
        "these cities. These loads also appear in the ordinary second window. "
        "The geography score stays separate. One city sample cannot represent every new market.",
        "",
        "Rank by pooled MAE. Within 1% of the lowest MAE, prefer the lower withheld-city MAE, then "
        "lower pooled RMSE. The chart shows one target per family. RPM means dollars per mile "
        "multiplied by distance. All error columns are in dollars per load. Negative bias means underpricing.",
        "",
        "## All standard configurations", "",
        "| Model | Target | Pooled MAE | May–Jun | Jul–Aug | New cities | RMSE | Bias | R² |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in main_rows.iterrows():
        lines.append(f"| {NAMES[row.family]} | {row.target.upper()} | {row.mae:.2f} | "
                     f"{row['May-Jun']:.2f} | {row['Jul-Aug']:.2f} | {row.Cities:.2f} | "
                     f"{row.rmse:.2f} | {row.bias:+.2f} | {row.r2:.3f} |")
    lines.extend(["", "## How stable is the ranking?", "",
        f"The paired MAE difference ({leader.family} minus {runner.family}) was {gap:+.2f} dollars. "
        f"The approximate 95% interval was [{lo:+.2f}, {hi:+.2f}] dollars using 5,000 paired "
        "resamples of seven-day blocks within each window, including the shorter last block. "
        "This estimates variation across observed weeks with the fitted models fixed. "
        "It cannot measure changes in future market conditions.",
        "",
        f"For {leader.family}, the worst {len(tail)} errors (about 1% of shipments) made up "
        f"{tail.sum()/p.error.sum():.1%} of absolute error and "
        f"{(tail**2).sum()/(p.error**2).sum():.1%} of squared error. All were retained.",
        "", "### Monthly MAE for the recommended model", "",
        "| Month | Loads | MAE |", "|---|---:|---:|"])
    for month, group in p.groupby(p.date.dt.month):
        lines.append(f"| {group.date.iloc[0]:%B} | {len(group):,} | ${group.error.mean():.2f} |")
    lines += ["", "## Feature checks", "",
              "Retain the market index and exclude the quote signal for the primary CatBoost model. "
              "The quote helped in May–June and cost more in July–August. Market information was "
              "especially valuable in the first window. The six-field chart is a separate prediction "
              "problem. Huber achieved the lowest MAE on those limited inputs among the three checked.", "",
              "These checks are separate from the standard model ranking. The quote variant adds "
              "the unstable quote signal. The no_market variant removes market data. The chart "
              "variant uses only the six December inputs and features derived from them. "
              "These are historical evaluations, not measurements of December accuracy.", "",
              "| Model | Target | Features | MAE | May–Jun | Jul–Aug | New cities |",
              "|---|---|---|---:|---:|---:|---:|"]
    for _, row in table[table.variant != "standard"].sort_values(["family","variant"]).iterrows():
        lines.append(f"| {row.family} | {row.target.upper()} | {row.variant} | {row.mae:.2f} | "
                     f"{row['May-Jun']:.2f} | {row['Jul-Aug']:.2f} | {row.Cities:.2f} |")
    checks = sorted(OUT.glob("cities_*.csv"))
    if checks:
        scans = pd.concat(pd.read_csv(f) for f in checks)
        pivot = scans.pivot(index=["group", "cities", "n"], columns="family", values="mae")
        lines += ["", "## Additional city checks", "",
                  "Each column uses the rate-per-mile target. Group 1 repeats the original "
                  "geography test. The other three groups check sensitivity to the choice of cities. "
                  "City lists are disjoint, but shipments can touch cities in two groups. "
                  "These diagnostics do not change the selection rule.", "",
                  "| Group | Cities | Loads | " + " | ".join(pivot.columns) + " |",
                  "|---|---|---:|" + "---:|" * len(pivot.columns)]
        for (index, cities, n), values in pivot.iterrows():
            lines.append(f"| {index} | {cities} | {n:,} | " +
                         " | ".join(f"{v:.2f}" for v in values) + " |")
    lines += ["", "## Reproduction notes", "",
              "The models use fixed settings with no hyperparameter search. Boosting uses 300 rounds "
              "and absolute error. Linear models use standardized numerical variables, one-hot categories "
              "and equipment-specific slopes. Rate models use mileage weights, except for the simple "
              "equipment median. Training medians fill missing numeric values. IDs are used only for alignment. "
              "See [model definitions](../src/models.py) and [run instructions](../README.md). "
              "Spotter scores the unseen submissions independently."]
    (DOCS / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
