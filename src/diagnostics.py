"""Report figures and aggregate model checks, using local files only."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from .train import OUT, ROOT, DATA

INK, SEA, RUST = "#183549", "#00786F", "#A54125"


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.6, color="#E0E7E9")


def main():
    docs = ROOT / "docs"
    df = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    df["rpm"] = df.posted_rate / df.distance
    series = df.groupby(df.date.dt.month).apply(
        lambda g: g.rpm.rank().corr(g.quote_signal.rank()), include_groups=False)
    fig, ax = plt.subplots(figsize=(8.6, 2.45))
    style(ax)
    ax.bar(series.index, series.values, width=.66,
           color=[SEA if v > 0 else RUST for v in series])
    for i, r in series.items():
        ax.text(i, r + (.13 if r > 0 else -.13), f"{r:+.2f}", ha="center",
                va="center", fontsize=10, color=INK)
    ax.set_xticks(series.index, "Jan Feb Mar Apr May Jun Jul Aug Sep Oct".split())
    ax.axhline(0,color=INK,lw=.8)
    ax.set_ylim(-1.25, 1.25)
    ax.set_yticks([-1,0,1])
    fig.tight_layout(pad=.5)
    fig.savefig(docs / "quote.png", dpi=200)
    plt.close(fig)

    h = pd.read_csv(OUT / "holdout.csv")
    h["band"] = pd.cut(h.distance, [0,500,1500,np.inf],
                       labels=["Up to 500 mi","Over 500 to 1,500 mi","Over 1,500 mi"])
    fig, ax = plt.subplots(figsize=(8.6, 3.05))
    style(ax)
    x = np.arange(3)
    for k, (name, label, color) in enumerate([("standard","Original blend","#7C93A3"),
            ("chart","Six-input blend","#C7733C"),("revised","Revised model",SEA)]):
        mae = (h.posted_rate - h[name]).abs().groupby(h.band, observed=True).mean()
        pos = x + (k-1)*.255
        ax.bar(pos, mae, width=.23, color=color, label=label)
        for i, a in zip(pos, mae):
            ax.text(i, a+9, f"${a:,.0f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x,h.band.cat.categories)
    ax.set_ylim(0,ax.get_ylim()[1]*1.21)
    ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,1.17),frameon=False)
    ax.yaxis.set_major_formatter("${x:,.0f}")
    fig.tight_layout(pad=.5)
    fig.savefig(docs / "distance.png", dpi=200)
    plt.close(fig)

    predictions = pd.read_csv(OUT / "validation_predictions.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    assert predictions.load_id.equals(template.load_id)
    dec = pd.read_csv(OUT / "december_predictions.csv")
    reference = pd.read_csv(DATA / "december_chart_inputs.csv")
    pd.testing.assert_frame_equal(dec.iloc[:, :-1], reference.iloc[:, :-1])
    print("Verified template order and unchanged fixed fields.")
    print("Underpriced fraction", (h.revised < h.posted_rate).mean())
    print("Absolute error share over 1,500 miles", (h.revised-h.posted_rate).abs()[h.distance>1500].sum()
          / (h.revised-h.posted_rate).abs().sum())
    print("Rates",df.groupby(df.date.dt.month)[["market_index","rpm"]].median().round(3))


if __name__ == "__main__":
    main()
