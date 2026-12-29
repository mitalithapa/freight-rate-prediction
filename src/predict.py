"""Use locally fitted models to create the two CSVs. Run the provided scorer next."""

import joblib
import numpy as np
import pandas as pd

from .audit import DATA, check_ids
from .train import MODELS, OUT


def main():
    validation = pd.read_csv(DATA / "validation.csv")
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    check_ids(validation, template)
    december = pd.read_csv(DATA / "december_chart_inputs.csv")
    # Load only artifacts trained locally with src.train.
    submission = joblib.load(MODELS / "submission.joblib")
    small = joblib.load(MODELS / "chart.joblib")
    by_id = pd.Series(submission.predict(validation), index=validation.load_id)
    template["predicted_rate"] = template.load_id.map(by_id)
    december["predicted_rate"] = small.predict(december.drop(columns=["predicted_rate"]))
    OUT.mkdir(exist_ok=True)
    for name, frame in [("validation", template), ("december", december)]:
        if not np.isfinite(frame.predicted_rate).all() or (frame.predicted_rate.round(2) <= 0).any():
            raise ValueError("Invalid or missing price")
        frame.to_csv(OUT / f"{name}_predictions.csv", index=False, float_format="%.2f")
        print(name, frame.predicted_rate.describe().round(2))


if __name__ == "__main__":
    main()
