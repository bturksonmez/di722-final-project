"""
baseline_model.py
-----------------
Baseline method for the DI 722 final project.

Task: predict the number of M >= 3 earthquakes in each H3 cell for the test
month (May 2026), using the AFAD earthquake catalogue of Turkiye.

Baseline definition: for every active H3 cell, the predicted count for the
test month equals that cell's long run mean monthly count over the training
period. This is the simplest possible spatio temporal estimator. It has no
temporal awareness and no neighbour information, so it serves as the point of
reference that the advanced model must beat.

Usage:
    python baseline_model.py <path_to_afad_catalog.csv>
"""

import sys
import numpy as np
import pandas as pd
import h3

RES = 5                      # H3 resolution (~8.5 km cells)
TRAIN_END = pd.Period("2026-04", "M")
TEST = pd.Period("2026-05", "M")
MIN_HIST_EVENTS = 5          # a cell is "active" if it has >= 5 training events


def load_catalog(path):
    """Load and clean the AFAD export."""
    df = pd.read_csv(path, encoding="utf-8")
    df.columns = [c.replace("\ufeff", "") for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M:%S")
    df["Type"] = df["Type"].str.upper()          # normalise ML / Ml, MW / Mw
    df = df[df["Magnitude"] >= 3.0]
    df = df[df["Date"] >= "2007-01-01"]           # completeness cutoff
    df["cell"] = [h3.latlng_to_cell(la, lo, RES)
                  for la, lo in zip(df["Latitude"], df["Longitude"])]
    df["ym"] = df["Date"].dt.to_period("M")
    return df


def build_panel(df):
    """Build the monthly count panel over active cells."""
    hist = df[df["ym"] <= TRAIN_END]
    counts = hist.groupby("cell").size()
    active = counts[counts >= MIN_HIST_EVENTS].index
    months = pd.period_range("2007-01", "2026-05", freq="M")
    obs = (df[df["cell"].isin(active)]
           .groupby(["cell", "ym"]).size().rename("count").reset_index())
    grid = pd.MultiIndex.from_product([active, months],
                                      names=["cell", "ym"]).to_frame(index=False)
    panel = grid.merge(obs, on=["cell", "ym"], how="left").fillna({"count": 0})
    panel["count"] = panel["count"].astype(int)
    return panel.sort_values(["cell", "ym"]).reset_index(drop=True), active


def main(path):
    df = load_catalog(path)
    panel, active = build_panel(df)
    print("active cells:", len(active))

    train = panel[panel["ym"] <= TRAIN_END]
    test = panel[panel["ym"] == TEST].copy()

    # baseline: long run mean monthly count per cell
    rate = train.groupby("cell")["count"].mean()
    test["pred_base"] = test["cell"].map(rate).fillna(train["count"].mean())

    y = test["count"].values
    p = test["pred_base"].values
    mae = np.mean(np.abs(y - p))
    rmse = np.sqrt(np.mean((y - p) ** 2))
    print("test month:", TEST, "| active cells:", len(test),
          "| real events:", int(y.sum()))
    print("baseline MAE :", round(mae, 4))
    print("baseline RMSE:", round(rmse, 4))

    # canonical column names: real, baseline
    out = test.rename(columns={"count": "real", "pred_base": "baseline"})
    out.to_csv("baseline_predictions.csv", index=False)
    print("saved baseline_predictions.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "afad_catalog.csv")
