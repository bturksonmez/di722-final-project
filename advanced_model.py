"""
advanced_model.py
-----------------
Advanced method for the DI 722 final project.

Task: predict the number of M >= 3 earthquakes in each H3 cell for the test
month (May 2026), using the AFAD earthquake catalogue of Turkiye.

Advanced method: a Poisson gradient boosting regressor trained on a monthly
H3 cell panel. For every cell and month the model receives engineered features
that the baseline ignores, namely recent counts in the same cell (lags and
rolling sums), the count in the same month one year earlier, the cell's running
mean, the calendar month, and the recent activity of the first ring of H3
neighbour cells. Through these spatio temporal features the model can react to
the clustering of seismicity in space and time, which the static baseline rate
cannot capture.

Usage:
    python advanced_model.py <path_to_afad_catalog.csv>
"""

import sys
import numpy as np
import pandas as pd
import h3
from sklearn.ensemble import HistGradientBoostingRegressor

RES = 5
TRAIN_END = pd.Period("2026-04", "M")
TEST = pd.Period("2026-05", "M")
MIN_HIST_EVENTS = 5
FEATURES = ["lag1", "lag2", "lag3", "roll3", "roll12", "lag12",
            "cum_mean", "moy", "nb_lag1", "nb_roll3"]


def load_catalog(path):
    df = pd.read_csv(path, encoding="utf-8")
    df.columns = [c.replace("\ufeff", "") for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M:%S")
    df["Type"] = df["Type"].str.upper()
    df = df[df["Magnitude"] >= 3.0]
    df = df[df["Date"] >= "2007-01-01"]
    df["cell"] = [h3.latlng_to_cell(la, lo, RES)
                  for la, lo in zip(df["Latitude"], df["Longitude"])]
    df["ym"] = df["Date"].dt.to_period("M")
    return df


def build_features(df):
    hist = df[df["ym"] <= TRAIN_END]
    counts = hist.groupby("cell").size()
    active = set(counts[counts >= MIN_HIST_EVENTS].index)
    months = pd.period_range("2007-01", "2026-05", freq="M")
    obs = (df[df["cell"].isin(active)]
           .groupby(["cell", "ym"]).size().rename("count").reset_index())
    grid = pd.MultiIndex.from_product([sorted(active), months],
                                      names=["cell", "ym"]).to_frame(index=False)
    panel = grid.merge(obs, on=["cell", "ym"], how="left").fillna({"count": 0})
    panel["count"] = panel["count"].astype(int)
    panel = panel.sort_values(["cell", "ym"]).reset_index(drop=True)

    g = panel.groupby("cell")["count"]
    panel["lag1"] = g.shift(1)
    panel["lag2"] = g.shift(2)
    panel["lag3"] = g.shift(3)
    panel["roll3"] = g.shift(1).rolling(3).mean().reset_index(0, drop=True)
    panel["roll12"] = g.shift(1).rolling(12).sum().reset_index(0, drop=True)
    panel["lag12"] = g.shift(12)
    panel["cum_mean"] = g.transform(lambda s: s.shift(1).expanding().mean())
    panel["moy"] = panel["ym"].dt.month

    # first ring H3 neighbour activity
    neighbours = {c: [x for x in h3.grid_disk(c, 1) if x != c and x in active]
                  for c in active}
    mcount = {(r.cell, r.ym): r.count for r in panel.itertuples()}

    def nb(cell, ym, lag):
        prev = ym - lag
        return sum(mcount.get((n, prev), 0) for n in neighbours[cell])

    panel["nb_lag1"] = [nb(c, y, 1) for c, y in zip(panel.cell, panel.ym)]
    panel["nb_roll3"] = [(nb(c, y, 1) + nb(c, y, 2) + nb(c, y, 3)) / 3
                         for c, y in zip(panel.cell, panel.ym)]
    return panel


def main(path):
    df = load_catalog(path)
    panel = build_features(df)
    data = panel.dropna(subset=FEATURES).copy()
    train = data[data["ym"] <= TRAIN_END]
    test = data[data["ym"] == TEST].copy()

    model = HistGradientBoostingRegressor(
        loss="poisson", max_depth=4, learning_rate=0.05, max_iter=400,
        min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    model.fit(train[FEATURES], train["count"])
    test["pred_adv"] = np.clip(model.predict(test[FEATURES]), 0, None)

    # baseline recomputed here for a like for like comparison
    rate = train.groupby("cell")["count"].mean()
    test["pred_base"] = test["cell"].map(rate).fillna(train["count"].mean())

    y = test["count"].values
    def mae(p): return np.mean(np.abs(y - p))
    def rmse(p): return np.sqrt(np.mean((y - p) ** 2))

    print("test month:", TEST, "| active cells:", len(test),
          "| real events:", int(y.sum()))
    print("baseline  MAE %.4f  RMSE %.4f" % (mae(test.pred_base), rmse(test.pred_base)))
    print("advanced  MAE %.4f  RMSE %.4f" % (mae(test.pred_adv), rmse(test.pred_adv)))
    impr = 100 * (rmse(test.pred_base) - rmse(test.pred_adv)) / rmse(test.pred_base)
    print("RMSE improvement over baseline: %.1f%%" % impr)

    # canonical column names: real, baseline, advanced
    out = test.rename(columns={"count": "real",
                               "pred_base": "baseline",
                               "pred_adv": "advanced"})
    out["residual"] = out["advanced"] - out["real"]   # residual = advanced - real
    out.to_csv("advanced_predictions.csv", index=False)
    print("saved advanced_predictions.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "afad_catalog.csv")
