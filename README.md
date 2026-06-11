# Spatiotemporal Prediction of Earthquake Occurrence Rates over a Discrete Global Grid

**DI 722 Spatiotemporal Data Mining, 2025/2026 Spring. Final Project.**

This project predicts the number of earthquakes of magnitude three and above in each cell of the H3 hexagonal grid for a held out test month, using the national earthquake catalogue of Turkiye. A static **baseline** (per cell mean rate) is compared against an **advanced** Poisson gradient boosting model that adds temporal and neighbour structure. The objective is the estimation of seismicity rates, not the forecasting of individual events.

| Aspect | This project |
| :-- | :-- |
| Task category | Regression (count prediction) |
| Target | M ≥ 3 event count per H3 cell, May 2026 |
| Spatial unit | H3 hexagonal grid, resolution 5 |
| What it is | Estimating gridded seismicity rates |
| What it is not | Forecasting individual earthquakes |

## 1 Introduction and Motivation

Seismic hazard assessment turns the historical earthquake record into the design loads that govern structural engineering. The first step is to organise a raw stream of events into a consistent spatial and temporal structure from which occurrence rates can be read. The quantity predicted here, the count of M ≥ 3 events per cell per month, is the empirical basis of the seismicity rate that enters probabilistic seismic hazard analysis. Improving its estimation from history is a contribution to the front end of the hazard pipeline. The author is a civil and structural engineer, and the framing reflects that perspective. Reliable prediction of the time, place and size of a specific earthquake is not possible, so the work targets rates rather than events.

## 2 Data

The dataset is the AFAD national earthquake catalogue. It was chosen over the USGS global catalogue because the dense national network records the small events that distant stations miss, giving a far lower completeness magnitude and a usable test month.

**Table 2.1 Dataset summary**

| Property | Value |
| :-- | :-- |
| Source | AFAD national earthquake catalogue |
| Region | latitude 33.6 to 43.8, longitude 24.8 to 44.8 |
| Period | 1 January 2000 to 31 May 2026 |
| Events (M ≥ 3) | 46,687 |
| Magnitude range | 3.0 to 7.7 |
| Missing coordinates or magnitudes | none |
| Test month (May 2026) | 58 events |
| Training start | January 2007 (completeness) |

**Table 2.2 Catalogue comparison, same region and threshold**

| Catalogue | Network | Total M ≥ 3 events | May 2026 events |
| :-- | :-- | --: | --: |
| AFAD | national, dense | 46,687 | 58 |
| USGS | global, teleseismic | 6,479 | 5 |

**Table 2.3 Magnitude type composition (capitalisation normalised)**

| Type | Meaning | Count |
| :-- | :-- | --: |
| Md | duration magnitude | 21,437 |
| ML | local magnitude | 19,537 |
| Mw | moment magnitude | 5,712 |
| Mwp | moment, P wave | 1 |

The magnitude types are not perfectly comparable. They are kept as reported, since a count target requires a consistent selection rule rather than a homogeneous scale. The early years are thinner because the network was maturing, so training begins in 2007.

**Figure 1.** Historical M ≥ 3 seismicity aggregated to H3 resolution 5 cells. The active cells trace the East Anatolian Fault, the North Anatolian Fault and the Aegean province.

![Figure 1](fig1_seismicity.png)

**Figure 4.** Monthly seismicity rate. The early 2023 peak is the Kahramanmaras sequence; the dashed line marks the test month.

![Figure 4](fig4_timeseries.png)

## 3 Baseline Method

A baseline in data mining is a simple model that sets a minimal level of performance for the advanced method to surpass. The baseline here is the long run mean monthly count of each cell: every month receives that cell's training average, irrespective of recent activity. It captures the spatial fact that some cells are more active than others, but nothing more.

**Table 3.1 What each method can use**

| Capability | baseline | advanced |
| :-- | :--: | :--: |
| Per cell base rate | yes | yes |
| Reaction to recent activity | no | yes |
| Neighbour cell activity | no | yes |
| Calendar seasonality | no | yes |

## 4 Method

### 4.1 Discrete global grid

The H3 system partitions the Earth into a hierarchy of hexagonal cells. Hexagons are preferred over a latitude and longitude grid because they are near equal area across the region and every cell has six neighbours at equal distance, whereas square cells shrink towards the poles and have ambiguous corner neighbours. The grid serves as both the aggregation unit (events to per cell counts) and the neighbour graph (spatial context). The resolution was chosen on evidence.

**Table 4.1 Resolution sweep**

| Resolution | Cell width | Active cells | Max count in a test cell | Decision |
| :-- | :-- | --: | --: | :-- |
| 4 | about 23 km | 616 | 7 | coarse, robustness check |
| 5 | about 8.5 km | 3,164 | 6 | **chosen** |
| 6 | about 3 km | 11,044 | 4 | too sparse |

Modelling is restricted to the 1,331 cells that recorded at least five events during training, which removes the negligible cells whose counts are effectively always zero.

### 4.2 Features of the advanced method

**Table 4.2 Engineered features per cell and month**

| Feature | Description |
| :-- | :-- |
| lag1, lag2, lag3 | counts in the cell one, two and three months earlier |
| roll3 | mean of the previous three months |
| roll12 | sum of the previous twelve months |
| lag12 | count of the same month one year earlier |
| cum_mean | running mean of the cell up to that month |
| moy | calendar month, one to twelve |
| nb_lag1 | total count of neighbour cells in the previous month |
| nb_roll3 | mean count of neighbour cells over the previous three months |

### 4.3 Advanced model

A histogram gradient boosting regressor with a Poisson objective is fitted on the training panel and used to predict the test month. The Poisson objective suits non negative counts, and boosting captures non linear interactions among the lag and neighbour features. The baseline rate is recomputed on the same panel for a like for like comparison.

## 5 Literature Review

**Table 5.1 Reviewed papers**

| Ref | Authors, year | Venue | Contribution and relevance | Criterion met |
| :-- | :-- | :-- | :-- | :-- |
| [1] | Sahr, White, Kimerling, 2003 | Cartography and Geographic Information Science | Foundations of geodesic discrete global grids; justifies hexagonal equal area aggregation, hence H3 | several hundred citations (> 20) |
| [2] | Ogata, 1988 | Journal of the American Statistical Association | Earthquake occurrence as a self exciting point process (ETAS); grounds the lag and neighbour features | several thousand citations (> 20) |
| [3] | Zhan, Gao, Zhang, Li, Meng, 2024 | IEEE Transactions on Geoscience and Remote Sensing | Spatiotemporal grid model for next interval forecasting; modern analogue of the advanced method | published after 2020 |

The set satisfies the requirement of three papers, at least one after 2020 and at least one with more than twenty citations.

## 6 Results

On May 2026, which holds 52 events across the 1,331 active cells, the advanced method reduces the root mean square error by about nineteen percent.

**Table 6.1 Test month performance**

| Model | MAE | RMSE |
| :-- | --: | --: |
| baseline | 0.129 | 0.334 |
| advanced | 0.122 | 0.269 |
| improvement | 5 percent | 19 percent |

**Figure 5.** Real, baseline and advanced on a common scale. The baseline is a faint near uniform rate; the advanced field concentrates where the real events occur.

![Figure 5](fig5_real_baseline_advanced.png)

**Figure 6.** Error maps on a common scale. The baseline residual is noisier with more strong errors; the advanced residual is closer to zero. This is the nineteen percent gain shown spatially.

![Figure 6](fig6_residual_compare.png)

The gain is concentrated in the higher count cells, while both methods correctly place most cells near zero, which is why the mean absolute error gap is smaller. The single largest error in both methods is a cell that experienced a short burst of six events, an episode that no rate based method can anticipate. Figures 2 and 3 give the real versus advanced fields and the advanced residual in isolation.

![Figure 2](fig2_actual_vs_pred.png)

![Figure 3](fig3_residual.png)

## 7 Limitations and Future Work

**Table 7.1 Limitations and planned improvements**

| Limitation | Planned improvement |
| :-- | :-- |
| Completeness before 2007 is lower | estimate completeness magnitude through time |
| Magnitude types are mixed | homogenise where needed |
| Single test month | evaluate over a rolling test window |
| Bursts not predictable by rate models | add per cell b value and depth features |
| Literature review of three papers | add two further papers for the final stage |

## References

[1] K. Sahr, D. White, and A. J. Kimerling, "Geodesic Discrete Global Grid Systems," Cartography and Geographic Information Science, vol. 30, no. 2, pp. 121–134, 2003.

[2] Y. Ogata, "Statistical models for earthquake occurrences and residual analysis for point processes," Journal of the American Statistical Association, vol. 83, no. 401, pp. 9–27, 1988.

[3] C. Zhan, S. Gao, Y. Zhang, J. Li, and Q. Meng, "ETAS inspired spatiotemporal convolutional (STC) model for next day earthquake forecasting," IEEE Transactions on Geoscience and Remote Sensing, vol. 62, pp. 1–14, 2024.

## Repository Contents

`baseline_model.py` builds the monthly H3 panel and evaluates the mean rate baseline. `advanced_model.py` adds the lag and neighbour features and evaluates the Poisson gradient boosting model against the baseline. Both take the AFAD catalogue path as an argument and require `pandas`, `numpy`, `sklearn` and `h3`. The figures are produced from the same panel and predictions.
