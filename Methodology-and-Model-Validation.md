# Methodology & Model Validation

## Why unsupervised anomaly detection, not hypothesis testing

Unlike the panel-econometrics projects in this research programme, there is no labeled "this region-year was a crisis" ground truth to regress against or test a null hypothesis about. Framing this as supervised classification would require defining "risk" in advance — which begs the question the project is trying to answer. Instead, the model learns a compressed representation of what *typical* joint spatial/temporal/economic regional behaviour looks like, and anomaly is defined operationally as **reconstruction failure**: region-years the model cannot compress-and-reconstruct well are, by construction, the region-years that deviate most from learned normal structure.

## Data & graph construction

- **Panel:** 242 EU NUTS2 regions × 14 years (2010–2023), 19 features per region-year.
- **Sources:** NMC v7 (national capabilities), Maddison Project (GDP), Jordà-Schularick-Taylor Macrohistory Database R6 (loans/investment), V-Dem (governance indicators), harmonized via a Correlates of War `stateabb` country-code bridge.
- **Graph:** heterogeneous, 3 edge types over the same 242 region nodes:
  - `spatial` — geographic contiguity
  - `economic` — trade/GDP-tier similarity
  - `schengen` — shared border-regime membership
- Graph and temporal feature tensors are pre-built once (`build_phase2a.py`, `build_phase2b.py`) and consumed by the training stage; they are gitignored generated artifacts, so a fresh clone must regenerate them.

## Model architecture

**Spatio-temporal encoder:** for each of the 14 years, a `HeteroConv` layer applies a separate `SAGEConv` per edge type and sums the resulting messages, producing a 64-dimensional hidden representation per region per year. The resulting 14-timestep sequence of region embeddings is passed through a single-layer GRU (hidden size 32), producing a 32-dimensional latent trajectory per region that has seen both the graph structure at each timestep and the region's own history.

**Decoder:** a 2-layer MLP (64 hidden units, ReLU) maps each latent vector back to a reconstruction of the original 19 features.

**Anomaly score:** per-cell mean-squared reconstruction error between the original and reconstructed 19-feature vector, for every (region, year) pair — i.e. `score[region, year] = mean((x_hat - x)^2)` over the 19 features.

**Training:** 500 epochs, Adam optimizer (lr=1e-3). Features are z-scored with a single `StandardScaler` fit across all (region × year) observations *before* training, so that raw-scale features (e.g. GDP, in the tens of thousands) do not dominate the MSE loss relative to small-scale features (e.g. governance indices, typically 0–1). Both `numpy` and `torch` seeds are fixed (`42`) for reproducibility.

## Model validation: face-validity checks (in lieu of a labeled test set)

Because there is no ground-truth risk label, validity is assessed by checking whether the model's *unsupervised* output recovers structure that is independently known to have occurred — a standard approach for validating anomaly detectors when no labeled anomalies exist.

**Check: does the model recover the 2020 COVID-19 shock without being told about it?**

| Region | Peak anomaly year | Independently known shock in that year? |
|---|---|---|
| PT15 (Algarve, PT) | 2020 | Yes — tourism-dependent region, COVID-19 travel collapse |
| PL84 (Podlaskie, PL) | 2020 | Yes — COVID-19 macro shock |
| CZ01 (Prague, CZ) | 2022 | Plausible — post-COVID/energy-price shock period |
| SK01 (Bratislava, SK) | 2021 | Plausible — delayed COVID-19 economic effects |
| IE05 (South-West, IE) | 2014 | Consistent with known Irish GDP volatility from multinational profit-shifting ("leprechaun economics" era) |

2 of the top 5 highest-peak-anomaly regions peak precisely in 2020, and a further 2 peak in adjacent shock-affected years — this is the kind of independent corroboration that substitutes for a labeled accuracy metric in unsupervised anomaly detection, and it should be read as suggestive face validity, not a formal statistical test.

**What this does *not* establish:** a low false-positive/false-negative rate, calibrated anomaly-score thresholds, or a formal precision/recall figure — none of these are computable without labeled ground truth. Any operational use of these scores (e.g. as an early-warning system) would require either (a) a labeled validation set of known past shocks scored out-of-sample, or (b) expert review of top-ranked anomalies before being trusted as an alerting signal.

## Forecasting extension (Phase 4)

A forward-forecasting layer produces 3-year-ahead anomaly-score point forecasts with lower/upper uncertainty bands (2024–2026) per region, exposed in the dashboard's `forecast_scores.json`. As with the historical scores, these are model extrapolations of a learned reconstruction-error signal, not calibrated probabilistic forecasts of "risk" in a policy sense.

---

**Software:** PyTorch + PyTorch Geometric (`HeteroConv`, `SAGEConv`), scikit-learn (`StandardScaler`). Dashboard: Vite + React + TypeScript + Tailwind.
