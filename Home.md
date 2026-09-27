# EU GNN Risk Monitor

**A spatio-temporal graph neural network autoencoder for unsupervised anomaly detection across 242 EU NUTS2 regions, 2010–2023, with a 3-year forward risk forecast.**

Built on a harmonized regional panel (Correlates of War `stateabb` as the canonical country-code bridge), a heterogeneous region-to-region graph (spatial, economic, and Schengen-membership edges), and a GRU-based temporal decoder — visualized in an interactive React dashboard.

## Summary

This project frames regional economic/political risk monitoring as an **unsupervised anomaly detection problem** rather than a supervised prediction or classical hypothesis-testing task: there is no labeled "crisis" target to predict, so the model instead learns what *normal* regional dynamics look like and flags deviations from that learned norm. A heterogeneous graph over 242 NUTS2 regions — with `spatial` (geographic contiguity), `economic` (trade/GDP-tier similarity), and `schengen` (border-regime membership) edge types — is encoded via `HeteroConv` + `SAGEConv` per timestep, then passed through a GRU to produce a 32-dimensional temporal latent embedding per region-year. A feed-forward decoder reconstructs the original 19 features; the **mean-squared reconstruction error is the anomaly score**. High reconstruction error means the model, having learned typical regional/temporal/network structure, could not reconstruct that region-year — i.e. it was structurally unusual relative to its neighbours and its own trajectory.

See [Methodology & Model Validation](Methodology-and-Model-Validation) for the architecture, training procedure, and — since there is no ground-truth "risk" label to score accuracy against — the face-validity checks used to build confidence in the output.

## Key results (from `dashboard/public/data/risk_scores.json`, 242 regions × 14 years)

| Rank | Region | Peak anomaly score | Peak year |
|---|---|---|---|
| 1 | PT15 (Algarve, Portugal) | 0.207 | 2020 |
| 2 | SK01 (Bratislava, Slovakia) | 0.178 | 2021 |
| 3 | IE05 (South-West, Ireland) | 0.171 | 2014 |
| 4 | PL84 (Podlaskie, Poland) | 0.150 | 2020 |
| 5 | CZ01 (Prague, Czechia) | 0.128 | 2022 |

**Face validity:** 2 of the top 5 highest-anomaly region-years (PT15, PL84) peak in **2020**, the COVID-19 shock year, and CZ01 peaks in 2022 (post-COVID/energy-crisis period) — the model recovers known macro shocks without being told when they occurred, which is exactly the behaviour expected of a well-trained anomaly detector on this kind of panel.

A Phase 4 forecasting layer produces 3-year-forward anomaly-score forecasts (2024–2026) with lower/upper uncertainty bands per region, exposed in the dashboard.

## Figures

![Top 10 highest-anomaly NUTS2 regions](images/gnn_top10.png)
*Peak reconstruction-error anomaly score per region, 2010–2023 (generated from `risk_scores.json`).*

![Anomaly score trajectories for the 5 highest-peak regions](images/gnn_timeseries.png)
*Note the shared spike around the shaded 2020 COVID-19 shock window for PT15 and PL84.*

## Architecture

```mermaid
flowchart TD
    Sources["Source data: NMC v7, Maddison GDP, JST R6, V-Dem"] --> Panel["build_nuts2_panel.py — NUTS2 regional panel"]
    Panel --> P2a["build_phase2a.py"]
    P2a --> P2b["build_phase2b.py — graph + temporal tensors"]
    P2b --> Graph["Heterogeneous graph: spatial / economic / schengen edges"]
    Graph --> Encoder["SpatioTemporalEncoder: HeteroConv+SAGEConv per timestep -> GRU (latent_dim=32)"]
    Encoder --> Decoder["FeatureDecoder: MLP, latent -> 19 reconstructed features"]
    Decoder --> Score["Anomaly score = per-cell MSE reconstruction error"]
    Score --> Forecast["Phase 4: 3-year forward forecast with uncertainty bands"]
    Score --> Dashboard["dashboard/ — Vite + React + Tailwind"]
    Forecast --> Dashboard
```

## Model specification

| Component | Detail |
|---|---|
| Node features | 19 per region-year |
| Edge types | `spatial`, `economic`, `schengen` (heterogeneous graph) |
| Spatial encoder | `HeteroConv` with `SAGEConv` per edge type, sum aggregation |
| Temporal encoder | 1-layer GRU, hidden/latent dim 32 |
| Decoder | 2-layer MLP (64 hidden units) |
| Training | 500 epochs, Adam, lr=1e-3, per-feature `StandardScaler` normalization |
| Coverage | 242 NUTS2 regions × 14 years (2010–2023) |
| Reproducibility | `np.random.seed(42)`, `torch.manual_seed(42)` |

## Pages

- [Methodology & Model Validation](Methodology-and-Model-Validation)
