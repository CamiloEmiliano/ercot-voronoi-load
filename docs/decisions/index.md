# Architecture Decision Records (ADR) Registry

This directory maintains the immutable, chronological record of all high-consequence architectural decisions, design trade-offs, and invariants for the ERCOT Bayesian Demand Forecasting data science project.

---

## Filename & Formatting Conventions

To preserve visual discipline, strict columnar alignment in directory listings, and predictable sorting, every ADR filename MUST adhere to the following specification:

- **Format**: `ADR-[5_DIGIT_ID]-[40_CHARACTER_SLUG].md`
- **Total Filename Length**: Exactly **53 characters** (`4 + 5 + 1 + 40 + 3 = 53`).
- **Slug Padding Rule**: The descriptive slug must be exactly **40 characters** in length using lowercase alphanumeric characters and hyphens. If the natural description is under 40 characters, pad it with trailing hyphens (`-`).

Example:
```
ADR-00001-record-architecture-decisions-in-repo--.md  (53 chars)
ADR-00002-hourly-ercot-native-load-and-fuel-mix--.md  (53 chars)
```

---

## Lifecycle Statuses

- **`PROPOSED`**: Under active discussion and review; not yet accepted into code.
- **`ACCEPTED`**: Approved and actively governing the codebase.
- **`SUPERSEDED BY ADR-XXXXX`**: Formally replaced by a subsequent decision record.
- **`DEPRECATED`**: Obsolete; no longer enforced or maintained.

Implementation progress is tracked separately from ADR lifecycle status. A delivery gate may be complete while the specification ADR remains `PROPOSED` until every required gate, test, DVC artifact, and acceptance record is complete.

---

## Implementation Progress

| Delivery Gate | Current State | Implementation Evidence |
|---|---|---|
| Gate 0 — Shared Contracts & Spatial Prerequisites | COMPLETE; contracts and synthetic tests implemented; external geometry layers remain governed by Gate 4/5 work | [`eef03cd`](../../src/bayes_demand_fcst/weather/causality.py) |
| Gate 1 — Raw Clean Store & Pass-0 QC | COMPLETE; 720 monthly files materialized under the isolated clean-store output | [`6ecce53`](../../src/bayes_demand_fcst/weather/clean_store.py), [`e81c34f`](../../dvc.lock) |
| Gate 2 — Frozen Calibration & Shared Solver Infrastructure | COMPLETE; 948 station-variable harmonic fits and shared solver artifacts materialized | [`e42b6b9`](../../src/bayes_demand_fcst/weather/calibration_store.py), [`5b25b5f`](../../dvc.lock) |
| Gate 3 — Primary Cubes | COMPLETE; 33,345,864 station-hours materialized across 145 period partitions | [`a572255`](../../src/bayes_demand_fcst/weather/primary_store.py), [`df19e27`](../../dvc.lock) |
| Gate 4 — Conditioned Cubes | NOT STARTED | `mslp`, `vsby`, and `cloud_frac` remain future work |
| Gate 5 — Regional/Zone Integration & Panel Cutover | NOT STARTED | Canonical `weather_station_hourly`, regional/zone outputs, and panel cutover remain future work |

---

## Master Decision Index

| ADR ID | Title | Status | Date (UTC) | Target Subsystem | Linked Commits |
|---|---|---|---|---|---|
| [ADR-00001](ADR-00001-adopt-ercot-native-load-hourly-target---.md) | Adopt ERCOT Native Load as Hourly Forecasting Target | ACCEPTED | 2026-11-17 | Load ingestion, fuel-mix aggregation, Bayesian GAM scope | [`3624d47`](../../scripts/load/normalize_ercot_native_load.py) |
| [ADR-00002](ADR-00002-restructure-scripts-into-src-and-domains.md) | Restructure `scripts/` into `src/` Package and Domain Subdirectories | ACCEPTED | 2026-11-17 | Repository layout, DVC wiring, `src/`, `scripts/`, `tests/` | [`c162855`](../../src/bayes_demand_fcst/contracts.py), [`6eb7389`](../../scripts/weather/normalize_asos_weather.py), [`75a9955`](../../scripts/fuel_mix/aggregate_ercot_fuel_mix_hourly.py), [`373c260`](../../scripts/load/normalize_ercot_native_load.py) |
| [ADR-00003](ADR-00003-spatiotemporal-kriging-group-a-weather--.md) | Local Spatiotemporal Regression-Kriging for Group A Weather Variables | PROPOSED | 2026-11-17 | ASOS weather alignment, ST-RK (`tmpf`, `dwpf`, `relh`, `feel`) | **Partial implementation**: Group A primary cube complete; acceptance/canonical cutover pending. [`a572255`](../../src/bayes_demand_fcst/weather/primary.py), [`df19e27`](../../dvc.lock) |
| [ADR-00004](ADR-00004-spatiotemporal-kriging-group-b-pressure-.md) | Primary/Auxiliary Spatiotemporal Kriging for Group B Pressure Variables (`alti`, `mslp`) | PROPOSED | 2026-11-17 | ASOS barometric alignment (`alti`, `mslp`) | **Partial implementation**: primary `alti` complete; dependent `delta_p`/`mslp` calibration remains Gate 4. [`e42b6b9`](../../src/bayes_demand_fcst/weather/calibration.py), [`a572255`](../../src/bayes_demand_fcst/weather/primary_store.py) |
| [ADR-00005](ADR-00005-bounded-interpolation-group-c-precip-vis.md) | Bounded Non-Gaussian Interpolation for Group C Weather Variables (`p01i`, `vsby`) | PROPOSED | 2026-11-18 | ASOS precipitation & visibility (`p01i`, `vsby`) | **Partial implementation**: causal `p01i` QC/collapse/hurdle complete; `vsby` reconciliation remains Gate 4. [`6ecce53`](../../src/bayes_demand_fcst/weather/clean_store.py), [`df19e27`](../../dvc.lock) |
| [ADR-00006](ADR-00006-cloud-fraction-kriging-group-d-sky-cover.md) | Cloud Fraction Encoding and Kriging for Group D Sky Cover Variables (`skyc1`, `skyl1`) | PROPOSED | 2026-11-18 | ASOS sky cover & regional `cloud_frac` (`skyc1`, `skyl1`) | **Partial implementation**: raw sky QC, horizon gate, and `cloud_frac` encoding complete; hourly/spatial cloud imputation remains Gate 4. [`6ecce53`](../../src/bayes_demand_fcst/weather/clean_store.py) |
| [ADR-00007](ADR-00007-coastline-and-ercot-weather-zone-layers-.md) | Auxiliary Coastline and ERCOT Weather-Zone Spatial Layers | PROPOSED | 2026-11-18 | Gulf coastline (`dist_coast_km`) & 8 ERCOT weather-zone Voronoi weights | **Infrastructure only**: CRS/zone/distance/weight contracts exist; coastline and 8-zone GIS artifacts remain unimplemented. [`eef03cd`](../../src/bayes_demand_fcst/spatial/contracts.py) |
| [ADR-00008](ADR-00008-weather-imputation-dag-and-anti-leakage-.md) | Cross-Group Weather Imputation DAG and Causal Anti-Leakage Governance | PROPOSED | 2026-11-19 | Cross-group dependency DAG, `t_obs <= t_0` causality & train-window freezing | **Partial implementation**: Gate 0–3 causal filtering and train-window freezing enforced; full dependent DAG/cutover remains. [`eef03cd`](../../src/bayes_demand_fcst/weather/causality.py), [`e42b6b9`](../../src/bayes_demand_fcst/weather/calibration_store.py), [`a572255`](../../src/bayes_demand_fcst/weather/primary_store.py) |
| [ADR-00009](ADR-00009-incremental-weather-imputation-delivery-.md) | Incremental Software Delivery for Weather Imputation | PROPOSED | 2026-11-19 | Six-gate implementation plan, DVC slices, tests & canonical cutover | **Partial implementation**: Gates 0–3 complete and Gate 3 materialized; Gates 4–5 remain. [`eef03cd`](../../src/bayes_demand_fcst/schema.py), [`6ecce53`](../../src/bayes_demand_fcst/weather/clean_store.py), [`e42b6b9`](../../src/bayes_demand_fcst/weather/calibration.py), [`a572255`](../../src/bayes_demand_fcst/weather/primary_store.py), [`df19e27`](../../dvc.lock) |
| [ADR-00010](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) | Human-Guided Agent-Assisted EDA in Jupyter | PROPOSED | 2026-11-29 | Level 1 notebook EDA, deterministic evidence, bounded follow-up checks & human review | Pending implementation |
| [ADR-00011](ADR-00011-bounded-agentic-eda-investigation-------.md) | Bounded Agentic EDA Investigation Sessions | PROPOSED | 2026-11-29 | Level 2 read-only multi-check investigation, budgets, state, stopping & approval | Pending ADR-00010 implementation |
| [ADR-00012](ADR-00012-read-only-local-mcp-for-eda-evidence----.md) | Read-Only Local MCP Access to Project and EDA Evidence | PROPOSED | 2026-11-29 | Level 3 local stdio service, allowlisted tools/resources & deterministic evidence | Pending ADR-00010/00011 implementation |
| [ADR-00013](ADR-00013-agentic-eda-behavior-benchmark----------.md) | Agentic EDA Behavior Benchmark and Adaptation Criteria | PROPOSED | 2026-11-29 | Fixed behavior scenarios, prompt evaluation & prompt-versus-fine-tuning gate | Pending Level 1 implementation and benchmark evidence |
| [ADR-00014](ADR-00014-agentic-eda-cartography-and-sft---------.md) | Agentic EDA Behavior-Space Cartography and SFT | PROPOSED | 2026-11-29 | Scenario-space mapping, adversarial synthetic data, targeted SFT & adapter promotion | Pending ADR-00013 fine-tuning justification |
| [ADR-00015](ADR-00015-interactive-geospatial-eda-and-map-state.md) | Interactive Geospatial EDA and Reproducible Map State | PROPOSED | 2026-11-30 | Interactive quantitative maps, linked selection, bounded layers & replayable map state | Pending ADR-00010/00011 implementation |
