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
| Gate 0 — Shared Contracts & Spatial Prerequisites | COMPLETE; contracts, station enrichment, coastline layer, and 8-zone polygons materialized | [`eef03cd`](../../src/bayes_demand_fcst/weather/causality.py), [`de3abbe`](../../scripts/spatial/extract_spatial_references.py) |
| Gate 1 — Raw Clean Store & Pass-0 QC | COMPLETE; 720 monthly files materialized under the isolated clean-store output | [`6ecce53`](../../src/bayes_demand_fcst/weather/clean_store.py), [`e81c34f`](../../dvc.lock) |
| Gate 2 — Frozen Calibration & Shared Solver Infrastructure | COMPLETE; 948 station-variable harmonic fits and shared solver artifacts materialized | [`e42b6b9`](../../src/bayes_demand_fcst/weather/calibration_store.py), [`5b25b5f`](../../dvc.lock) |
| Gate 3 — Primary Cubes | COMPLETE; 33,345,864 station-hours materialized across 145 period partitions | [`a572255`](../../src/bayes_demand_fcst/weather/primary_store.py), [`df19e27`](../../dvc.lock) |
| Gate 4 — Conditioned Cubes | COMPLETE; canonical 317-station `mslp`, `vsby`, and `cloud_frac` cube materialized with provenance and uncertainty | [`a778718`](../../src/bayes_demand_fcst/weather/conditioned_store.py), [`769c32e`](../../dvc.lock) |
| Gate 5 — Regional/Zone Integration & Panel Cutover | COMPLETE; 105,192 statewide hours, 841,536 zone-hours, and the canonical 286-column panel are DVC-current | [`0a014dc`](../../scripts/spatial/build_voronoi_weights.py), [`1ffd06f`](../../scripts/weather/aggregate_regional_weather.py), [`362b9b6`](../../dvc.yaml), [`d8c1a16`](../../scripts/panel/assemble_observed_panel.py) |

### Weather ADR Acceptance Record

ADR-00003 through ADR-00009 were accepted on 2026-12-01 after all six delivery gates completed. Acceptance evidence includes 193 passing repository tests, 36 focused weather/spatial/panel acceptance tests, DVC-current terminal stages, 317 enriched stations, 33,345,864 conditioned station-hour rows, 105,192 contiguous UTC regional/panel hours, eight unit-sum zonal weight scopes, and zero unmatched load/weather timestamps.

### Agentic EDA Level 1 Acceptance Record

ADR-00010 was accepted on 2026-12-03 after its seven implementation stages completed. Acceptance evidence includes deterministic fixture and real-panel paths, stable evidence IDs, three bounded registered checks, restart-safe run/review persistence, provider-independent handoff validation, human approval persistence, readable summary/handoff/review Markdown, file-based agent payload transfer, cleared notebook outputs, Pylance-clean EDA code, and 233 passing repository tests with 10 existing multiprocessing deprecation warnings.

### Agentic EDA Level 2 Acceptance Record

ADR-00011 was accepted on 2026-12-19 after all eight delivery stages completed. Acceptance evidence includes immutable authorization and budgets, append-only session state, registered read-only execution, all required stopping/progress rules, strict provider output validation, deterministic/LangGraph parity, restart-safe revisions and human review, and a Marimo client over the typed Python service. The focused Level 2 suite passed 91 tests; the full repository suite passed 328 tests with 10 existing multiprocessing warnings. The manual Marimo fixture path stopped after 2 rounds and 2 tool calls with 9 findings and 1 hypothesis, persisted an `approve` review at revision 5, and remained stopped at revision 5 after kernel restart.

### Local MCP Level 3 Acceptance Record

ADR-00012 was accepted on 2026-12-20 after all eight delivery stages completed. The 104-test focused MCP suite and complete 435-test repository inventory pass across direct Python and stdio-client paths. Acceptance evidence includes stable typed IDs/results, fixed-root and symlink enforcement, bounded read-only DVC inspection, MCP 2.4 stdio discovery, project/artifact/contract tools, compact Level 1 evidence and review resources, Level 2 session-authorized check execution, exact revision/budget enforcement, and sanitized rotated invocation audit. No implementation exposes generic file, shell, Python, SQL, network, or DVC reproduction access; MCP remains optional and Pylance is clean.

### Agentic EDA Benchmark Acceptance Record

ADR-00013 was accepted on 2026-12-20 after all eight benchmark delivery stages completed. Acceptance evidence includes versioned scenario and registry contracts, deterministic split integrity, provider-neutral replay, separated behavioral metrics, structural holdout coverage, a prompt-only baseline and candidate comparison, explicit adaptation routing, and an acceptance report covering all eight criteria. The benchmark currently records an explicit no-training decision with rollback to the prompt-only baseline.

### Agentic EDA Cartography Implementation Record

ADR-00014 completed its twelve delivery stages on 2027-01-01 with 516 passing repository tests. The implementation covers dataset contracts, split/lineage integrity, deterministic compilation, synthetic expansion, generation, review/repair, deterministic release filters, cartography, nested prefixes, compute gating, PEFT packaging, and promotion/rollback. The lifecycle status remains `PROPOSED`: the measured Stage 10 local pilot aborted because the exact attention path and trainer stack were unavailable, so no SFT candidate exists, the untouched holdout remains unopened, and the prompt-only ADR-00013 selection remains authoritative.

---

## Master Decision Index

| ADR ID | Title | Status | Date (UTC) | Target Subsystem | Linked Commits |
|---|---|---|---|---|---|
| [ADR-00001](ADR-00001-adopt-ercot-native-load-hourly-target---.md) | Adopt ERCOT Native Load as Hourly Forecasting Target | ACCEPTED | 2026-11-17 | Load ingestion, fuel-mix aggregation, Bayesian GAM scope | [`3624d47`](../../scripts/load/normalize_ercot_native_load.py) |
| [ADR-00002](ADR-00002-restructure-scripts-into-src-and-domains.md) | Restructure `scripts/` into `src/` Package and Domain Subdirectories | ACCEPTED | 2026-11-17 | Repository layout, DVC wiring, `src/`, `scripts/`, `tests/` | [`c162855`](../../src/bayes_demand_fcst/contracts.py), [`6eb7389`](../../scripts/weather/normalize_asos_weather.py), [`75a9955`](../../scripts/fuel_mix/aggregate_ercot_fuel_mix_hourly.py), [`373c260`](../../scripts/load/normalize_ercot_native_load.py) |
| [ADR-00003](ADR-00003-spatiotemporal-kriging-group-a-weather--.md) | Local Spatiotemporal Regression-Kriging for Group A Weather Variables | ACCEPTED | 2026-11-17 | ASOS weather alignment, ST-RK (`tmpf`, `dwpf`, `relh`, `feel`) | [`a572255`](../../src/bayes_demand_fcst/weather/primary.py), [`df19e27`](../../dvc.lock), [`362b9b6`](../../dvc.yaml) |
| [ADR-00004](ADR-00004-spatiotemporal-kriging-group-b-pressure-.md) | Primary/Auxiliary Spatiotemporal Kriging for Group B Pressure Variables (`alti`, `mslp`) | ACCEPTED | 2026-11-17 | ASOS barometric alignment (`alti`, `mslp`) | [`e42b6b9`](../../src/bayes_demand_fcst/weather/calibration.py), [`a778718`](../../src/bayes_demand_fcst/weather/conditioned.py), [`1ffd06f`](../../scripts/weather/aggregate_regional_weather.py) |
| [ADR-00005](ADR-00005-bounded-interpolation-group-c-precip-vis.md) | Bounded Non-Gaussian Interpolation for Group C Weather Variables (`p01i`, `vsby`) | ACCEPTED | 2026-11-18 | ASOS precipitation & visibility (`p01i`, `vsby`) | [`6ecce53`](../../src/bayes_demand_fcst/weather/clean_store.py), [`a778718`](../../src/bayes_demand_fcst/weather/conditioned.py), [`769c32e`](../../dvc.lock) |
| [ADR-00006](ADR-00006-cloud-fraction-kriging-group-d-sky-cover.md) | Cloud Fraction Encoding and Kriging for Group D Sky Cover Variables (`skyc1`, `skyl1`) | ACCEPTED | 2026-11-18 | ASOS sky cover & regional `cloud_frac` (`skyc1`, `skyl1`) | [`6ecce53`](../../src/bayes_demand_fcst/weather/clean_store.py), [`a778718`](../../src/bayes_demand_fcst/weather/conditioned.py), [`1ffd06f`](../../scripts/weather/aggregate_regional_weather.py) |
| [ADR-00007](ADR-00007-coastline-and-ercot-weather-zone-layers-.md) | Auxiliary Coastline and ERCOT Weather-Zone Spatial Layers | ACCEPTED | 2026-11-18 | Gulf coastline (`dist_coast_km`) & 8 ERCOT weather-zone Voronoi weights | [`de3abbe`](../../scripts/spatial/extract_spatial_references.py), [`0a014dc`](../../scripts/spatial/build_voronoi_weights.py), [`1ffd06f`](../../scripts/weather/aggregate_regional_weather.py) |
| [ADR-00008](ADR-00008-weather-imputation-dag-and-anti-leakage-.md) | Cross-Group Weather Imputation DAG and Causal Anti-Leakage Governance | ACCEPTED | 2026-11-19 | Cross-group dependency DAG, `t_obs <= t_0` causality & train-window freezing | [`eef03cd`](../../src/bayes_demand_fcst/weather/causality.py), [`e42b6b9`](../../src/bayes_demand_fcst/weather/calibration_store.py), [`a778718`](../../src/bayes_demand_fcst/weather/conditioned_store.py), [`362b9b6`](../../dvc.yaml) |
| [ADR-00009](ADR-00009-incremental-weather-imputation-delivery-.md) | Incremental Software Delivery for Weather Imputation | ACCEPTED | 2026-11-19 | Six-gate implementation plan, DVC slices, tests & canonical cutover | [`a778718`](../../src/bayes_demand_fcst/weather/conditioned_store.py), [`362b9b6`](../../dvc.yaml), [`d8c1a16`](../../scripts/panel/assemble_observed_panel.py) |
| [ADR-00010](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) | Human-Guided Agent-Assisted EDA in Jupyter | ACCEPTED | 2026-11-29 | Level 1 notebook EDA, deterministic evidence, bounded follow-up checks & human review | [`13c4cc8`](../../src/bayes_demand_fcst/eda/contracts.py), [`002d4b5`](../../src/bayes_demand_fcst/eda/profiling.py), [`f7faf61`](../../src/bayes_demand_fcst/eda/checks.py), [`c14f344`](../../src/bayes_demand_fcst/eda/records.py), [`66d7a62`](../../src/bayes_demand_fcst/eda/handoff.py), [`85c6eb6`](../../notebooks/01_agentic_eda.ipynb), [`b29b7ab`](../../src/bayes_demand_fcst/eda/notebook.py) |
| [ADR-00011](ADR-00011-bounded-agentic-eda-investigation-------.md) | Bounded Agentic EDA Investigation Sessions | ACCEPTED | 2026-11-29 | Level 2 read-only multi-check investigation, budgets, state, stopping & approval | [`fc3a294`](../../src/bayes_demand_fcst/eda/session_contracts.py), [`6c460c4`](../../src/bayes_demand_fcst/eda/state_engine.py), [`196ffd1`](../../src/bayes_demand_fcst/eda/session_executor.py), [`9d1cf1b`](../../src/bayes_demand_fcst/eda/progress_policy.py), [`ede3282`](../../src/bayes_demand_fcst/eda/investigation_adapter.py), [`772542c`](../../src/bayes_demand_fcst/eda/langgraph_adapter.py), [`eed7c7f`](../../src/bayes_demand_fcst/eda/session_service.py), [`ee2bb22`](../../src/bayes_demand_fcst/eda/session_service.py), [`79557a2`](../../notebooks/02_bounded_agent_session.py) |
| [ADR-00012](ADR-00012-read-only-local-mcp-for-eda-evidence----.md) | Read-Only Local MCP Access to Project and EDA Evidence | ACCEPTED | 2026-11-29 | Level 3 local stdio service, allowlisted tools/resources & deterministic evidence | [`6dd06e3`](../../src/bayes_demand_fcst/mcp_core/contracts.py), [`bec9762`](../../src/bayes_demand_fcst/mcp_core/paths.py), [`fbe4416`](../../src/bayes_demand_fcst/mcp_server/server.py), [`d01f4e1`](../../src/bayes_demand_fcst/mcp_core/project_inspection.py), [`6c9bf92`](../../src/bayes_demand_fcst/mcp_core/eda_resources.py), [`f511fd2`](../../src/bayes_demand_fcst/mcp_core/session_checks.py), [`4eeac03`](../../src/bayes_demand_fcst/mcp_server/audit.py) |
| [ADR-00013](ADR-00013-agentic-eda-behavior-benchmark----------.md) | Agentic EDA Behavior Benchmark and Adaptation Criteria | ACCEPTED | 2026-11-29 | Fixed behavior scenarios, prompt evaluation & prompt-versus-fine-tuning gate | [`99c0318`](../../src/bayes_demand_fcst/eda/benchmark/contracts.py), [`52cf9e4`](../../src/bayes_demand_fcst/eda/benchmark/loader.py), [`ba9feee`](../../src/bayes_demand_fcst/eda/benchmark/replay.py), [`3214c5a`](../../src/bayes_demand_fcst/eda/benchmark/evaluation.py), [`d6bc14e`](../../src/bayes_demand_fcst/eda/benchmark/coverage.py), [`b5bd4ac`](../../src/bayes_demand_fcst/eda/benchmark/prompting.py), [`5f714d7`](../../src/bayes_demand_fcst/eda/benchmark/adaptation.py), [`71dd7d1`](../../reports/eda/adr13_acceptance_v1.json) |
| [ADR-00014](ADR-00014-agentic-eda-cartography-and-sft---------.md) | Agentic EDA Behavior-Space Cartography and SFT | PROPOSED | 2026-11-29 | Twelve-stage implementation complete; current compute abort produced no tuned candidate or holdout opening | [`a0c6cb0`](../../src/bayes_demand_fcst/eda/cartography/contracts.py), [`ff3ed56`](../../src/bayes_demand_fcst/eda/cartography/integrity.py), [`c46c805`](../../src/bayes_demand_fcst/eda/cartography/compiler.py), [`c6032b0`](../../src/bayes_demand_fcst/eda/cartography/expansion.py), [`6d3fab1`](../../src/bayes_demand_fcst/eda/cartography/generator.py), [`a92c669`](../../src/bayes_demand_fcst/eda/cartography/review.py), [`1970746`](../../src/bayes_demand_fcst/eda/cartography/validation.py), [`b3a2bd2`](../../src/bayes_demand_fcst/eda/cartography/cartography.py), [`4afa25a`](../../src/bayes_demand_fcst/eda/cartography/prefixes.py), [`f8c71b1`](../../src/bayes_demand_fcst/eda/cartography/compute.py), [`9f55fa7`](../../src/bayes_demand_fcst/eda/cartography/training.py), [`de4d1a7`](../../src/bayes_demand_fcst/eda/cartography/promotion.py) |
| [ADR-00015](ADR-00015-interactive-geospatial-eda-and-map-state.md) | Interactive Geospatial EDA and Reproducible Map State | PROPOSED | 2026-11-30 | Interactive quantitative maps, linked selection, bounded layers & replayable map state | — |
