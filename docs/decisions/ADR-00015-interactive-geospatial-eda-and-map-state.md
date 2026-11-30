# ADR-00015: Interactive Geospatial EDA and Reproducible Map State

- **ADR ID**: ADR-00015
- **Filename**: `ADR-00015-interactive-geospatial-eda-and-map-state.md`
- **Date**: 2026-11-30
- **Status**: PROPOSED
- **Target Subsystem**: Interactive notebook maps, quantitative overlays, linked spatial selection, and reproducible map evidence (`src/bayes_demand_fcst/eda/`, `src/bayes_demand_fcst/spatial/`, `notebooks/`, `reports/eda/`, `tests/`)
- **Depends On**: [`ADR-00007`](ADR-00007-coastline-and-ercot-weather-zone-layers-.md), [`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md), [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md)
- **Informs**: [`ADR-00012`](ADR-00012-read-only-local-mcp-for-eda-evidence----.md), [`ADR-00013`](ADR-00013-agentic-eda-behavior-benchmark----------.md), [`ADR-00014`](ADR-00014-agentic-eda-cartography-and-sft---------.md)
- **Linked Commits**: Pending implementation

---

## 1. Context & Problem Statement
[`ADR-00010`](ADR-00010-human-guided-agentic-eda-in-jupyter-----.md) establishes deterministic EDA evidence and registered read-only checks. [`ADR-00011`](ADR-00011-bounded-agentic-eda-investigation-------.md) adds bounded investigation state and immutable session authorization.

Much of the project depends on geographic coverage and spatial relationships: weather stations, ERCOT boundaries, weather zones, distance to the coast, Voronoi influence, interpolated observations, and station-level data quality. Static plots alone cannot provide the intended EDA workflow when the user needs to pan, zoom, filter by time or variable, compare overlays, inspect a station, and select a region for a follow-up check.

The map is both an interactive user interface and an evidence artifact. Browser state must therefore remain reproducible, while raw data volume, geospatial calculations, permissions, and model access remain bounded by the Level 1/2 contracts.

## 2. Decision Drivers & Constraints
- **Interactivity First**: Pan, zoom, hover, layer control, quantitative styling, time selection, and linked selection are primary notebook capabilities.
- **Deterministic Backing**: Python computes every aggregation, spatial statistic, map layer, and selection-derived evidence value.
- **Bounded Browser Payloads**: The 33-million-row weather cube and unrestricted Parquet tables do not enter the browser or model context.
- **Reproducible State**: A map state can be saved, hashed, reloaded, and re-rendered from approved artifact IDs and explicit parameters.
- **CRS Separation**: WGS84 (`EPSG:4326`) is used for display/interchange; metric calculations use the existing Texas Centric Albers Equal Area contract (`EPSG:3083`).
- **Offline Evidence**: Interactive exploration may use tiles when available, but saved scientific evidence must remain inspectable without network map services.
- **Registered Actions Only**: Map clicks and area selections may create parameters for registered read-only checks, not arbitrary data queries, paths, or execution.
- **Agent Boundary**: A model receives compact spatial findings and may request another approved map/check. It cannot infer deterministic values from pixels or overwrite the structured map evidence.
- **Progressive Complexity**: The initial notebook surface must work before MCP, a web application, or multimodal model inspection is implemented.

## 3. Considered Alternatives & Rejection Rationale
- **Alternative A: Folium as the primary interface**. Rejected for the primary interaction because it is strongest at portable preconfigured maps; reactive Python callbacks, linked controls, and repeated dataset updates are less direct than a widget-backed map.
- **Alternative B: Matplotlib only**. Rejected because static maps cannot provide the required pan, zoom, hover, layer toggling, selection, and linked exploration workflow.
- **Alternative C: Send the full weather cube to the browser**. Rejected because it creates unacceptable memory, latency, serialization, and reproducibility costs.
- **Alternative D: Let the agent generate geospatial code or queries on demand**. Rejected because it bypasses deterministic statistics, artifact allowlists, parameter validation, and resource budgets.
- **Alternative E: Build a standalone web application first**. Deferred because the notebook is the accepted Level 1 interaction surface and the underlying map contracts must be proven before packaging a dedicated frontend.

## 4. Decision Outcome
Adopt an **interactive geospatial EDA layer backed by deterministic Python map services**.

The primary notebook renderer will be `ipyleaflet`. Folium MAY provide a portable interactive HTML export, and Matplotlib plus Shapely/pyproj MUST provide an offline static fallback. All three surfaces consume the same validated map specification and bounded layer payloads.

### A. Architecture
The map workflow is:

```text
approved artifact + map state
              |
              v
registered deterministic map/check service
              |
              +--> bounded GeoJSON/tabular layers
              +--> compact spatial findings
              +--> finding IDs and resource metadata
              +--> saved image/HTML exports
              |
              v
ipyleaflet notebook UI + linked controls/charts
```

The renderer MUST NOT perform scientific aggregation or inference. It displays layers and emits validated interaction events. Reusable map-data construction remains under `src/bayes_demand_fcst/eda/` or `src/bayes_demand_fcst/spatial/`, not notebook cells.

### B. Interactive Surface
The first interactive map MUST support, as applicable:

- pan and zoom;
- station and region hover details;
- quantitative marker color and size encodings;
- selectable time period, weather variable, aggregation, and comparison mode;
- ERCOT boundary, station, weather-zone, and Voronoi overlays;
- layer visibility and opacity controls;
- quantitative legends with units and missing-value treatment;
- station click to show bounded metadata and a linked time series;
- lasso, rectangle, or polygon selection over approved geographic scope;
- conversion of a selection into parameters for a registered follow-up check;
- explicit reset of map controls and selection state.

Controls that would require arbitrary filters, arbitrary files, or unconstrained spatial predicates are prohibited.

### C. Initial Registered Map Checks
Initial checks MAY include:

- station locations and ERCOT/region inclusion;
- station coverage and missing fraction by period/variable;
- observed, same-station inferred, interpolated, and reconciled provenance;
- nearest-neighbor distance and sparse-region indicators;
- Voronoi influence areas and area-weight coverage;
- station-level residuals, extremes, or physical-QC flags;
- distance-to-coast or weather-zone stratification;
- comparison of station observations and regional aggregates.

Each check MUST declare allowed artifacts, typed parameters, output schema, interpretation limits, and resource bounds under ADR-00010.

### D. Map State Contract
A reproducible map state MUST record the semantic configuration rather than only the visible browser state:

```text
map_state_version
run_id and artifact IDs/hashes
registered check IDs and parameter values
variable, period, timezone, aggregation, and units
layer IDs, style/scale configuration, visibility, and opacity
selected station/region IDs or approved geometry
linked plot/selection identifiers
sampling and feature limits
finding/report references
renderer and basemap/tile status
```

A saved state MUST be independently reloadable into an equivalent layer/data configuration. Browser pan/zoom and transient hover MAY be stored as view state, but they must not be the source of scientific evidence.

Area selection MUST be normalized and validated before persistence. Large or unbounded geometry, unsupported coordinate systems, and selections outside approved scope MUST return a stable validation result.

### E. Bounded Data Delivery and Performance
Registered Python services MUST aggregate first and send compact point, line, polygon, or grid layers to the browser. The map contract SHOULD set finite limits for:

- point/marker count;
- polygon and vertex count;
- raster/grid dimensions;
- response bytes;
- unique time slices and layer count;
- computation timeout and sampled rows;
- linked-chart points and tooltip size.

Exceeding a limit MUST produce a clear bounded/aggregation-required result or a coarser registered aggregation. It MUST NOT silently truncate without recording the sampling rule.

Basemap availability is presentation state, not scientific state. The offline static map MUST render boundary, stations, and quantitative layers without a network tile dependency.

### F. Evidence and Agent Handoff
Every rendered map creates:

```text
map_state.json
summary.json
map_spec.json
map.png
map.html              # when supported
layers/*.json or GeoJSON
finding references
```

`summary.json` contains compact, structured spatial facts and finding IDs. The agent receives that summary and approved follow-up/check catalog. A multimodal image may be supplied later as an additional input, but an image interpretation cannot replace or rewrite the deterministic summary.

Selecting a station or region creates a typed proposal for a registered check. Under Level 1, the human approves execution. Under Level 2, execution is allowed only when the selection and predicted resources satisfy the immutable session authorization.

### G. MCP and Later UI Compatibility
[`ADR-00012`](ADR-00012-read-only-local-mcp-for-eda-evidence----.md) MAY expose compact map specifications, summaries, saved HTML/PNG references, and approved map-check tools. It MUST NOT transport unrestricted layers or arbitrary geometry queries.

A future standalone map application MAY replace or wrap `ipyleaflet`, provided it consumes the same map service, state schema, artifact IDs, and result contracts. MCP, browser storage, and client-specific state MUST NOT become sources of project truth.

## 5. Acceptance Criteria
ADR-00015 may be accepted when:

1. A notebook fixture renders an interactive ERCOT/station map without the final processed panel, network basemap, or model endpoint.
2. Pan, zoom, hover, quantitative styling, layer toggling, legend, period/variable controls, station detail, and at least one linked chart work with bounded data.
3. WGS84 display and EPSG:3083 analysis behavior match the canonical spatial contracts and tests.
4. Every map interaction that can request analysis validates its station, region, artifact, parameter, and resource limits through a registered check.
5. Saving and reloading a map state reproduces the same artifact hashes, layers, parameters, finding IDs, and quantitative values.
6. Offline static PNG/SVG evidence and an optional portable HTML view are generated from the same map specification.
7. Map summaries provide stable finding IDs and compact spatial statistics that match direct Python calculations.
8. Large payload, unsupported geometry, unknown artifact, malformed parameter, and unavailable tile cases return bounded, testable results without mutation.
9. A station or region selection can be converted into a human-gated Level 1 follow-up and an authorized Level 2 follow-up.
10. ADR-00013 can construct structural scenarios covering quantitative spatial gaps, overplotting, incorrect units/CRS, provenance confusion, and unsupported causal conclusions from maps.
11. The notebook, direct Python service, static renderer, and optional Folium export remain usable independently of the interactive widget and MCP server.
12. Pylance, focused map tests, notebook execution checks, and the repository test suite remain clean.

## 6. Invariants & Guardrails
- **Interactive View, Deterministic Evidence**: the map UI displays deterministic layers; it does not compute scientific truth in JavaScript.
- **State Is Reproducible**: saved state identifies data, parameters, layers, styles, selections, and limitations.
- **No Silent Spatial Truncation**: any aggregation or sampling is visible in the map record.
- **Display and Analysis CRS Stay Separate**: map coordinates and metric calculations use their declared CRSs.
- **Network Tiles Are Optional**: missing basemap tiles cannot prevent offline evidence inspection.
- **Selections Are Proposals**: a click, brush, or polygon does not grant new artifacts, checks, or budgets.
- **Pixels Do Not Override Facts**: structured findings remain authoritative for the agent and evaluation.
- **One Spatial Service Per Behavior**: notebook, static, Folium, and future MCP/web surfaces reuse the same underlying deterministic map/check services.

## 7. Consequences & Downstream Impact
- **Positive / Guarantees**: provides the intended interactive geographic intuition; supports quantitative overlays, temporal comparison, station drill-down, and linked checks; creates replayable visual evidence; exposes spatial coverage and provenance risks early; gives MCP and future web clients a stable map-data contract.
- **Negative / Trade-offs**: adds `ipyleaflet`/Jupyter widget dependencies, interaction testing, browser memory limits, basemap concerns, and map-state maintenance; interactive outputs are less portable than static files; Folium and Matplotlib adapters can drift unless they share the same service and state schema.
- **Deferred**: a standalone MapLibre/deck.gl application, 3D terrain, collaborative multi-user maps, remote tile services as required infrastructure, streaming updates, unrestricted geometry editors, and autonomous model manipulation of the map require later decisions.
