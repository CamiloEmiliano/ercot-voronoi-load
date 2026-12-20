# ERCOT Load and Weather Forecasting

Project for ERCOT load forecasting with weather and geography
data lineage. The current focus is building a reproducible data architecture
from public ERCOT, ASOS, and EPA eGRID sources before fitting forecasting models.

## Project goal

Create validated load, weather, and geography datasets that can support future
probabilistic forecasts for ERCOT demand.

## Project structure

```text
bayes_demand_fcst/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── external/
│   ├── interim/
│   │   ├── ercot_backcast/
│   │   └── ercot_map/
│   ├── processed/
│   └── raw/
│       ├── ercot_backcast/
│       ├── ercot_map/
│       └── weather_{tx,nm,ok,ar,la}_asos/
├── literature/
├── notebooks/
├── models/
│   └── .gitkeep
├── reports/
│   └── figures/
├── scripts/
│   ├── README.md
│   ├── fuel_mix/
│   ├── load/
│   ├── panel/
│   ├── spatial/
│   └── weather/
├── src/
│   └── bayes_demand_fcst/
└── tests/
    └── ...
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
pytest
.venv/bin/dvc dag
```

## Local MCP client

The repository includes `.vscode/mcp.json` for VS Code's local MCP client. It
starts the `bayes_demand_fcst.mcp_server` module from `.venv/bin/python` over
stdio, with the workspace root fixed as its working directory. It opens no
network listener and cannot mutate authoritative project data; the Level 2
check tool only appends to an existing authorized session record.

The MCP SDK is optional and pinned to `mcp==2.4.0`. Install the client extra
with `pip install --no-build-isolation -e '.[mcp]'` when the local MCP server
is needed. Direct Python services, DVC commands, and notebooks remain usable
without installing or starting an MCP client.

The server currently exposes `get_project_overview`, `get_pipeline_status`,
`get_data_contract`, `inspect_artifact`, `plan_affected_stages`,
`get_eda_evidence`, `get_eda_review`, and `run_registered_readonly_check`.
Inspection tools remain read-only. The Level 2 check tool requires an existing
human-authorized session and revision; it appends one bounded audit/result
record and cannot create sessions, modify authorization, register checks,
extend budgets, or mutate project artifacts. Affected-stage planning never
invokes `dvc repro`.

Compact Level 1 records are also discoverable as
`project://eda/runs/{run_id}/evidence`,
`project://eda/runs/{run_id}/review`, and registered check metadata as
`project://eda/checks/{check_id}`. Evidence, model interpretation, and human
review remain separate records; artifact and sampling file lists are represented
by counts rather than local paths.

Tool and resource invocations are recorded as bounded, rotated JSONL under
`reports/mcp_audit/`. Records contain only method, target, allowlisted IDs,
field names, result status, timing, and bounded response size. Raw arguments,
parameter values, paths, payloads, secrets, and tracebacks are not recorded. A
successful audit-start write is required before a tool or resource handler runs.

## Model summary

The forecasting model will be added after the real data contracts are stable.
The intended model layer will use ERCOT load with weather covariates and will
report forecast uncertainty rather than point forecasts alone.

## Current data products

- raw ASOS monthly CSV files in `data/raw/weather_{tx,nm,ok,ar,la}_asos/`
- interim ERCOT load Parquet files in `data/interim/ercot_backcast/`
- interim ERCOT eGRID boundary GeoJSON in `data/interim/ercot_map/`
- future processed modeling panels in `data/processed/`

## Download Texas ASOS weather data

`scripts/weather/download_asos_weather_tx.py` downloads the selected 170 active, land-based
Texas ASOS stations with records beginning no later than 2010. It requests only
load-relevant numeric weather fields, saves raw CSV responses unchanged in the
directory where it is invoked, skips files already present, and defaults to dry-run mode.

```bash
cd data/raw/weather
python ../../../scripts/weather/download_asos_weather_tx.py
python ../../../scripts/weather/download_asos_weather_tx.py --execute
```

The default download spans 2014 through 2025, one month per request. The script
uses one request at a time, streams progress as it receives data, and waits at
least five seconds between requests.

## Extract ERCOT load workbooks (Legacy)

`scripts/load/extract_ercot_backcast.py` converts each `Q1_YYYY` through `Q4_YYYY`
worksheet in `data/raw/ercot_backcast/` into a separate Parquet file. The raw
workbooks remain unchanged; each output preserves the source columns and adds
`source_workbook` and `source_sheet` provenance fields. Run it from the desired
interim output directory. The 2018 through 2025 workbooks' month-named tabs are
written as individual monthly files so their boundaries can be validated before merging.

```bash
cd data/interim/ercot_backcast
../../../.venv/bin/python ../../../scripts/load/extract_ercot_backcast.py
../../../.venv/bin/python ../../../scripts/load/extract_ercot_backcast.py --year 2015
```

Outputs follow this structure:

```text
data/interim/ercot_backcast/2015/q1.parquet
data/interim/ercot_backcast/2015/q2.parquet
data/interim/ercot_backcast/2015/q3.parquet
data/interim/ercot_backcast/2015/q4.parquet
data/interim/ercot_backcast/2018/m01.parquet
data/interim/ercot_backcast/2018/m02.parquet
...
data/interim/ercot_backcast/2018/m12.parquet
```

Existing files are skipped. Use `--overwrite` to replace them.

## Extract ERCOT boundary

`scripts/spatial/extract_ercot_map.py` reads the eGRID 2023 Subregions shapefile bundle
in `data/raw/ercot_map/`, filters the `Subregion == "ERCT"` feature, and writes
the ERCOT boundary GeoJSON. Run it from the desired interim output directory.

```bash
cd data/interim/ercot_map
../../../.venv/bin/python ../../../scripts/spatial/extract_ercot_map.py
```

The output is:

```text
data/interim/ercot_map/ercot_boundary.geojson
```

## Data versioning

The project uses DVC to record data lineage while keeping large source and
derived artifacts out of Git. No public DVC remote is configured: the raw
datasets remain local because of their size and external availability.

The pipeline declared in `dvc.yaml` currently contains:

```text
download_weather_tx
    scripts/weather/download_asos_weather_tx.py
        -> data/raw/weather_tx_asos/

download_weather_{nm,ok,ar,la}
    scripts/weather/download_asos_weather_{nm,ok,ar,la}.py
        -> data/raw/weather_{nm,ok,ar,la}_asos/

extract_ercot_backcast
    data/raw/ercot_backcast/ + scripts/load/extract_ercot_backcast.py
        -> data/interim/ercot_backcast/

extract_ercot_map
    data/raw/ercot_map/eGRID2023_Subregions.{shp,shx,dbf,prj}
    + scripts/spatial/extract_ercot_map.py
        -> data/interim/ercot_map/ercot_boundary.geojson
```

Inspect the data lineage and local artifact status with:

```bash
.venv/bin/dvc dag
.venv/bin/dvc status
```

`dvc.lock` captures the content hashes of the current raw weather archive,
ERCOT workbook inputs, and generated interim Parquet files. A future processing
stage will produce the final aligned load-weather model panel in `data/processed/`.

## Next steps

Possible extensions:

- hierarchical model by store or product family
- holiday effects
- external covariates such as price or marketing spend
- comparison with a frequentist baseline
- deployment as a Streamlit app or API
