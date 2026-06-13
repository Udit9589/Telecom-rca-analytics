# telecom-rca-analytics

> AI-powered Root Cause Analysis (RCA) system for 5G telecom networks — detects degraded cells, classifies root causes with a rule engine, and delivers actionable LLM-generated insights through an interactive Streamlit dashboard.

---

## Screenshots

| Overall Dashboard | RCA Dashboard | RAG Chatbot |
|---|---|---|
| ![Overall Dashboard](Overall%20dashboard.png) | ![RCA Dashboard](RCA%20Dashboard.png) | ![ChatBot](ChatBot.png) |

---

## Features

- **Overall Dashboard** — Network health overview, cluster scores, and KPI trend charts across all cells
- **Offender Analysis** — Per-cell KPI deviation from baseline, neighbor cell comparison, and alarm timeline
- **RCA Dashboard** — Rule-engine-based root cause classification with confidence scores and LLM narrative insights
- **Alarm Dashboard** — Severity distribution, alarm-KPI correlation heatmap, and full alarm log
- **Parameter Dashboard** — Change-detection for configuration parameters, parameter trend per cell
- **RAG Chatbot / Agent Mode** — Natural-language queries answered by an agentic orchestrator that routes across RCA, neighbor, cluster, alarm, parameter, and LLM modules

---

## Architecture

```
telecom_rca_app/
└── telecom_rca/
    ├── app.py                  # Main Streamlit UI (6 dashboards + chatbot)
    ├── agent_orchestrator.py   # TelecomAgentOrchestrator — query planning & multi-module routing
    ├── rca_engine.py           # Offender detection, KPI thresholds, RCA rule engine
    ├── llm_insights.py         # LLM insight generation (Groq / Anthropic) + local fallback
    ├── data_loader.py          # Excel data loading utilities
    ├── env_loader.py           # .env file loader for local API key configuration
    ├── data/
    │   ├── kpi.xlsx            # Daily KPI metrics per cell
    │   ├── alarms.xlsx         # Alarm events with severity and status
    │   ├── latlon.xlsx         # Cell coordinates (Latitude, Longitude)
    │   └── parameters.xlsx     # Daily configuration parameters per cell
    ├── requirements.txt
    └── .env.example
```

### How the Agent Orchestrator Works

1. A natural-language query is submitted via the RAG Chatbot page.
2. `TelecomAgentOrchestrator._build_plan()` parses the query and selects one or more analysis modules: `rag`, `rca`, `neighbor`, `cluster`, `alarm`, `parameter`, `llm`.
3. Each selected module runs against the in-memory DataFrames loaded at startup.
4. Results are synthesised into a single structured answer with an execution trace.

### RCA Classification

The rule engine in `rca_engine.py` evaluates each offender cell against threshold tables and active alarms to assign one or more of these root-cause categories:

| RCA Class | Key KPI Signals |
|---|---|
| Overloaded Cell | PRB Utilisation ↑, Avg RRC Users ↑ |
| Coverage Issue | Pathloss ↑, CQI ↓, MCS ↓ |
| Overshooting | RRC / NG / DRB Setup Failure ↑ |
| Throughput Issue | DL / UL Throughput ↓, CQI ↓, BLER ↑ |
| Availability Issue | Availability ↓, hardware / power alarms |
| Mobility Issue | Intra / Inter HO Failure Rate ↑ |
| Retainability Issue | DRB Drop Rate ↑ |

---

## Data Format

| File | Key Columns |
|---|---|
| `kpi.xlsx` | `timestamp`, `cell_id`, `Gnbid`, KPI columns (prb_utilization, avgRRCuser, cqi, mcs, bler, userthpDL, userthpUL, availability, …) |
| `alarms.xlsx` | `Gnbid`, `cell_id`, `alarm_name`, `severity`, `timestamp`, `status` |
| `latlon.xlsx` | `Cell_Name`, `Latitude`, `Longitude` |
| `parameters.xlsx` | `timestamp`, `cell_id`, `Gnbid`, `ssbpowerboost`, `A2_Critical`, `loadBalancing`, `Antenna RET tilt`, `cell range` |

---

## Setup & Installation

### Prerequisites

- Python 3.12+
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/telecom-rca-analytics.git
cd telecom-rca-analytics/telecom_rca_app/telecom_rca
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Keys (Optional)

LLM-powered insights require an API key. Copy the example file and fill in your key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
# Preferred (free tier available)
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant

# Optional Anthropic fallback
# ANTHROPIC_API_KEY=your_anthropic_api_key_here
# ANTHROPIC_MODEL=claude-sonnet-4-20250514
```

If no API key is configured the app falls back to local rule-based insights automatically.

### 4. Place Data Files

Ensure the following files exist in the `data/` directory:

```
data/
├── kpi.xlsx
├── alarms.xlsx
├── latlon.xlsx
└── parameters.xlsx
```

### 5. Run the App

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## Usage

### Dashboard Pages

Navigate between pages using the sidebar:

- **Overall Dashboard** — Select a date and view fleet-wide KPI summaries, cluster health scores, and trend charts.
- **Offender Analysis** — Pick a cell to see its KPI deviations versus the 7-day baseline and neighbour comparison.
- **RCA Dashboard** — View rule-engine classifications, confidence badges, LLM narrative summaries, and remediation actions.
- **Alarm Dashboard** — Explore alarm severity breakdown and alarm-KPI correlation.
- **Parameter Dashboard** — Detect parameter changes and track configuration trends per cell.
- **RAG Chatbot** — Ask free-form operational questions (see examples below).

### Example Chatbot Queries

```
What is the RCA for cell NR_CELL_001?
Show me the top 5 offenders today.
Which cells have handover issues?
Compare PRB utilisation for cell NR_CELL_042 against its neighbours.
List all Critical alarms for gNB 1234.
What parameters changed on 2024-03-15?
```

### Agent Mode

Enable **Agent Mode** in the sidebar before querying the chatbot. The orchestrator will automatically decide which analysis modules to invoke and display an `Agent Execution Trace` alongside the answer.

---

## Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Web UI framework |
| `pandas` | Data manipulation |
| `numpy` | Numerical computation |
| `plotly` | Interactive charts |
| `scikit-learn` | Clustering (K-Means for cluster scoring) |
| `scipy` | Haversine distance calculations |
| `openpyxl` | Reading `.xlsx` data files |
| `requests` | HTTP calls to Groq / Anthropic APIs |

---

## LLM Provider Support

| Provider | Env Variable | Default Model |
|---|---|---|
| Groq | `GROQ_API_KEY` | `llama-3.1-8b-instant` |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-4-20250514` |
| Local fallback | _(none)_ | Rule-based logic |

Groq is preferred when `GROQ_API_KEY` is present. Anthropic is used as a secondary option. The app functions fully without any API key using the built-in local fallback.

---

## License

This project is provided for educational and demonstration purposes.
