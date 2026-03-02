# Consumer Complaint Agentic Governance Platform

An end-to-end multi-agent pipeline for consumer complaint governance in financial services.

## What This Project Does

The pipeline processes CFPB complaints and produces operational and audit-ready outputs:

1. **Intake Agent**
- Loads new complaints from CSV
- Deduplicates records
- Extracts core fields (product, issue, company, state, dates)

2. **Triage Agent**
- Auto-routes complaints into categories (fraud, billing dispute, debt collection, credit reporting, etc.)
- Assigns priority (`P1`-`P4`) and SLA hours

3. **Root-Cause Agent**
- Finds monthly top complaint patterns
- Outputs top root causes with affected products/states and evidence complaint IDs

4. **Action Agent**
- Generates remediation tickets for each root cause
- Includes owner, due date, KPI, and required evidence

5. **Audit Agent**
- Produces an auditable report with traceability and closed-loop checklist

## Tech Stack

- Python 3.10+
- `pandas`, `scikit-learn`
- OpenAI Python SDK
- Streamlit + Plotly dashboard

## Model and API Settings

This project uses the **Responses API** with:

- model: `gpt-5.2`
- reasoning effort: `medium`
- optional web search tool support

Create `config/api_config.json` (ignored by git) from `config/api_config.example.json`.

Example:

```json
{
  "api_key": "YOUR_API_KEY",
  "base_url": "https://api.openai.com/v1",
  "model": "gpt-5.2",
  "temperature": 0.1,
  "timeout_seconds": 120,
  "reasoning_effort": "medium",
  "enable_web_search": true
}
```

Note: the code normalizes base URL to include `/v1` automatically.

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the Pipeline

```powershell
python app.py --csv-path "complaints.csv/complaints.csv" --max-rows 20000
```

Useful options:

- `--start-date 2025-01-01`
- `--end-date 2025-12-31`
- `--top-root-causes 3`
- `--no-llm` (rules-only fallback)

## Output Files

The run writes to:

- `outputs/<UTC_TIMESTAMP>/`
- `outputs/latest/`

Main artifacts:

- `intake.csv`
- `triage.csv`
- `root_causes.json`
- `action_tickets.json`
- `audit_trail.json`
- `audit_report.md`
- `run_summary.json`

## Dashboard

```powershell
streamlit run dashboard.py
```

Default data source: `outputs/latest`

## Data

The CFPB dataset is not committed to this repository.
Download from:

https://www.consumerfinance.gov/data-research/consumer-complaints/#get-the-data

## Competition Fit

See `competition_fit_review.md` for direct mapping to competition criteria.
