from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from agents import (
    ActionAgent,
    AuditAgent,
    IntakeAgent,
    LLMClient,
    RootCauseAgent,
    TriageAgent,
    load_api_config,
    load_complaints_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Consumer Complaints Agentic Pipeline (Intake -> Triage -> RootCause -> Action -> Audit)"
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default="complaints.csv/complaints.csv",
        help="Path to CFPB complaints CSV",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        default="config/api_config.json",
        help="Path to API config JSON (endpoint/key/model)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=20000,
        help="Max rows loaded for one run",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=200000,
        help="Chunk size when reading CSV",
    )
    parser.add_argument(
        "--max-scan-rows",
        type=int,
        default=2000000,
        help="Upper bound of rows scanned from very large CSV",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default="",
        help="Optional date filter start, e.g. 2025-01-01",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default="",
        help="Optional date filter end, e.g. 2025-12-31",
    )
    parser.add_argument(
        "--top-root-causes",
        type=int,
        default=3,
        help="How many top root causes to output",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM calls and use deterministic fallback only",
    )
    return parser.parse_args()


def ensure_output_dirs(base_dir: Path) -> tuple[Path, Path]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    latest_dir = base_dir / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    for child in latest_dir.iterdir():
        if child.is_file() or child.is_symlink():
            child.unlink(missing_ok=True)
        elif child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
    return run_dir, latest_dir


def write_json(path: Path, payload: Dict[str, Any] | list[dict]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def copy_to_latest(run_dir: Path, latest_dir: Path) -> None:
    for item in run_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, latest_dir / item.name)


def main() -> None:
    args = parse_args()

    csv_path = Path(args.csv_path)
    config_path = Path(args.config_path)
    output_base = Path(args.output_dir)
    run_dir, latest_dir = ensure_output_dirs(output_base)

    llm = None
    model_name = "disabled"
    reasoning_effort = "disabled"
    web_search_enabled = False
    if not args.no_llm:
        cfg = load_api_config(config_path)
        llm = LLMClient(cfg)
        model_name = cfg.model
        reasoning_effort = cfg.reasoning_effort
        web_search_enabled = cfg.enable_web_search

    print("[1/6] Loading complaints data...")
    raw_df, load_stats = load_complaints_csv(
        csv_path=csv_path,
        max_rows=args.max_rows,
        chunk_size=args.chunk_size,
        start_date=args.start_date or None,
        end_date=args.end_date or None,
        max_scan_rows=args.max_scan_rows,
    )

    print("[2/6] Intake Agent...")
    intake_agent = IntakeAgent()
    intake_df, intake_metrics = intake_agent.run(raw_df)

    print("[3/6] Triage Agent...")
    triage_agent = TriageAgent()
    triage_df, triage_metrics = triage_agent.run(intake_df)

    print("[4/6] Root-Cause Agent...")
    root_agent = RootCauseAgent(llm=llm, top_n=args.top_root_causes)
    root_causes, assignments, root_metrics = root_agent.run(triage_df)
    triage_df["root_cause_id"] = triage_df["complaint_id"].astype(str).map(assignments).fillna("")

    print("[5/6] Action Agent...")
    action_agent = ActionAgent(llm=llm)
    tickets, action_metrics = action_agent.run(root_causes)

    print("[6/6] Audit Agent...")
    audit_agent = AuditAgent(llm=llm)
    run_meta = {
        "csv_path": str(csv_path.resolve()),
        "model": model_name,
        "reasoning_effort": reasoning_effort,
        "web_search_enabled": web_search_enabled,
        "loaded_rows": int(len(raw_df)),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "load_stats": load_stats,
        "intake_metrics": intake_metrics,
        "triage_metrics": triage_metrics,
        "root_metrics": root_metrics,
        "action_metrics": action_metrics,
    }
    if llm is not None:
        run_meta["llm_stats"] = llm.get_stats()
    audit_report_md, audit_payload = audit_agent.run(
        triage_df=triage_df,
        root_causes=root_causes,
        tickets=tickets,
        run_meta=run_meta,
    )

    intake_df.to_csv(run_dir / "intake.csv", index=False, encoding="utf-8-sig")
    triage_df.to_csv(run_dir / "triage.csv", index=False, encoding="utf-8-sig")
    write_json(run_dir / "root_causes.json", root_causes)
    write_json(run_dir / "action_tickets.json", tickets)
    write_json(run_dir / "run_summary.json", run_meta)
    write_json(run_dir / "audit_trail.json", audit_payload)
    (run_dir / "audit_report.md").write_text(audit_report_md, encoding="utf-8")

    copy_to_latest(run_dir, latest_dir)

    category_dist = triage_df["triage_category"].value_counts().head(8).to_dict()
    priority_dist = triage_df["priority"].value_counts().to_dict()
    print("\nRun completed.")
    print(f"Run output: {run_dir.resolve()}")
    print(f"Latest output: {latest_dir.resolve()}")
    print(f"Rows processed: {len(triage_df)}")
    print(f"Root causes: {len(root_causes)}")
    print(f"Action tickets: {len(tickets)}")
    print(f"Top categories: {category_dist}")
    print(f"Priority distribution: {priority_dist}")
    if llm is not None:
        stats = llm.get_stats()
        if stats.get("responses_failures", 0):
            print(f"LLM warning: {stats['responses_failures']} Responses API call(s) failed.")
            print(f"Last LLM error: {stats.get('last_error', '')}")


if __name__ == "__main__":
    main()
