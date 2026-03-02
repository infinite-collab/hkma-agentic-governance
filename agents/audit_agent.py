from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Tuple

import pandas as pd

from .llm import LLMClient


def _markdown_table(headers: List[str], rows: List[List[str]]) -> str:
    if not rows:
        return ""
    line1 = "| " + " | ".join(headers) + " |"
    line2 = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join([line1, line2] + body)


class AuditAgent:
    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm
        self.name = "Audit Agent"

    def _triage_distribution_table(self, triage_df: pd.DataFrame) -> str:
        dist = (
            triage_df.groupby(["triage_category", "priority"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        rows = [
            [str(r["triage_category"]), str(r["priority"]), str(int(r["count"]))]
            for _, r in dist.iterrows()
        ]
        return _markdown_table(["Category", "Priority", "Count"], rows[:20])

    def _root_cause_table(self, root_causes: List[dict]) -> str:
        rows = []
        for rc in root_causes:
            rows.append(
                [
                    str(rc.get("id", "")),
                    str(rc.get("title", "")),
                    str(rc.get("complaint_count", "")),
                    ", ".join(rc.get("evidence_complaint_ids", [])[:5]),
                ]
            )
        return _markdown_table(["ID", "Root Cause", "Cases", "Evidence Complaint IDs"], rows)

    def _ticket_table(self, tickets: List[dict]) -> str:
        rows = []
        for t in tickets:
            rows.append(
                [
                    str(t.get("ticket_id", "")),
                    str(t.get("root_cause_id", "")),
                    str(t.get("owner", "")),
                    str(t.get("due_date", "")),
                    str(t.get("status", "")),
                ]
            )
        return _markdown_table(["Ticket", "Root Cause", "Owner", "Due Date", "Status"], rows)

    def _executive_summary(self, payload: Dict[str, object]) -> str:
        if not self.llm:
            return (
                "This run identified the highest-volume complaint patterns, assigned priorities with SLA, "
                "and generated closed-loop remediation tickets with evidence requirements."
            )

        fallback = (
            "This run identified the highest-volume complaint patterns, assigned priorities with SLA, "
            "and generated closed-loop remediation tickets with evidence requirements."
        )
        try:
            summary = self.llm.complete_text(
                system_prompt=(
                    "You are writing a concise audit summary for financial complaints governance."
                ),
                user_prompt=(
                    "Based on this pipeline result, write a 3-4 sentence executive summary with compliance lens:\n"
                    f"{payload}"
                ),
                max_tokens=400,
                use_web_search=True,
            )
            summary = summary.strip()
            return summary if summary else fallback
        except Exception:
            return fallback

    def run(
        self,
        triage_df: pd.DataFrame,
        root_causes: List[dict],
        tickets: List[dict],
        run_meta: Dict[str, object],
    ) -> Tuple[str, dict]:
        summary = self._executive_summary(
            {
                "row_count": int(len(triage_df)),
                "root_causes": root_causes,
                "tickets": tickets,
            }
        )

        report_lines = [
            "# Consumer Complaint Governance - Audit Report",
            "",
            f"- Run timestamp (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
            f"- Model: {run_meta.get('model', 'N/A')}",
            f"- Data source: {run_meta.get('csv_path', '')}",
            f"- Loaded rows: {run_meta.get('loaded_rows', 0)}",
            "",
            "## Executive Summary",
            summary,
            "",
            "## Triage Distribution",
            self._triage_distribution_table(triage_df),
            "",
            "## Top Root Causes (with citations)",
            self._root_cause_table(root_causes),
            "",
            "## Remediation Action Tickets",
            self._ticket_table(tickets),
            "",
            "## Closed-loop Proof Checklist",
            "- Processing basis retained (input snapshot + agent outputs)",
            "- Evidence complaint IDs cited per root cause",
            "- Remediation tickets include owner, due date, KPI, and evidence artifacts",
            "- Track ticket closure with before/after complaint trend",
        ]

        audit_payload = {
            "agent": self.name,
            "run_meta": run_meta,
            "root_causes": root_causes,
            "tickets": tickets,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        return "\n".join(report_lines), audit_payload
