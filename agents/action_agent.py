from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import List, Tuple

from .llm import LLMClient


class ActionAgent:
    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm
        self.name = "Action Agent"

    def _fallback_tickets(self, root_causes: List[dict]) -> List[dict]:
        owners = [
            "CX Ops",
            "Fraud Risk",
            "Credit Bureau Ops",
            "Collections",
            "Compliance",
        ]
        tickets = []
        for i, rc in enumerate(root_causes, start=1):
            due = (datetime.now(timezone.utc) + timedelta(days=30 + 7 * (i - 1))).strftime("%Y-%m-%d")
            owner = owners[(i - 1) % len(owners)]
            tickets.append(
                {
                    "ticket_id": f"ACT-{i:03d}",
                    "root_cause_id": rc["id"],
                    "title": f"Closed-loop remediation for {rc['title']}",
                    "owner": owner,
                    "priority": "High" if i == 1 else "Medium",
                    "due_date": due,
                    "actions": [
                        "Process: Update complaint handling SOP and exception path.",
                        "Script: Revise customer communication script for transparency.",
                        "Prompting: Add proactive warning text in key customer journeys.",
                        "Risk Rule: Add monitoring rule for repeat pattern detection.",
                    ],
                    "kpi": "Reduce same-pattern complaints by >=20% within 60 days",
                    "evidence_required": [
                        "SOP version history",
                        "Script diff and deployment record",
                        "Control test result",
                        "Before/after KPI snapshot",
                    ],
                    "status": "Open",
                }
            )
        return tickets

    def _llm_tickets(self, root_causes: List[dict], fallback: List[dict]) -> List[dict]:
        if not self.llm or not root_causes:
            return fallback

        system_prompt = (
            "You are a banking remediation PM. "
            "Design practical closed-loop remediation tickets with compliance evidence."
        )
        user_prompt = (
            "Generate action tickets for these root causes:\n"
            f"{root_causes}\n\n"
            "Return JSON object with key `tickets`."
            "Each ticket must include: ticket_id, root_cause_id, title, owner, priority, "
            "due_date (YYYY-MM-DD), actions (list), kpi, evidence_required (list), status."
        )
        payload = self.llm.complete_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            fallback={"tickets": fallback},
            max_tokens=1800,
        )
        tickets = payload.get("tickets")
        if not isinstance(tickets, list) or not tickets:
            return fallback
        return tickets

    def run(self, root_causes: List[dict]) -> Tuple[List[dict], dict]:
        fallback = self._fallback_tickets(root_causes)
        tickets = self._llm_tickets(root_causes, fallback)
        metrics = {
            "agent": self.name,
            "ticket_count": int(len(tickets)),
        }
        return tickets, metrics
