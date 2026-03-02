from __future__ import annotations

from typing import Dict, Tuple

import pandas as pd


CATEGORY_KEYWORDS = {
    "fraud_identity_theft": [
        "fraud",
        "scam",
        "identity theft",
        "unauthorized",
        "stolen",
        "imposter",
    ],
    "billing_dispute": [
        "billing",
        "charged",
        "charge",
        "fee",
        "payment",
        "statement",
        "overdraft",
        "late fee",
    ],
    "debt_collection": [
        "debt collection",
        "collector",
        "collection",
        "harassment",
    ],
    "credit_reporting": [
        "credit reporting",
        "credit report",
        "incorrect information",
        "experian",
        "equifax",
        "transunion",
    ],
    "mortgage_loan_servicing": [
        "mortgage",
        "foreclosure",
        "loan servicing",
        "modification",
    ],
    "money_transfer": [
        "wire transfer",
        "money transfer",
        "remittance",
        "zelle",
        "transfer",
    ],
}

SLA_HOURS = {"P1": 24, "P2": 72, "P3": 168, "P4": 336}


class TriageAgent:
    def __init__(self) -> None:
        self.name = "Triage Agent"

    @staticmethod
    def _category_from_text(text: str) -> Tuple[str, str]:
        lowered = text.lower()
        for category, keywords in CATEGORY_KEYWORDS.items():
            for kw in keywords:
                if kw in lowered:
                    return category, f"matched keyword: {kw}"
        return "other", "default fallback"

    @staticmethod
    def _priority(category: str, row: pd.Series) -> str:
        text = " ".join(
            [
                str(row.get("issue", "")),
                str(row.get("sub_issue", "")),
                str(row.get("consumer_complaint_narrative", "")),
            ]
        ).lower()
        timely = str(row.get("timely_response", "")).strip().lower()

        score = 0
        if category == "fraud_identity_theft":
            score += 3
        if category in {"debt_collection", "credit_reporting", "billing_dispute"}:
            score += 2
        if timely == "no":
            score += 1
        if any(s in text for s in ["harass", "stolen", "lawsuit", "police", "threat"]):
            score += 1

        if score >= 4:
            return "P1"
        if score >= 3:
            return "P2"
        if score >= 2:
            return "P3"
        return "P4"

    def run(self, intake_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        df = intake_df.copy()
        combined_text = (
            df["product"].astype(str)
            + " "
            + df["sub_product"].astype(str)
            + " "
            + df["issue"].astype(str)
            + " "
            + df["sub_issue"].astype(str)
        )

        categories = []
        reasons = []
        priorities = []
        sla_hours = []
        for idx, text in combined_text.items():
            category, reason = self._category_from_text(text)
            priority = self._priority(category, df.loc[idx])
            categories.append(category)
            reasons.append(reason)
            priorities.append(priority)
            sla_hours.append(SLA_HOURS[priority])

        df["triage_category"] = categories
        df["triage_reason"] = reasons
        df["priority"] = priorities
        df["sla_hours"] = sla_hours

        metrics = {
            "agent": self.name,
            "output_rows": int(len(df)),
            "p1_count": int((df["priority"] == "P1").sum()),
            "p2_count": int((df["priority"] == "P2").sum()),
            "p3_count": int((df["priority"] == "P3").sum()),
            "p4_count": int((df["priority"] == "P4").sum()),
        }
        return df, metrics
