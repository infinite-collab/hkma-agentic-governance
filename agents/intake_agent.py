from __future__ import annotations

import hashlib
from typing import Tuple

import pandas as pd


class IntakeAgent:
    def __init__(self) -> None:
        self.name = "Intake Agent"

    @staticmethod
    def _row_hash(row: pd.Series) -> str:
        raw = "|".join(
            [
                str(row.get("date_received", "")),
                str(row.get("product", "")),
                str(row.get("issue", "")),
                str(row.get("company", "")),
                str(row.get("state", "")),
                str(row.get("consumer_complaint_narrative", ""))[:300],
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def run(self, raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
        df = raw_df.copy()
        required_cols = [
            "complaint_id",
            "date_received",
            "product",
            "sub_product",
            "issue",
            "sub_issue",
            "consumer_complaint_narrative",
            "company",
            "state",
            "zip_code",
            "submitted_via",
            "timely_response",
            "consumer_disputed",
            "date_sent_to_company",
            "company_response_to_consumer",
            "company_public_response",
        ]
        for col in required_cols:
            if col not in df.columns:
                df[col] = ""

        df = df.fillna("")
        df["record_hash"] = df.apply(self._row_hash, axis=1)
        df["complaint_id"] = df["complaint_id"].astype(str).str.strip()
        missing_id_mask = df["complaint_id"] == ""
        if missing_id_mask.any():
            df.loc[missing_id_mask, "complaint_id"] = (
                "GEN-" + df.loc[missing_id_mask, "record_hash"].astype(str)
            )

        before = len(df)
        df = df.drop_duplicates(subset=["complaint_id", "record_hash"], keep="first")
        after = len(df)

        df["received_month"] = pd.to_datetime(df["date_received"], errors="coerce").dt.to_period("M").astype(str)
        df["key_info"] = (
            "Product=" + df["product"].astype(str)
            + "; Issue=" + df["issue"].astype(str)
            + "; Company=" + df["company"].astype(str)
            + "; State=" + df["state"].astype(str)
        )

        metrics = {
            "agent": self.name,
            "input_rows": int(before),
            "output_rows": int(after),
            "deduplicated_rows": int(before - after),
        }
        return df.reset_index(drop=True), metrics
