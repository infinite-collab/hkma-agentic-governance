from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd


COLUMN_MAP = {
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "consumer_complaint_narrative",
    "Company public response": "company_public_response",
    "Company": "company",
    "State": "state",
    "ZIP code": "zip_code",
    "Tags": "tags",
    "Consumer consent provided?": "consumer_consent_provided",
    "Submitted via": "submitted_via",
    "Date sent to company": "date_sent_to_company",
    "Company response to consumer": "company_response_to_consumer",
    "Timely response?": "timely_response",
    "Consumer disputed?": "consumer_disputed",
    "Complaint ID": "complaint_id",
}


def _normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date_received"] = pd.to_datetime(df["date_received"], errors="coerce")
    df["date_sent_to_company"] = pd.to_datetime(df["date_sent_to_company"], errors="coerce")
    return df


def load_complaints_csv(
    csv_path: Path,
    max_rows: int = 50_000,
    chunk_size: int = 200_000,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    max_scan_rows: int = 2_000_000,
) -> Tuple[pd.DataFrame, dict]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    start_ts = pd.Timestamp(start_date) if start_date else None
    end_ts = pd.Timestamp(end_date) if end_date else None
    usecols = list(COLUMN_MAP.keys())

    buffers = []
    scanned_rows = 0
    kept_rows = 0

    for chunk in pd.read_csv(
        csv_path,
        usecols=usecols,
        dtype=str,
        low_memory=False,
        chunksize=chunk_size,
    ):
        scanned_rows += len(chunk)
        chunk = chunk.rename(columns=COLUMN_MAP)
        chunk = _normalize_dates(chunk)

        if start_ts is not None:
            chunk = chunk[chunk["date_received"] >= start_ts]
        if end_ts is not None:
            chunk = chunk[chunk["date_received"] <= end_ts]

        if not chunk.empty:
            chunk = chunk.fillna("")
            buffers.append(chunk)
            kept_rows += len(chunk)

        if kept_rows >= max_rows:
            break
        if scanned_rows >= max_scan_rows:
            break

    if not buffers:
        raise ValueError(
            "No rows loaded after filtering. "
            "Try relaxing start/end date filters or increasing max_scan_rows."
        )

    df = pd.concat(buffers, ignore_index=True)
    if "complaint_id" in df.columns:
        df["complaint_id"] = df["complaint_id"].astype(str).str.strip()
        df = df[df["complaint_id"] != ""]
        df = df.drop_duplicates(subset=["complaint_id"], keep="first")

    df = df.sort_values(by="date_received", ascending=False)
    df = df.head(max_rows).reset_index(drop=True)

    stats = {
        "scanned_rows": int(scanned_rows),
        "loaded_rows_before_cap": int(kept_rows),
        "loaded_rows_after_cap": int(len(df)),
        "start_date": start_date or "",
        "end_date": end_date or "",
    }
    return df, stats
