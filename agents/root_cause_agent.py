from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from .llm import LLMClient


class RootCauseAgent:
    def __init__(self, llm: LLMClient | None = None, top_n: int = 3):
        self.llm = llm
        self.top_n = top_n
        self.name = "Root-Cause Agent"

    def _select_latest_month(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        work["date_received"] = pd.to_datetime(work["date_received"], errors="coerce")
        if work["date_received"].notna().sum() == 0:
            return work
        latest_month = work["date_received"].max().to_period("M")
        scoped = work[work["date_received"].dt.to_period("M") == latest_month]
        return scoped if not scoped.empty else work

    def _cluster(self, scoped: pd.DataFrame) -> Tuple[List[dict], Dict[str, str]]:
        work = scoped.copy().reset_index(drop=True)
        text = (
            work["product"].astype(str)
            + " "
            + work["issue"].astype(str)
            + " "
            + work["sub_issue"].astype(str)
            + " "
            + work["consumer_complaint_narrative"].astype(str)
        ).str.strip()
        valid = text.str.len() > 0

        if valid.sum() < 30:
            grouped = (
                work.groupby(["triage_category", "issue"], dropna=False)
                .size()
                .reset_index(name="complaint_count")
                .sort_values("complaint_count", ascending=False)
            )
            root_causes: List[dict] = []
            assignments: Dict[str, str] = {}
            for idx, row in grouped.head(self.top_n).iterrows():
                scope = work[
                    (work["triage_category"] == row["triage_category"])
                    & (work["issue"] == row["issue"])
                ]
                rc_id = f"RC-{len(root_causes) + 1}"
                sample_ids = scope["complaint_id"].astype(str).head(8).tolist()
                root_causes.append(
                    {
                        "id": rc_id,
                        "title": f"{row['triage_category']} / {row['issue']}",
                        "description": f"Frequent complaints in {row['triage_category']} linked to issue '{row['issue']}'.",
                        "complaint_count": int(row["complaint_count"]),
                        "top_keywords": [str(row["triage_category"]), str(row["issue"])],
                        "affected_products": scope["product"].astype(str).value_counts().head(3).index.tolist(),
                        "affected_states": scope["state"].astype(str).value_counts().head(3).index.tolist(),
                        "evidence_complaint_ids": sample_ids,
                    }
                )
                for cid in scope["complaint_id"].astype(str):
                    assignments[cid] = rc_id
            return root_causes, assignments

        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=4000,
            ngram_range=(1, 2),
            min_df=3,
        )
        x = vectorizer.fit_transform(text[valid])
        n_valid = x.shape[0]
        n_clusters = min(8, max(3, n_valid // 250))
        n_clusters = min(n_clusters, n_valid)
        if n_clusters < 2:
            n_clusters = 2

        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(x)

        valid_df = work[valid].copy()
        valid_df["cluster"] = labels
        terms = np.array(vectorizer.get_feature_names_out())

        cluster_items = []
        for cid in sorted(valid_df["cluster"].unique()):
            cdf = valid_df[valid_df["cluster"] == cid]
            center = model.cluster_centers_[cid]
            top_terms = terms[center.argsort()[-8:][::-1]].tolist()
            cluster_items.append(
                {
                    "cluster": int(cid),
                    "complaint_count": int(len(cdf)),
                    "top_keywords": top_terms,
                    "affected_products": cdf["product"].astype(str).value_counts().head(3).index.tolist(),
                    "affected_states": cdf["state"].astype(str).value_counts().head(3).index.tolist(),
                    "evidence_complaint_ids": cdf["complaint_id"].astype(str).head(8).tolist(),
                }
            )

        cluster_items.sort(key=lambda x: x["complaint_count"], reverse=True)
        selected = cluster_items[: self.top_n]

        root_causes = []
        assignments: Dict[str, str] = {}
        for i, item in enumerate(selected, start=1):
            rc_id = f"RC-{i}"
            cdf = valid_df[valid_df["cluster"] == item["cluster"]]
            title = " / ".join(item["top_keywords"][:3]) if item["top_keywords"] else f"Cluster {item['cluster']}"
            root_causes.append(
                {
                    "id": rc_id,
                    "title": title,
                    "description": f"High-volume complaint pattern identified from complaint text cluster {item['cluster']}.",
                    "complaint_count": item["complaint_count"],
                    "top_keywords": item["top_keywords"],
                    "affected_products": item["affected_products"],
                    "affected_states": item["affected_states"],
                    "evidence_complaint_ids": item["evidence_complaint_ids"],
                }
            )
            for cid in cdf["complaint_id"].astype(str):
                assignments[cid] = rc_id

        return root_causes, assignments

    def _llm_enrich(self, root_causes: List[dict]) -> List[dict]:
        if not self.llm or not root_causes:
            return root_causes

        fallback = {"root_causes": root_causes}
        system_prompt = (
            "You are a financial complaints analytics expert. "
            "Rewrite root causes with concise business wording while keeping evidence intact."
        )
        user_prompt = (
            "Input root causes in JSON:\n"
            f"{root_causes}\n\n"
            "Return JSON object with key `root_causes` as a list. "
            "Each item must keep original `id`, `complaint_count`, `evidence_complaint_ids`, "
            "and provide improved `title`, `description`, `affected_groups` (list)."
        )
        payload = self.llm.complete_json(system_prompt, user_prompt, fallback, max_tokens=1800)
        enriched = payload.get("root_causes")
        if not isinstance(enriched, list):
            return root_causes

        merged = []
        by_id = {x["id"]: x for x in root_causes}
        for item in enriched:
            rid = str(item.get("id", ""))
            if rid not in by_id:
                continue
            base = by_id[rid].copy()
            base["title"] = str(item.get("title", base["title"]))
            base["description"] = str(item.get("description", base["description"]))
            affected_groups = item.get("affected_groups", [])
            if isinstance(affected_groups, list):
                base["affected_groups"] = [str(x) for x in affected_groups][:5]
            merged.append(base)

        return merged if merged else root_causes

    def run(self, triage_df: pd.DataFrame) -> Tuple[List[dict], Dict[str, str], dict]:
        scoped = self._select_latest_month(triage_df)
        root_causes, assignments = self._cluster(scoped)
        root_causes = self._llm_enrich(root_causes)

        metrics = {
            "agent": self.name,
            "scoped_rows": int(len(scoped)),
            "root_cause_count": int(len(root_causes)),
        }
        return root_causes, assignments, metrics
