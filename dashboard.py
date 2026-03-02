from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="Consumer Complaints Agentic Dashboard", layout="wide")
st.title("Consumer Complaints Governance Dashboard")

default_run_dir = "outputs/latest"
run_dir = Path(st.sidebar.text_input("Run directory", default_run_dir))

triage_path = run_dir / "triage.csv"
root_path = run_dir / "root_causes.json"
ticket_path = run_dir / "action_tickets.json"
summary_path = run_dir / "run_summary.json"

if not triage_path.exists():
    st.error(f"Missing file: {triage_path}")
    st.stop()

triage_df = pd.read_csv(triage_path, dtype=str).fillna("")
root_causes = json.loads(root_path.read_text(encoding="utf-8")) if root_path.exists() else []
tickets = json.loads(ticket_path.read_text(encoding="utf-8")) if ticket_path.exists() else []
summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

col1, col2, col3, col4 = st.columns(4)
col1.metric("Complaints Processed", len(triage_df))
col2.metric("Root Causes", len(root_causes))
col3.metric("Action Tickets", len(tickets))
col4.metric("Model", summary.get("model", "N/A"))

st.subheader("Triage Category Distribution")
cat_df = triage_df["triage_category"].value_counts().reset_index()
cat_df.columns = ["category", "count"]
fig_cat = px.bar(
    cat_df,
    x="category",
    y="count",
    text="count",
    color="count",
    color_continuous_scale="Blues",
)
st.plotly_chart(fig_cat, use_container_width=True)

st.subheader("Priority Distribution")
pri_df = triage_df["priority"].value_counts().reset_index()
pri_df.columns = ["priority", "count"]
fig_pri = px.pie(pri_df, names="priority", values="count", hole=0.4)
st.plotly_chart(fig_pri, use_container_width=True)

st.subheader("Top Root Causes")
if root_causes:
    root_df = pd.DataFrame(root_causes)
    show_cols = [c for c in ["id", "title", "complaint_count", "affected_products", "affected_states"] if c in root_df.columns]
    st.dataframe(root_df[show_cols], use_container_width=True)
else:
    st.info("No root causes found.")

st.subheader("Action Tickets")
if tickets:
    ticket_df = pd.DataFrame(tickets)
    show_cols = [c for c in ["ticket_id", "root_cause_id", "owner", "priority", "due_date", "status"] if c in ticket_df.columns]
    st.dataframe(ticket_df[show_cols], use_container_width=True)
else:
    st.info("No tickets found.")

st.subheader("Recent Complaints Snapshot")
show_fields = [c for c in ["complaint_id", "date_received", "product", "issue", "company", "state", "triage_category", "priority", "root_cause_id"] if c in triage_df.columns]
st.dataframe(triage_df[show_fields].head(100), use_container_width=True)
