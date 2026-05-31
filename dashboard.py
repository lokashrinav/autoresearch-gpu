"""GPU Kernel Autoresearch Dashboard.

Live visualization of the multi-agent optimization loop.
Reads experiment data from experiments.json and shows:
- Optimization progress over time
- Agent performance comparison
- Current best kernel and metrics
"""

import streamlit as st
import json
import time
from pathlib import Path

st.set_page_config(
    page_title="GPU Kernel Autoresearch",
    page_icon="⚡",
    layout="wide",
)

EXPERIMENTS_FILE = Path("experiments.json")
BEST_KERNEL_FILE = Path("test_kernel.cu")


def load_experiments():
    if EXPERIMENTS_FILE.exists():
        with open(EXPERIMENTS_FILE) as f:
            return json.load(f)
    return []


def load_best_kernel():
    if BEST_KERNEL_FILE.exists():
        return BEST_KERNEL_FILE.read_text()
    return ""


st.title("⚡ GPU Kernel Autoresearch")
st.markdown("Multi-agent autonomous GPU kernel optimization on Modal")

# Auto-refresh
refresh_rate = st.sidebar.slider("Refresh interval (seconds)", 2, 30, 5)
auto_refresh = st.sidebar.checkbox("Auto-refresh", value=True)

experiments = load_experiments()

if not experiments:
    st.info("Waiting for experiments... Start the orchestrator to begin.")
    if auto_refresh:
        time.sleep(refresh_rate)
        st.rerun()
else:
    # Summary metrics
    total = len(experiments)
    successful = [e for e in experiments if e.get("improved")]
    kept = [e for e in experiments if e.get("kept")]
    failed = [e for e in experiments if e.get("error")]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Experiments", total)
    col2.metric("Improvements Found", len(successful))
    col3.metric("Committed", len(kept))
    col4.metric("Failed", len(failed))

    # Best metric
    valid_metrics = [e["metric_after"] for e in experiments if e.get("metric_after") and e["metric_after"] > 0]
    if valid_metrics:
        best = min(valid_metrics)
        st.metric("Best Execution Time", f"{best:.4f} ms")

    # Performance over time chart
    st.subheader("Optimization Progress")
    if valid_metrics:
        chart_data = []
        for i, e in enumerate(experiments):
            if e.get("metric_after") and e["metric_after"] > 0:
                chart_data.append({
                    "experiment": i + 1,
                    "time_ms": e["metric_after"],
                    "agent": f"Agent {e.get('agent_id', '?')}",
                    "kept": e.get("kept", False),
                })

        if chart_data:
            import pandas as pd
            df = pd.DataFrame(chart_data)
            st.line_chart(df.set_index("experiment")["time_ms"])

    # Agent comparison
    st.subheader("Agent Results")
    for e in reversed(experiments[-20:]):
        agent_id = e.get("agent_id", "?")
        hypothesis = e.get("hypothesis", "")[:100]
        metric = e.get("metric_after", 0)
        status = "✅" if e.get("kept") else ("⬆️" if e.get("improved") else ("❌" if e.get("error") else "➡️"))

        if e.get("error"):
            st.error(f"Agent {agent_id}: {hypothesis} — {e['error'][:80]}")
        elif e.get("kept"):
            st.success(f"Agent {agent_id}: {hypothesis} — {metric:.4f}ms ✓ COMMITTED")
        elif e.get("improved"):
            st.info(f"Agent {agent_id}: {hypothesis} — {metric:.4f}ms (improved)")
        else:
            st.warning(f"Agent {agent_id}: {hypothesis} — {metric:.4f}ms (no improvement)")

    # Current best kernel
    st.subheader("Current Best Kernel")
    kernel = load_best_kernel()
    if kernel:
        st.code(kernel, language="cpp")

    if auto_refresh:
        time.sleep(refresh_rate)
        st.rerun()
