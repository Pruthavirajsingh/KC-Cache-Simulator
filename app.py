"""Streamlit dashboard for exploring KV cache eviction strategies.

This app runs a small experiment suite over multiple workloads and policies,
then visualizes the resulting tradeoffs between hit rate, retention, and
eviction quality.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import streamlit as st


def _ensure_src_on_path() -> None:
    """Make the local src directory importable when running the app directly."""
    project_root = Path(__file__).resolve().parent
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


_ensure_src_on_path()

from importance import AccessBasedImportance  # noqa: E402
from policies import AdaptivePolicy, LFUPolicy, LRUPolicy, RandomPolicy  # noqa: E402
from simulator import run_simulation  # noqa: E402


POLICIES = [
    ("LRU", LRUPolicy),
    ("LFU", LFUPolicy),
    ("Random", RandomPolicy),
    ("Adaptive", AdaptivePolicy),
]

PRESETS = {
    "Baseline (Uniform)": {
        "sequence_length": 1000,
        "cache_size": 100,
        "workload_type": "uniform",
        "description": "A steady baseline that shows how each policy behaves when the workload is predictable and balanced.",
    },
    "Recency Dominated": {
        "sequence_length": 1500,
        "cache_size": 75,
        "workload_type": "recent_bias",
        "description": "Recent tokens matter most here, so LRU should usually look healthy while LFU can lag behind.",
    },
    "Sparse Workload": {
        "sequence_length": 2000,
        "cache_size": 50,
        "workload_type": "random_sparse",
        "description": "A small number of hot tokens are accessed repeatedly, which stresses frequency-oriented policies.",
    },
    "Phase Shift": {
        "sequence_length": 2000,
        "cache_size": 50,
        "workload_type": "phase_shift",
        "description": "The workload changes halfway through, which tests whether policies can adapt to new recency patterns.",
    },
    "Adversarial": {
        "sequence_length": 2000,
        "cache_size": 50,
        "workload_type": "adversarial",
        "description": "Two conflicting hot sets plus decoys create a workload where simple heuristics can be misled.",
    },
}


def build_workload_config(
    workload_type: str,
    sequence_length: int,
    cache_size: int,
) -> Dict[str, Any]:
    """Map a workload type to simulator parameters."""
    working_set_size = max(cache_size * 4, cache_size + 50)
    config: Dict[str, Any] = {
        "sequence_length": sequence_length,
        "cache_limit": cache_size,
        "working_set_size": working_set_size,
        "importance_fn": AccessBasedImportance(),
        "phase_boundary": None,
        "phase1_pattern": None,
        "phase2_pattern": None,
        "decoy_rate": 0.0,
        "decoy_pool_size": 0,
        "access_pattern_type": workload_type,
    }

    if workload_type == "phase_shift":
        config.update(
            {
                "phase_boundary": sequence_length // 2,
                "phase1_pattern": "random_sparse",
                "phase2_pattern": "recent_bias",
                "decoy_rate": 0.15,
                "decoy_pool_size": max(10, cache_size // 2),
                "access_pattern_type": "random_sparse",
            }
        )
    elif workload_type == "adversarial":
        config.update(
            {
                "phase_boundary": sequence_length // 2,
                "phase1_pattern": "random_sparse",
                "phase2_pattern": "random_sparse",
                "decoy_rate": 0.25,
                "decoy_pool_size": max(15, cache_size),
                "access_pattern_type": "random_sparse",
            }
        )

    return config


def _initialize_story_mode() -> None:
    """Seed the dashboard with a useful default preset."""
    default_name = "Baseline (Uniform)"
    default = PRESETS[default_name]
    st.session_state.setdefault("active_preset", default_name)
    st.session_state.setdefault("sequence_length", default["sequence_length"])
    st.session_state.setdefault("cache_size", default["cache_size"])
    st.session_state.setdefault("workload_type", default["workload_type"])


def _apply_preset(name: str) -> None:
    """Update widgets to match the selected preset and rerun the app."""
    preset = PRESETS[name]
    st.session_state.active_preset = name
    st.session_state.sequence_length = preset["sequence_length"]
    st.session_state.cache_size = preset["cache_size"]
    st.session_state.workload_type = preset["workload_type"]
    st.rerun()


def run_policy_suite(workload_type: str, sequence_length: int, cache_size: int) -> List[Dict[str, Any]]:
    """Run the configured workload against all policies."""
    workload = build_workload_config(workload_type, sequence_length, cache_size)
    results: List[Dict[str, Any]] = []

    for policy_name, policy_factory in POLICIES:
        simulation = run_simulation(
            sequence_length=workload["sequence_length"],
            cache_limit=workload["cache_limit"],
            policy=policy_factory(),
            importance_fn=workload["importance_fn"],
            access_pattern_type=workload["access_pattern_type"],
            working_set_size=workload["working_set_size"],
            phase_boundary=workload["phase_boundary"],
            phase1_pattern=workload["phase1_pattern"],
            phase2_pattern=workload["phase2_pattern"],
            decoy_rate=workload["decoy_rate"],
            decoy_pool_size=workload["decoy_pool_size"],
        )
        metrics = simulation["metrics"]
        results.append(
            {
                "Policy": policy_name,
                "Hit Rate": simulation["cache_hit_rate"],
                "Retention": metrics["useful_retention_score"],
                "Eviction Quality": metrics["eviction_quality"],
                "Evict Cost": metrics["average_importance_evicted"],
                "simulation": simulation,
            }
        )

    return results


def _format_pct(value: float) -> str:
    return f"{value:.1%}"


def _build_insight_box(results: List[Dict[str, Any]], workload_type: str) -> str:
    """Generate a short narrative summary from the latest experiment."""
    best_hit = max(results, key=lambda row: row["Hit Rate"])
    best_retention = max(results, key=lambda row: row["Retention"])
    best_quality = max(results, key=lambda row: row["Eviction Quality"])

    workload_notes = {
        "uniform": "This is the baseline case where the workload is balanced and predictable.",
        "recent_bias": "This scenario favors recent tokens, so recency-aware eviction should have an edge.",
        "random_sparse": "This workload reuses a few hot tokens heavily, which stresses frequency-aware retention.",
        "phase_shift": "This scenario changes behavior halfway through, testing whether policies can adapt cleanly.",
        "adversarial": "This workload injects decoys and conflicting hot sets to stress static heuristics.",
    }

    return (
        f"Key Insight: {best_hit['Policy']} leads on hit rate, "
        f"{best_retention['Policy']} preserves the most useful context, and "
        f"{best_quality['Policy']} retains the best eviction quality. "
        f"{workload_notes.get(workload_type, '')}"
    )


def _build_bar_chart(
    results: List[Dict[str, Any]],
    key: str,
    title: str,
    color: str,
    as_percent: bool = False,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    names = [row["Policy"] for row in results]
    values = [row[key] for row in results]
    ax.bar(names, values, color=color)
    ax.set_title(title)
    ax.set_ylabel(key)
    if values:
        lower = min(values)
        upper = max(values)
        pad = max(0.05, (upper - lower) * 0.15)
        ax.set_ylim(lower - pad, upper + pad)
    for index, value in enumerate(values):
        label = _format_pct(value) if as_percent else f"{value:.2f}"
        va = "bottom" if value >= 0 else "top"
        ax.text(index, value, label, ha="center", va=va)
    fig.tight_layout()
    return fig


def _build_scatter_chart(results: List[Dict[str, Any]]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 5))
    for row in results:
        ax.scatter(row["Hit Rate"], row["Retention"], s=90)
        ax.annotate(
            row["Policy"],
            (row["Hit Rate"], row["Retention"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=9,
        )
    ax.set_title("Retention vs Hit Rate")
    ax.set_xlabel("Hit Rate")
    ax.set_ylabel("Retention")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    return fig


def _build_timeline_chart(simulation: Dict[str, Any]) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    alpha_history = simulation.get("policy_diagnostics", {}).get("alpha_history", [])
    hit_rate_over_time = simulation.get("hit_rate_over_time", [])
    steps_alpha = list(range(len(alpha_history)))
    steps_hit = list(range(len(hit_rate_over_time)))

    axes[0].plot(steps_alpha, alpha_history, color="#1f77b4", linewidth=2)
    axes[0].set_title("Adaptive Alpha Over Time")
    axes[0].set_ylabel("Alpha")
    axes[0].set_ylim(0, 1)

    axes[1].plot(steps_hit, hit_rate_over_time, color="#ff7f0e", linewidth=2)
    axes[1].set_title("Hit Rate Over Time")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Hit Rate")
    axes[1].set_ylim(0, 1)

    fig.tight_layout()
    return fig


def main() -> None:
    """Render the dashboard."""
    st.set_page_config(page_title="KV Cache Strategy Explorer", layout="wide")
    st.title("KV Cache Strategy Explorer")
    st.caption("Compare eviction strategies under realistic and adversarial workloads.")
    _initialize_story_mode()

    st.sidebar.header("Workload Config")
    st.sidebar.subheader("Preset Scenarios")
    for preset_name in PRESETS:
        if st.sidebar.button(preset_name, use_container_width=True):
            _apply_preset(preset_name)

    st.sidebar.caption(f"Current preset: {st.session_state.active_preset}")
    sequence_length = st.sidebar.slider("Sequence Length", min_value=200, max_value=5000, key="sequence_length", step=100)
    cache_size = st.sidebar.slider("Cache Size", min_value=20, max_value=500, key="cache_size", step=10)
    workload_type = st.sidebar.selectbox(
        "Workload Type",
        ["uniform", "recent_bias", "random_sparse", "phase_shift", "adversarial"],
        key="workload_type",
    )

    results = run_policy_suite(workload_type, sequence_length, cache_size)
    active_preset = st.session_state.active_preset
    preset_description = PRESETS.get(active_preset, {}).get("description", "")
    st.info(_build_insight_box(results, workload_type))
    st.write(f"**Scenario:** {active_preset}")
    if preset_description:
        st.caption(preset_description)

    table_rows = [
        {
            "Policy": row["Policy"],
            "Hit Rate": _format_pct(row["Hit Rate"]),
            "Retention": _format_pct(row["Retention"]),
            "Eviction Quality": f"{row['Eviction Quality']:.2f}",
            "Evict Cost": f"{row['Evict Cost']:.2f}",
        }
        for row in results
    ]

    st.subheader("Policy Comparison")
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.subheader("Graphs")
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(_build_bar_chart(results, "Hit Rate", "Hit Rate by Policy", "#4c78a8", as_percent=True), clear_figure=True)
        st.pyplot(_build_bar_chart(results, "Eviction Quality", "Eviction Quality by Policy", "#54a24b"), clear_figure=True)
    with col2:
        st.pyplot(_build_scatter_chart(results), clear_figure=True)

    adaptive_row = next((row for row in results if row["Policy"] == "Adaptive"), None)
    if adaptive_row is not None:
        st.subheader("Adaptive Timeline")
        st.pyplot(_build_timeline_chart(adaptive_row["simulation"]), clear_figure=True)
        diagnostics = adaptive_row["simulation"].get("policy_diagnostics", {})
        alpha_history = diagnostics.get("alpha_history", [])
        if alpha_history:
            st.caption(
                f"Final alpha: {alpha_history[-1]:.2f} | "
                f"Adaptive history length: {len(alpha_history)}"
            )


if __name__ == "__main__":
    main()
