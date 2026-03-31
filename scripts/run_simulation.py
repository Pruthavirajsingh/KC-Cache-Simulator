"""Command-line experiment runner for KV cache simulation.

This script compares LRU, LFU, Random, and Adaptive eviction policies under an
adversarial workload with conflicting hot sets and decoy accesses.
"""

from __future__ import annotations

from pathlib import Path
import sys


def _ensure_src_on_path() -> None:
    """Make the local src directory importable when running the script directly."""
    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def _format_ratio(value: float) -> str:
    """Format a ratio as a percentage string."""
    return f"{value:.1%}"


def main() -> int:
    """Run the phase-shift experiment and print a readable comparison table."""
    _ensure_src_on_path()

    from importance import AccessBasedImportance
    from policies import AdaptivePolicy, LFUPolicy, LRUPolicy, RandomPolicy
    from simulator import run_simulation

    sequence_length = 2000
    phase_boundary = 1000
    cache_limit = 50
    working_set_size = 200
    phase1_pattern = "random_sparse"
    phase2_pattern = "random_sparse"
    decoy_rate = 0.25
    decoy_pool_size = 15

    policies = [
        ("LRU", LRUPolicy()),
        ("LFU", LFUPolicy()),
        ("Random", RandomPolicy()),
        ("Adaptive", AdaptivePolicy()),
    ]

    importance_fn = AccessBasedImportance()

    print("KV Cache Phase Shift Experiment")
    print(f"Sequence Length: {sequence_length}")
    print(f"Phase Boundary:  {phase_boundary}")
    print(f"Cache Limit:     {cache_limit}")
    print(f"Working Set:     {working_set_size}")
    print(f"Phase 1:         {phase1_pattern}")
    print(f"Phase 2:         {phase2_pattern} (new hot set)")
    print(f"Decoy Rate:      {decoy_rate:.0%}")
    print(f"Decoy Pool:      {decoy_pool_size}")
    print()
    print(
        f"{'Policy':<8} | {'Phase 1 Hit':>11} | {'Phase 2 Hit':>11} | "
        f"{'Overall Hit':>11} | {'Retention':>9} | {'Evict Cost':>10} | "
        f"{'Quality':>8} | {'Alpha':>7}"
    )
    print("-" * 96)

    for policy_name, policy in policies:
        simulation = run_simulation(
            sequence_length=sequence_length,
            cache_limit=cache_limit,
            policy=policy,
            importance_fn=importance_fn,
            access_pattern_type=phase1_pattern,
            working_set_size=working_set_size,
            phase_boundary=phase_boundary,
            phase1_pattern=phase1_pattern,
            phase2_pattern=phase2_pattern,
            decoy_rate=decoy_rate,
            decoy_pool_size=decoy_pool_size,
        )
        phase1_hit = simulation["phase_hit_rates"]["phase_1"]
        phase2_hit = simulation["phase_hit_rates"]["phase_2"]
        overall_hit = simulation["cache_hit_rate"]
        metrics = simulation["metrics"]
        retention = metrics["useful_retention_score"]
        avg_evicted_cost = metrics["average_importance_evicted"]
        eviction_quality = metrics["eviction_quality"]
        diagnostics = simulation.get("policy_diagnostics", {})
        final_alpha = diagnostics.get("final_alpha", 0.0)
        print(
            f"{policy_name:<8} | {_format_ratio(phase1_hit):>11} | "
            f"{_format_ratio(phase2_hit):>11} | {_format_ratio(overall_hit):>11} | "
            f"{_format_ratio(retention):>9} | {avg_evicted_cost:>10.2f} | "
            f"{eviction_quality:>8.2f} | {final_alpha:>7.2f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
