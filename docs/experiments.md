"""Experiment summary for the KV Cache Lifecycle Simulator.

This file captures the main workload scenarios and the qualitative takeaways
from running the simulator.
"""

# Experiments

## Scenarios

- Baseline (`uniform`)
- Recency Dominated (`recent_bias`)
- Sparse Workload (`random_sparse`)
- Phase Shift (`phase_shift`)
- Adversarial (`adversarial`)

## Policies

- LRU
- LFU
- Random
- Adaptive

## Metrics

- Hit Rate
- Useful Retention
- Eviction Quality
- Average Eviction Cost

## Key Findings

- Hit rate is not a sufficient objective for KV cache optimization.
- Random eviction can look good on hit rate while evicting useful tokens.
- LFU can preserve history while failing under workload shifts.
- Cost-aware adaptive eviction improves decision quality, even when it does not dominate raw hit rate.

## Reading the Dashboard

1. Use the preset buttons to jump directly into the main scenarios.
1. Compare the metrics table first to identify the tradeoff between hit rate, retention, and eviction quality.
1. Inspect the hit-rate versus retention scatter plot to see which policies optimize one objective at the expense of the other.
1. Check the eviction-quality bar chart to see whether a policy tends to evict less useful tokens.
1. Look at the adaptive timeline last, because it shows whether the controller is stable or oscillating over time.

## Dashboard Screenshot

Add a screenshot of the dashboard to `docs/images/` when you capture the final UI. A good filename is:

- `docs/images/dashboard-overview.png`

![Dashboard Overview](images/dashboard-overview.png)

The screenshot should ideally show:

- one preset selected
- the insight box at the top
- the policy comparison table
- at least one chart
- the adaptive timeline if available
