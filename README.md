# KV Cache Lifecycle Simulator

This project simulates KV cache behavior in transformer inference and compares eviction strategies under realistic, shifting workloads.

## Dashboard Preview

![KV Cache Strategy Explorer](docs/images/dashboard-overview.png)

The core takeaway is simple:

> Hit rate is not a sufficient objective for KV cache optimization.

Some policies maximize raw cache hits but evict useful context, while others preserve useful tokens better but do not always maximize hit rate. The simulator is designed to make those tradeoffs visible.

## What The Simulator Does

- Models tokens entering and leaving a KV cache
- Simulates repeated token access patterns
- Compares LRU, LFU, Random, and Adaptive eviction policies
- Tracks both performance and usefulness-oriented metrics
- Supports workload phase shifts and adversarial decoy accesses

## Architecture

```text
scripts/run_simulation.py
    -> runs experiments
    -> calls src/simulator.py
        -> creates tokens from src/cache.py
        -> applies access patterns
        -> computes importance via src/importance.py
        -> selects evictions via src/policies.py
        -> records metrics via src/metrics.py
```

### Main Modules

- `src/cache.py` - token model and KV cache state
- `src/policies.py` - LRU, LFU, Random, and Adaptive eviction policies
- `src/importance.py` - importance scoring functions
- `src/metrics.py` - hit rate, usefulness, and eviction quality metrics
- `src/simulator.py` - main simulation loop and workload generation
- `scripts/run_simulation.py` - experiment runner and CLI output

## How To Run

```bash
python scripts/run_simulation.py
```

For the interactive dashboard:

```bash
streamlit run app.py
```

The current CLI runs a phase-shift experiment with:

- a sparse hot-set phase
- a second phase with a different hot set
- decoy accesses from the old hot set
- LRU, LFU, Random, and Adaptive policies

The dashboard provides a faster way to explore the same system through:

- workload selection
- policy comparison tables
- hit rate, retention, and eviction-quality plots
- adaptive alpha and hit-rate timelines
- preset scenarios for instant story-mode exploration

## Documentation

- [docs/README.md](docs/README.md)
- [docs/architecture.md](docs/architecture.md)
- [docs/experiments.md](docs/experiments.md)
- Dashboard screenshots live in [docs/images/](docs/images/)
- Main dashboard preview: [docs/images/dashboard-overview.png](docs/images/dashboard-overview.png)

## Metrics

The simulator reports:

- `cache_hit_rate`
- `total_accesses`
- `cache_hits`
- `cache_misses`
- `importance_retained_ratio`
- `useful_retention_score`
- `average_importance_evicted`
- `average_importance_kept`
- `eviction_quality`
- `alpha_history` and adaptive policy diagnostics

## Key Findings

The experiments consistently showed that the best policy depends on the objective:

- `Random` can be competitive on hit rate, but it is usually poor on usefulness.
- `LFU` tends to preserve importance, but it can retain stale state under shifting workloads.
- `LRU` is a strong baseline and adapts reasonably well when recency matters.
- `Adaptive` becomes meaningful only when it is stable and cost-aware.

The most important result is that:

> Policies that maximize hit rate do not necessarily maximize useful memory retention.

That makes this simulator useful as a framework for studying tradeoffs in LLM inference memory management, not just as a cache benchmark.

## Experiment Summary

The current experiment suite includes:

- phase shifts between access patterns
- adversarial decoy accesses
- working-set pressure larger than cache size
- cost-aware adaptive eviction

The latest adversarial run showed a useful split between objectives:

- `Random` had the best hit rate in some cases, but poor eviction quality
- `LFU` retained usefulness but sacrificed hit rate
- `Adaptive` improved decision quality once it was made stable and cost-aware

## Project Status

The simulator is now in a good place for further analysis or presentation work. The next best step is usually not more tuning, but documenting the results and, if desired, adding plots for hit rate versus eviction quality.
