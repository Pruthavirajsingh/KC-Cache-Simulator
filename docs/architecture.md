"""Architecture notes for the KV Cache Lifecycle Simulator.

This document explains the major modules and how data flows through the
experiment pipeline.
"""

# Architecture

## Pipeline

```text
scripts/run_simulation.py
    -> src/simulator.py
        -> src/cache.py
        -> src/importance.py
        -> src/policies.py
        -> src/metrics.py
```

## Module Roles

- `src/cache.py`
  - token model
  - KV cache state
- `src/importance.py`
  - importance scoring functions
- `src/policies.py`
  - eviction strategies
- `src/metrics.py`
  - hit-rate, retention, and eviction-quality metrics
- `src/simulator.py`
  - workload generation and simulation loop
- `app.py`
  - interactive dashboard for exploring results

## Design Goal

The system is intentionally split into small, composable modules so that
workloads, policies, and metrics can be changed independently.
