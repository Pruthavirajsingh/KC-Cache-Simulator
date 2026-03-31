# Architecture Diagram

```text
scripts/run_simulation.py
    -> src/simulator.py
        -> src/cache.py
        -> src/importance.py
        -> src/policies.py
        -> src/metrics.py
    -> docs/
    -> app.py
```

## Notes

- `cache.py` owns the token and cache state.
- `simulator.py` owns workload generation and bookkeeping.
- `policies.py` decides what to evict.
- `importance.py` scores token usefulness.
- `metrics.py` summarizes what happened.
- `app.py` turns the results into an interactive dashboard.

