# Calibration Notes

This project works best when the workload is more constrained than the cache.

## Suggested Settings

- Cache sizes: `50`, `100`
- Sequence lengths: `2000` to `5000`
- Workloads:
  - `uniform`
  - `recent_bias`
  - `random_sparse`
  - `phase_shift`
  - `adversarial`

## What To Watch

- If hit rate is too high across policies, the workload is too easy.
- If retention is high but hit rate is weak, the policy may be hoarding stale state.
- If adaptive switching is noisy, the controller is reacting to weak signals.

