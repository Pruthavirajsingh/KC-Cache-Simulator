# Project Overview

The KV Cache Lifecycle Simulator is a small systems project for exploring how
transformer KV cache policies behave under different workloads.

## Thesis

Optimizing for hit rate alone can produce misleading results. A policy can
look strong on raw hits while still evicting useful context.

## What Is Included

- workload simulation
- eviction policies
- importance scoring
- usefulness metrics
- adaptive policy experiments
- Streamlit dashboard

