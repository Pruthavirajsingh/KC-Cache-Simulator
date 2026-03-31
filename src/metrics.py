"""Metrics collection helpers for the KV Cache Lifecycle Simulator.

This module provides small helpers for evaluating how well a cache eviction
policy performed during a simulation run, including usefulness-based retention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Sequence

from cache import Token


@dataclass
class SimulationMetrics:
    """Container for simulation output metrics."""

    values: Dict[str, Any] = field(default_factory=dict)

    def record(self, name: str, value: Any) -> None:
        """Store a metric value."""
        self.values[name] = value


def calculate_average_cache_size(cache_size_over_time: Sequence[int]) -> float:
    """Return the average cache size observed during the simulation."""
    if not cache_size_over_time:
        return 0.0
    return sum(cache_size_over_time) / len(cache_size_over_time)


def calculate_importance_retained_score(tokens: Iterable[Token]) -> float:
    """Return the total importance score of the tokens kept in cache."""
    return sum(token.importance_score for token in tokens)


def calculate_average_importance(tokens: Sequence[Token]) -> float:
    """Return the average importance score for a token collection."""
    if not tokens:
        return 0.0
    return sum(token.importance_score for token in tokens) / len(tokens)


def calculate_cache_hit_rate(total_accesses: int, cache_hits: int) -> float:
    """Return the fraction of accesses that were cache hits."""
    if total_accesses <= 0:
        return 0.0
    return cache_hits / total_accesses


def calculate_importance_retained_ratio(
    active_tokens: Sequence[Token],
    evicted_tokens: Sequence[Token],
) -> float:
    """Return the share of total importance that remains in cache.

    The numerator is the summed importance of tokens still in cache, while the
    denominator is the summed importance of all tokens ever seen.
    """
    active_importance = sum(token.importance_score for token in active_tokens)
    evicted_importance = sum(token.importance_score for token in evicted_tokens)
    total_importance = active_importance + evicted_importance
    if total_importance <= 0.0:
        return 0.0
    return active_importance / total_importance


def calculate_eviction_quality(
    active_tokens: Sequence[Token],
    evicted_tokens: Sequence[Token],
) -> float:
    """Return how much more important kept tokens are than evicted tokens."""
    avg_kept = calculate_average_importance(active_tokens)
    avg_evicted = calculate_average_importance(evicted_tokens)
    return avg_kept - avg_evicted


def build_simulation_metrics(
    total_tokens_seen: int,
    tokens_evicted: int,
    cache_size_over_time: Sequence[int],
    final_tokens: Sequence[Token],
    evicted_tokens: Sequence[Token] | None = None,
    total_accesses: int = 0,
    cache_hits: int = 0,
    cache_misses: int = 0,
) -> Dict[str, Any]:
    """Build a compact metrics dictionary for a simulation result."""
    evicted_tokens = evicted_tokens or []
    useful_retention_score = calculate_importance_retained_ratio(
        active_tokens=final_tokens,
        evicted_tokens=evicted_tokens,
    )
    metrics = {
        "total_tokens_seen": total_tokens_seen,
        "tokens_evicted": tokens_evicted,
        "total_accesses": total_accesses,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_hit_rate": calculate_cache_hit_rate(total_accesses, cache_hits),
        "average_cache_size": calculate_average_cache_size(cache_size_over_time),
        "average_importance_kept": calculate_average_importance(final_tokens),
        "average_importance_evicted": calculate_average_importance(evicted_tokens),
        "eviction_quality": calculate_eviction_quality(final_tokens, evicted_tokens),
        "importance_retained_ratio": useful_retention_score,
        "useful_retention_score": useful_retention_score,
        "importance_retained_score": calculate_importance_retained_score(final_tokens),
    }
    return metrics
