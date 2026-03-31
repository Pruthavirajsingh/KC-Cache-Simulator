"""Importance scoring abstractions for KV cache simulation.

This module defines pluggable importance scoring functions that reflect actual
token usage patterns, including recency, frequency, access-based weighting, and
weighted combinations of these signals.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from cache import KVCacheState
from cache import Token


class ImportanceFunction(ABC):
    """Base class for token importance estimators."""

    @abstractmethod
    def compute_importance(self, token: Token, cache_state: KVCacheState) -> float:
        """Return an importance score for the provided token."""

    def update_token_importance(
        self, token: Token, cache_state: KVCacheState
    ) -> float:
        """Compute and store the token importance score."""
        token.importance_score = self.compute_importance(token, cache_state)
        return token.importance_score

    def update_cache_importance(self, cache_state: KVCacheState) -> List[Token]:
        """Update importance scores for all tokens currently in the cache."""
        for token in cache_state.current_tokens:
            self.update_token_importance(token, cache_state)
        return cache_state.current_tokens

    def maybe_refresh_cache_importance(
        self,
        cache_state: KVCacheState,
        step: int,
        refresh_interval: int = 1,
    ) -> List[Token]:
        """Recompute importance on a periodic schedule.

        A refresh interval of 1 updates scores every step, while larger values
        reduce the recomputation frequency.
        """
        if refresh_interval <= 0:
            refresh_interval = 1
        if step % refresh_interval == 0:
            return self.update_cache_importance(cache_state)
        return cache_state.current_tokens


class RecencyImportance(ImportanceFunction):
    """Assign higher importance to tokens that were accessed more recently."""

    def compute_importance(self, token: Token, cache_state: KVCacheState) -> float:
        if token.last_access_time <= 0.0:
            return 0.0

        latest_access_time = max(
            (current.last_access_time for current in cache_state.current_tokens),
            default=token.last_access_time,
        )
        age = max(0.0, latest_access_time - token.last_access_time)
        return 1.0 / (1.0 + age)


class FrequencyImportance(ImportanceFunction):
    """Assign higher importance to tokens that have been accessed more often."""

    def compute_importance(self, token: Token, cache_state: KVCacheState) -> float:
        return float(token.access_count)


class AccessBasedImportance(ImportanceFunction):
    """Assign importance based on normalized access count."""

    def compute_importance(self, token: Token, cache_state: KVCacheState) -> float:
        max_access_count = max(
            (current.access_count for current in cache_state.current_tokens),
            default=0,
        )
        if max_access_count <= 0:
            return 0.0
        return token.access_count / max_access_count


class PositionImportance(ImportanceFunction):
    """Assign importance based on token position in the sequence."""

    def compute_importance(self, token: Token, cache_state: KVCacheState) -> float:
        if token.position < 0:
            return 0.0

        # Earlier positions receive a slightly higher weight.
        return 1.0 / (1.0 + token.position)


class WeightedImportance(ImportanceFunction):
    """Combine recency and frequency into one importance score."""

    def __init__(self, w1: float = 0.5, w2: float = 0.5) -> None:
        self.w1 = w1
        self.w2 = w2
        self._recency = RecencyImportance()
        self._frequency = FrequencyImportance()

    def compute_importance(self, token: Token, cache_state: KVCacheState) -> float:
        recency_score = self._recency.compute_importance(token, cache_state)
        frequency_score = self._frequency.compute_importance(token, cache_state)
        return (self.w1 * recency_score) + (self.w2 * frequency_score)

