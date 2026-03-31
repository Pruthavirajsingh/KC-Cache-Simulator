"""Eviction policy abstractions for KV cache simulation.

This module defines simple eviction strategies that choose which tokens should
be removed from the cache when memory pressure requires cleanup.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import log2
import random
from typing import Any, Deque, Dict, List, Optional
from collections import Counter

from cache import KVCacheState
from cache import Token


class EvictionPolicy(ABC):
    """Base class for all cache eviction policies."""

    @abstractmethod
    def select_tokens_to_evict(self, cache_state: KVCacheState) -> List[Token]:
        """Return the tokens that should be removed from the cache."""

    def observe_access(self, token_id: int, hit: bool) -> None:
        """Observe an access outcome. Default policies ignore access history."""

    def update_adaptation(self, step: Optional[int] = None) -> None:
        """Update internal adaptive state if needed."""


class LRUPolicy(EvictionPolicy):
    """Evict the least recently used tokens first."""

    def select_tokens_to_evict(self, cache_state: KVCacheState) -> List[Token]:
        overflow = len(cache_state.current_tokens) - cache_state.max_memory_tokens
        if overflow <= 0:
            return []

        ordered_tokens = sorted(
            cache_state.current_tokens,
            key=lambda token: getattr(token, "last_access_time", 0.0),
        )
        return ordered_tokens[:overflow]


class LFUPolicy(EvictionPolicy):
    """Evict the least frequently used tokens first."""

    def select_tokens_to_evict(self, cache_state: KVCacheState) -> List[Token]:
        overflow = len(cache_state.current_tokens) - cache_state.max_memory_tokens
        if overflow <= 0:
            return []

        ordered_tokens = sorted(
            cache_state.current_tokens,
            key=lambda token: (
                getattr(token, "access_count", 0),
                getattr(token, "last_access_time", 0.0),
            ),
        )
        return ordered_tokens[:overflow]


class RandomPolicy(EvictionPolicy):
    """Evict a random set of tokens when cleanup is needed."""

    def select_tokens_to_evict(self, cache_state: KVCacheState) -> List[Token]:
        overflow = len(cache_state.current_tokens) - cache_state.max_memory_tokens
        if overflow <= 0:
            return []

        return random.sample(cache_state.current_tokens, k=overflow)


@dataclass
class AdaptivePolicy(EvictionPolicy):
    """Cost-aware adaptive policy with continuous alpha updates."""

    short_window_size: int = 20
    long_window_size: int = 80
    alpha: float = 0.5
    alpha_ema: float = 0.85
    signal_gain: float = 0.85
    entropy_gain: float = 0.20
    lambda_cost: float = 0.35
    min_alpha: float = 0.05
    max_alpha: float = 0.95
    alpha_step: float = 0.05
    alpha_history: List[float] = field(default_factory=list)
    evicted_cost_history: List[float] = field(default_factory=list)
    signal_history: List[Dict[str, Any]] = field(default_factory=list)
    recent_hits: List[bool] = field(default_factory=list)
    recent_access_ids: List[int] = field(default_factory=list)

    def observe_access(self, token_id: int, hit: bool) -> None:
        """Record an access result into the sliding window."""
        self.recent_hits.append(hit)
        self.recent_access_ids.append(token_id)
        self._trim_window()

    def update_adaptation(self, step: Optional[int] = None) -> None:
        """Adjust alpha using smoothed hit-rate and entropy signals."""
        if not self.recent_hits:
            return

        short_hit_rate = self._window_mean(self.recent_hits, self.short_window_size)
        long_hit_rate = self._window_mean(self.recent_hits, self.long_window_size)
        access_entropy = self._calculate_access_entropy()
        delta = short_hit_rate - long_hit_rate

        # Positive delta means recent accesses are outperforming the longer trend,
        # which usually favors recency-heavy eviction. Negative delta leans toward
        # frequency-heavy retention of persistent hot tokens.
        target_alpha = 0.5 + (self.signal_gain * (-delta)) + (
            self.entropy_gain * (access_entropy - 0.5)
        )
        target_alpha = max(self.min_alpha, min(self.max_alpha, target_alpha))

        self.alpha = (
            (self.alpha_ema * self.alpha) + ((1.0 - self.alpha_ema) * target_alpha)
        )
        self.alpha = max(self.min_alpha, min(self.max_alpha, self.alpha))
        self.alpha_history.append(self.alpha)
        self.signal_history.append(
            {
                "step": step,
                "short_hit_rate": short_hit_rate,
                "long_hit_rate": long_hit_rate,
                "delta": delta,
                "access_entropy": access_entropy,
                "target_alpha": target_alpha,
                "alpha": self.alpha,
            }
        )

    def select_tokens_to_evict(self, cache_state: KVCacheState) -> List[Token]:
        overflow = len(cache_state.current_tokens) - cache_state.max_memory_tokens
        if overflow <= 0:
            return []

        scored_tokens = sorted(
            cache_state.current_tokens,
            key=self._cost_aware_score_key(cache_state),
        )
        evicted = scored_tokens[:overflow]
        if evicted:
            average_cost = sum(token.importance_score for token in evicted) / len(evicted)
            self.evicted_cost_history.append(average_cost)
        return evicted

    def _cost_aware_score_key(self, cache_state: KVCacheState):
        max_access_count = max(
            (token.access_count for token in cache_state.current_tokens),
            default=0,
        )
        latest_access_time = max(
            (token.last_access_time for token in cache_state.current_tokens),
            default=0.0,
        )

        def score(token: Token):
            if latest_access_time <= 0.0:
                recency_score = 0.0
            else:
                age = max(0.0, latest_access_time - token.last_access_time)
                recency_score = 1.0 / (1.0 + age)

            frequency_score = (
                token.access_count / max_access_count if max_access_count > 0 else 0.0
            )
            blended = (self.alpha * recency_score) + ((1.0 - self.alpha) * frequency_score)
            eviction_cost = token.importance_score
            utility = blended - (self.lambda_cost * eviction_cost)
            return (utility, token.importance_score, token.last_access_time, token.access_count)

        return score

    def _trim_window(self) -> None:
        """Keep the sliding window bounded."""
        max_window = max(self.short_window_size, self.long_window_size)
        if len(self.recent_hits) > max_window:
            excess = len(self.recent_hits) - max_window
            del self.recent_hits[:excess]
        if len(self.recent_access_ids) > max_window:
            excess = len(self.recent_access_ids) - max_window
            del self.recent_access_ids[:excess]

    @staticmethod
    def _window_mean(values: List[bool], window_size: int) -> float:
        """Compute the mean hit rate over the most recent window."""
        if not values:
            return 0.0
        window = values[-window_size:]
        return sum(window) / len(window)

    def _calculate_access_entropy(self) -> float:
        """Compute normalized entropy over the recent access distribution."""
        if len(self.recent_access_ids) < 2:
            return 0.0

        counts = Counter(self.recent_access_ids)
        total = sum(counts.values())
        if total <= 0:
            return 0.0

        entropy = 0.0
        for count in counts.values():
            probability = count / total
            entropy -= probability * log2(probability)

        max_entropy = log2(len(counts)) if len(counts) > 1 else 1.0
        if max_entropy <= 0.0:
            return 0.0
        return entropy / max_entropy
