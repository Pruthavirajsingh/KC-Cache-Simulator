"""Cache data structures for the KV Cache Lifecycle Simulator.

This module defines the token model and the in-memory KV cache state used to
simulate tokens entering and leaving the cache over time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Token:
    """Represents a token observed during inference."""

    token_id: int
    position: int = 0
    timestamp: float = 0.0
    importance_score: float = 0.0
    access_count: int = 0
    last_access_time: float = 0.0

    def record_access(self, timestamp: float) -> None:
        """Record a token access at the provided timestamp."""
        self.access_count += 1
        self.last_access_time = timestamp


@dataclass
class KVCacheState:
    """Tracks the current simulated KV cache contents and state."""

    max_memory_tokens: int = 0
    current_tokens: List[Token] = field(default_factory=list)
    total_tokens_seen: int = 0

    def add_token(self, token: Token) -> None:
        """Add a token to the cache and evict old tokens if needed."""
        self.current_tokens.append(token)
        self.total_tokens_seen += 1
        self.evict_if_needed()

    def evict_if_needed(self) -> List[Token]:
        """Evict oldest tokens until the cache fits within the memory budget."""
        evicted_tokens: List[Token] = []

        if self.max_memory_tokens <= 0:
            evicted_tokens.extend(self.current_tokens)
            self.current_tokens.clear()
            return evicted_tokens

        while len(self.current_tokens) > self.max_memory_tokens:
            evicted_tokens.append(self.current_tokens.pop(0))

        return evicted_tokens

    def get_cache_size(self) -> int:
        """Return the current number of tokens in the cache."""
        return len(self.current_tokens)
