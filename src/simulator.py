"""Top-level simulation orchestration for the KV cache lifecycle project.

This module coordinates token generation, importance scoring, cache growth, and
policy-driven eviction for a simple KV cache lifecycle simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any, Dict, List, Optional, Sequence

from cache import KVCacheState
from cache import Token
from importance import ImportanceFunction
from policies import EvictionPolicy
from metrics import SimulationMetrics
from metrics import build_simulation_metrics


@dataclass
class Simulator:
    """Small convenience wrapper around the simulation function."""

    cache_state: KVCacheState = field(default_factory=KVCacheState)
    metrics: SimulationMetrics = field(default_factory=SimulationMetrics)
    config: Dict[str, Any] = field(default_factory=dict)

    def run(
        self,
        sequence_length: int = 0,
        cache_limit: int = 0,
        policy: Optional[EvictionPolicy] = None,
        importance_fn: Optional[ImportanceFunction] = None,
        access_pattern_type: str = "uniform",
        working_set_size: Optional[int] = None,
        phase_boundary: Optional[int] = None,
        phase1_pattern: Optional[str] = None,
        phase2_pattern: Optional[str] = None,
        decoy_rate: float = 0.0,
        decoy_pool_size: int = 0,
        debug_mode: bool = False,
    ) -> Dict[str, Any]:
        """Run a simulation and return structured results."""
        return run_simulation(
            sequence_length,
            cache_limit,
            policy,
            importance_fn,
            access_pattern_type=access_pattern_type,
            working_set_size=working_set_size,
            phase_boundary=phase_boundary,
            phase1_pattern=phase1_pattern,
            phase2_pattern=phase2_pattern,
            decoy_rate=decoy_rate,
            decoy_pool_size=decoy_pool_size,
            debug_mode=debug_mode,
        )


def create_simulator(config: Optional[Dict[str, Any]] = None) -> Simulator:
    """Create a simulator instance from a configuration dictionary."""
    return Simulator(config=config or {})


def run_simulation(
    sequence_length: int,
    cache_limit: int,
    policy: Optional[EvictionPolicy],
    importance_fn: Optional[ImportanceFunction],
    access_pattern_type: str = "uniform",
    working_set_size: Optional[int] = None,
    phase_boundary: Optional[int] = None,
    phase1_pattern: Optional[str] = None,
    phase2_pattern: Optional[str] = None,
    decoy_rate: float = 0.0,
    decoy_pool_size: int = 0,
    debug_mode: bool = False,
) -> Dict[str, Any]:
    """Run a token-by-token KV cache lifecycle simulation.

    The loop creates one token at a time, updates the cache, then simulates
    accesses against the live cache with a small chance of hitting evicted
    tokens to model misses.
    """

    cache_state = KVCacheState(max_memory_tokens=cache_limit)
    working_set_size = _normalize_working_set_size(cache_limit, working_set_size)
    cache_size_over_time: List[int] = []
    evicted_tokens: List[Token] = []
    evicted_token_ids: List[int] = []
    total_accesses = 0
    cache_hits = 0
    cache_misses = 0
    seen_token_ids: List[int] = []
    hit_rate_over_time: List[float] = []
    phase1_pattern = phase1_pattern or access_pattern_type
    phase2_pattern = phase2_pattern or access_pattern_type
    decoy_pool_size = max(0, decoy_pool_size)
    decoy_rate = max(0.0, min(1.0, decoy_rate))
    phase1_hot_ids: List[int] = []
    phase_stats = {
        "phase_1": {"total_accesses": 0, "cache_hits": 0, "cache_misses": 0},
        "phase_2": {"total_accesses": 0, "cache_hits": 0, "cache_misses": 0},
    }

    for position in range(sequence_length):
        current_phase = _resolve_phase(position, phase_boundary)
        current_pattern = (
            phase1_pattern if current_phase == "phase_1" else phase2_pattern
        )
        if current_phase == "phase_2" and not phase1_hot_ids and decoy_pool_size > 0:
            phase1_hot_ids = _select_top_accessed_token_ids(
                cache_state.current_tokens,
                top_k=decoy_pool_size,
            )
        token = Token(
            token_id=position,
            position=position,
            timestamp=float(position),
        )

        if importance_fn is not None:
            importance_fn.update_token_importance(token, cache_state)

        cache_state.current_tokens.append(token)
        cache_state.total_tokens_seen += 1
        seen_token_ids.append(token.token_id)

        active_token_ids = [current.token_id for current in cache_state.current_tokens]
        working_set_token_ids = seen_token_ids[-working_set_size:]
        access_targets = _select_access_targets(
            active_token_ids=active_token_ids,
            working_set_token_ids=working_set_token_ids,
            evicted_token_ids=evicted_token_ids,
            decoy_token_ids=phase1_hot_ids if current_phase == "phase_2" else [],
            access_pattern_type=current_pattern,
            cache_limit=cache_limit,
            working_set_size=working_set_size,
            decoy_rate=decoy_rate if current_phase == "phase_2" else 0.0,
        )
        access_stats = _apply_accesses(
            cache_state=cache_state,
            access_targets=access_targets,
            timestamp=float(position),
            policy=policy,
        )
        total_accesses += access_stats["total_accesses"]
        cache_hits += access_stats["cache_hits"]
        cache_misses += access_stats["cache_misses"]
        _accumulate_phase_stats(phase_stats[current_phase], access_stats)
        hit_rate_over_time.append(0.0 if total_accesses <= 0 else cache_hits / total_accesses)

        if policy is not None:
            policy.update_adaptation(step=position)

        if importance_fn is not None:
            importance_fn.maybe_refresh_cache_importance(
                cache_state,
                step=position,
                refresh_interval=max(1, cache_limit // 50),
            )

        if len(cache_state.current_tokens) > cache_limit:
            if policy is not None:
                tokens_to_evict = policy.select_tokens_to_evict(cache_state)
                for token_to_remove in tokens_to_evict:
                    if token_to_remove in cache_state.current_tokens:
                        cache_state.current_tokens.remove(token_to_remove)
                        evicted_tokens.append(token_to_remove)
                        evicted_token_ids.append(token_to_remove.token_id)
            else:
                tokens_to_evict = cache_state.evict_if_needed()
                evicted_tokens.extend(tokens_to_evict)
                evicted_token_ids.extend(token.token_id for token in tokens_to_evict)

        if debug_mode:
            _debug_access_trace(
                step=position,
                phase=current_phase,
                access_pattern_type=current_pattern,
                active_token_ids=active_token_ids,
                access_targets=access_targets,
                cache_hits=access_stats["cache_hits"],
                cache_misses=access_stats["cache_misses"],
            )

        cache_size_over_time.append(cache_state.get_cache_size())

    return {
        "sequence_length": sequence_length,
        "cache_limit": cache_limit,
        "access_pattern_type": access_pattern_type,
        "phase_boundary": phase_boundary,
        "phase_1_pattern": phase1_pattern if phase_boundary is not None else access_pattern_type,
        "phase_2_pattern": phase2_pattern if phase_boundary is not None else None,
        "decoy_rate": decoy_rate,
        "decoy_pool_size": decoy_pool_size,
        "working_set_size": working_set_size,
        "total_tokens_seen": cache_state.total_tokens_seen,
        "total_evictions": len(evicted_tokens),
        "total_accesses": total_accesses,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_hit_rate": 0.0 if total_accesses <= 0 else cache_hits / total_accesses,
        "hit_rate_over_time": hit_rate_over_time,
        "phase_stats": phase_stats,
        "phase_hit_rates": {
            phase_name: 0.0 if stats["total_accesses"] <= 0 else stats["cache_hits"] / stats["total_accesses"]
            for phase_name, stats in phase_stats.items()
        },
        "cache_size_over_time": cache_size_over_time,
        "final_cache_size": cache_state.get_cache_size(),
        "final_cache_tokens": list(cache_state.current_tokens),
        "evicted_tokens": evicted_tokens,
        "metrics": build_simulation_metrics(
            total_tokens_seen=cache_state.total_tokens_seen,
            tokens_evicted=len(evicted_tokens),
            cache_size_over_time=cache_size_over_time,
            final_tokens=cache_state.current_tokens,
            evicted_tokens=evicted_tokens,
            total_accesses=total_accesses,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
        ),
        "policy_diagnostics": _extract_policy_diagnostics(policy),
    }


def _select_access_targets(
    active_token_ids: Sequence[int],
    working_set_token_ids: Sequence[int],
    evicted_token_ids: Sequence[int],
    decoy_token_ids: Sequence[int],
    access_pattern_type: str,
    cache_limit: int,
    working_set_size: int,
    decoy_rate: float,
) -> List[int]:
    """Select token ids to access based on the requested pattern."""
    if not active_token_ids and not working_set_token_ids and not evicted_token_ids:
        return []

    if not active_token_ids:
        return _sample_evicted_misses(evicted_token_ids, max_misses=2)

    if access_pattern_type == "recent_bias":
        return _select_recent_bias_targets(
            active_token_ids,
            working_set_token_ids,
            evicted_token_ids,
            decoy_token_ids,
            cache_limit,
            working_set_size,
            decoy_rate,
        )
    if access_pattern_type == "random_sparse":
        return _select_random_sparse_targets(
            active_token_ids,
            working_set_token_ids,
            evicted_token_ids,
            decoy_token_ids,
            cache_limit,
            working_set_size,
            decoy_rate,
        )
    return _select_uniform_targets(
        active_token_ids,
        working_set_token_ids,
        evicted_token_ids,
        decoy_token_ids,
        cache_limit,
        working_set_size,
        decoy_rate,
    )


def _select_uniform_targets(
    active_token_ids: Sequence[int],
    working_set_token_ids: Sequence[int],
    evicted_token_ids: Sequence[int],
    decoy_token_ids: Sequence[int],
    cache_limit: int,
    working_set_size: int,
    decoy_rate: float,
) -> List[int]:
    """Select a cache-heavy uniform sample with a few misses."""
    if not active_token_ids:
        return []

    access_count = _calculate_access_count(cache_limit, working_set_size, pattern="uniform")
    cache_bias_count = max(1, int(access_count * 0.8))
    targets = _sample_from_pool(active_token_ids, cache_bias_count)
    targets.extend(
        _sample_from_pool(
            working_set_token_ids,
            access_count - cache_bias_count,
        )
    )
    targets.extend(_sample_evicted_misses(evicted_token_ids, max_misses=2))
    targets.extend(_sample_decoys(decoy_token_ids, decoy_rate))
    return targets


def _select_recent_bias_targets(
    active_token_ids: Sequence[int],
    working_set_token_ids: Sequence[int],
    evicted_token_ids: Sequence[int],
    decoy_token_ids: Sequence[int],
    cache_limit: int,
    working_set_size: int,
    decoy_rate: float,
) -> List[int]:
    """Select access targets with a strong bias toward the newest cache entries."""
    if not active_token_ids:
        return []

    recent_window_size = min(len(active_token_ids), max(5, len(active_token_ids) // 4))
    recent_window = list(active_token_ids)[-recent_window_size:]
    access_count = _calculate_access_count(cache_limit, working_set_size, pattern="recent_bias")
    recent_hit_count = max(1, int(access_count * 0.85))
    targets = _sample_weighted_from_recent(recent_window, recent_hit_count)
    targets.extend(
        _sample_from_pool(
            working_set_token_ids,
            access_count - recent_hit_count,
        )
    )
    targets.extend(_sample_evicted_misses(evicted_token_ids, max_misses=1))
    targets.extend(_sample_decoys(decoy_token_ids, decoy_rate))
    return targets


def _select_random_sparse_targets(
    active_token_ids: Sequence[int],
    working_set_token_ids: Sequence[int],
    evicted_token_ids: Sequence[int],
    decoy_token_ids: Sequence[int],
    cache_limit: int,
    working_set_size: int,
    decoy_rate: float,
) -> List[int]:
    """Select a small hot set and access it repeatedly."""
    if not active_token_ids:
        return []

    access_count = _calculate_access_count(cache_limit, working_set_size, pattern="random_sparse")
    hot_set_size = min(len(active_token_ids), random.randint(1, 3))
    hot_pool = list(active_token_ids[-max(1, len(active_token_ids) // 3) :]) or list(active_token_ids)
    hot_tokens = random.sample(hot_pool, k=min(hot_set_size, len(hot_pool)))
    targets: List[int] = []
    for hot_token_id in hot_tokens:
        repeat_count = random.randint(3, 8)
        targets.extend([hot_token_id] * repeat_count)

    while len(targets) < access_count:
        if working_set_token_ids and random.random() < 0.6:
            targets.append(random.choice(list(working_set_token_ids)))
        else:
            targets.append(random.choice(list(active_token_ids)))

    targets.extend(_sample_evicted_misses(evicted_token_ids, max_misses=2))
    targets.extend(_sample_decoys(decoy_token_ids, decoy_rate))
    return targets


def _calculate_access_count(
    cache_limit: int,
    working_set_size: int,
    pattern: str,
) -> int:
    """Scale access pressure with the working set size."""
    base = max(4, working_set_size // max(1, cache_limit // 4))
    if pattern == "random_sparse":
        base = int(base * 1.2)
    elif pattern == "recent_bias":
        base = int(base * 1.1)
    return min(20, max(4, base))


def _sample_from_pool(pool: Sequence[int], count: int) -> List[int]:
    """Sample unique tokens from a pool when possible."""
    if not pool or count <= 0:
        return []
    count = min(count, len(pool))
    return random.sample(list(pool), k=count)


def _sample_weighted_from_recent(recent_window: Sequence[int], count: int) -> List[int]:
    """Sample repeatedly from a recent window using recency weights."""
    if not recent_window or count <= 0:
        return []

    weights = list(range(1, len(recent_window) + 1))
    return [
        random.choices(list(recent_window), weights=weights, k=1)[0]
        for _ in range(count)
    ]


def _sample_evicted_misses(
    evicted_token_ids: Sequence[int],
    max_misses: int,
) -> List[int]:
    """Occasionally sample from evicted tokens to simulate cache misses."""
    if not evicted_token_ids or max_misses <= 0:
        return []

    if random.random() > 0.15:
        return []

    miss_count = min(max_misses, len(evicted_token_ids))
    return random.sample(list(evicted_token_ids), k=miss_count)


def _sample_decoys(decoy_token_ids: Sequence[int], decoy_rate: float) -> List[int]:
    """Occasionally inject old hot tokens to confuse recency-based policies."""
    if not decoy_token_ids or decoy_rate <= 0.0:
        return []
    if random.random() > decoy_rate:
        return []
    return [random.choice(list(decoy_token_ids))]


def _normalize_working_set_size(
    cache_limit: int,
    working_set_size: Optional[int],
) -> int:
    """Ensure the working set is larger than the cache."""
    default_working_set = max(cache_limit * 4, cache_limit + 50)
    normalized = working_set_size if working_set_size is not None else default_working_set
    return max(cache_limit + 1, normalized)


def _apply_accesses(
    cache_state: KVCacheState,
    access_targets: Sequence[int],
    timestamp: float,
    policy: Optional[EvictionPolicy] = None,
) -> Dict[str, int]:
    """Apply the selected accesses and classify them as hits or misses."""
    stats = {"total_accesses": 0, "cache_hits": 0, "cache_misses": 0}

    for token_id in access_targets:
        stats["total_accesses"] += 1
        token = _find_token_in_cache(cache_state, token_id)
        hit = token is not None
        if policy is not None:
            policy.observe_access(token_id, hit)
        if not hit:
            stats["cache_misses"] += 1
            continue

        stats["cache_hits"] += 1
        token.record_access(timestamp)

    return stats


def _debug_access_trace(
    step: int,
    phase: str,
    access_pattern_type: str,
    active_token_ids: Sequence[int],
    access_targets: Sequence[int],
    cache_hits: int,
    cache_misses: int,
) -> None:
    """Print a compact debug trace for sampled accesses."""
    active_preview = list(active_token_ids[:10])
    access_preview = list(access_targets[:10])
    print(
        f"[step {step:04d}] phase={phase} pattern={access_pattern_type} "
        f"cache={active_preview} accesses={access_preview} "
        f"hits={cache_hits} misses={cache_misses}"
    )


def _resolve_phase(step: int, phase_boundary: Optional[int]) -> str:
    """Return the active phase for the current step."""
    if phase_boundary is None:
        return "phase_1"
    return "phase_1" if step < phase_boundary else "phase_2"


def _accumulate_phase_stats(target: Dict[str, int], source: Dict[str, int]) -> None:
    """Accumulate access counts into a phase-level stats bucket."""
    target["total_accesses"] += source["total_accesses"]
    target["cache_hits"] += source["cache_hits"]
    target["cache_misses"] += source["cache_misses"]


def _find_token_in_cache(cache_state: KVCacheState, token_id: int) -> Optional[Token]:
    """Find a token in the cache by token id."""
    for token in cache_state.current_tokens:
        if token.token_id == token_id:
            return token
    return None


def _extract_policy_diagnostics(policy: Optional[EvictionPolicy]) -> Dict[str, Any]:
    """Return adaptive-policy diagnostics when available."""
    if policy is None:
        return {}

    diagnostics: Dict[str, Any] = {}
    if hasattr(policy, "alpha_history"):
        diagnostics["alpha_history"] = list(getattr(policy, "alpha_history"))
    if hasattr(policy, "signal_history"):
        diagnostics["signal_history"] = list(getattr(policy, "signal_history"))
    if hasattr(policy, "evicted_cost_history"):
        diagnostics["evicted_cost_history"] = list(getattr(policy, "evicted_cost_history"))
    if hasattr(policy, "alpha"):
        diagnostics["final_alpha"] = getattr(policy, "alpha")
    return diagnostics


def _select_top_accessed_token_ids(tokens: Sequence[Token], top_k: int) -> List[int]:
    """Select the most frequently accessed tokens to use as decoys."""
    if top_k <= 0 or not tokens:
        return []

    ordered_tokens = sorted(
        tokens,
        key=lambda token: (token.access_count, token.last_access_time),
        reverse=True,
    )
    return [token.token_id for token in ordered_tokens[:top_k]]
