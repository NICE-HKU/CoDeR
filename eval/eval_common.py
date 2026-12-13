from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RankFn = Callable[[str], list[int]]

DEFAULT_MODELS = {
    "TopicEncoder": str(PROJECT_ROOT / "models" / "sentence-transformers_all-MiniLM-L6-v2"),
    "BGE": str(PROJECT_ROOT / "models" / "BAAI_bge-large-en-v1.5"),
    "Contriever": str(PROJECT_ROOT / "models" / "facebook_contriever"),
    "ConstraintEncoder": str(PROJECT_ROOT / "models" / "trained_bge_constraint_encoder"),
    "NSIR_Encoder": str(PROJECT_ROOT / "models" / "BAAI_bge-large-en-v1.5"),
    "NSIR_Generator": "gpt-4o",
    "HyDE_Generator": "gpt-4o",
}
BASE_URL = ""
NSIR_BASE_URL = BASE_URL
HYDE_BASE_URL = BASE_URL
METHOD_ORDER = (
    "BM25",
    "BGE",
    "Contriever",
    "CoDeR",
    "NS-IR",
    "HyDE",
)
TARGET_CATEGORIES = ("antonym", "negation", "exclusion")
K_VALUES = (1, 2, 3, 5, 10)
PRIMARY_K = 5
BEIR_K_VALUES = (5, 10)
CONSTRAINT_K_VALUES = (1, 2, 3, 5, 10)


def resolve_method_filter(
    include_methods: list[str] | None,
    exclude_methods: list[str] | None,
    allowed_methods: tuple[str, ...],
) -> set[str]:
    allowed_set = set(allowed_methods)
    if include_methods:
        included = set(include_methods)
        unknown = sorted(included - allowed_set)
        if unknown:
            raise ValueError(f"Unknown methods requested via --include-methods: {', '.join(unknown)}")
        filtered = [method for method in allowed_methods if method in included]
    else:
        filtered = list(allowed_methods)

    if exclude_methods:
        excluded = set(exclude_methods)
        unknown = sorted(excluded - allowed_set)
        if unknown:
            raise ValueError(f"Unknown methods requested via --exclude-methods: {', '.join(unknown)}")
        filtered = [method for method in filtered if method not in excluded]

    if not filtered:
        raise ValueError("No methods remain after applying --include-methods/--exclude-methods.")
    return set(filtered)


def wants_method(method_filter: set[str] | None, method_name: str) -> bool:
    return method_filter is None or method_name in method_filter


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def median(values: list[float]) -> float:
    return float(np.median(values)) if values else 0.0


def violation_at_k(ranked_doc_ids: list[str], violating_ids: set[str], k: int) -> float:
    topk = ranked_doc_ids[:k]
    if not topk:
        return 0.0
    return float(any(doc_id in violating_ids for doc_id in topk))


def first_violating_rank(ranked_doc_ids: list[str], violating_ids: set[str], max_k: int) -> int:
    for rank, doc_id in enumerate(ranked_doc_ids[:max_k], start=1):
        if doc_id in violating_ids:
            return rank
    return max_k + 1


def method_api_stats(rank_fn) -> dict[str, float | int]:
    stats = getattr(rank_fn, "api_stats", None)
    if not isinstance(stats, dict):
        return {
            "request_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "api_tokens": 0,
            "api_cost_usd": 0.0,
        }
    return {
        "request_count": int(stats.get("request_count", 0) or 0),
        "prompt_tokens": int(stats.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(stats.get("completion_tokens", 0) or 0),
        "total_tokens": int(stats.get("total_tokens", 0) or 0),
        "api_tokens": int(stats.get("api_tokens", 0) or 0),
        "api_cost_usd": float(stats.get("api_cost_usd", 0.0) or 0.0),
    }


def method_build_stats(rank_fn) -> dict[str, float]:
    stats = getattr(rank_fn, "build_stats", None)
    if not isinstance(stats, dict):
        return {"build_time": 0.0}
    return {
        "build_time": float(stats.get("build_time", 0.0) or 0.0),
    }
