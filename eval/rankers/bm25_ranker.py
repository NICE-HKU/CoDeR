from __future__ import annotations

from typing import Callable

from .core import build_bm25_ranker as _build_bm25_ranker

RankFn = Callable[[str], list[int]]


def build_bm25_ranker(corpus: list[dict]) -> RankFn:
    return _build_bm25_ranker(corpus)
