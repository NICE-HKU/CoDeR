from __future__ import annotations

from typing import Callable

from .core import build_dense_ranker

RankFn = Callable[[str], list[int]]


def build_bge_ranker(
    model_name: str,
    corpus: list[dict],
    device: str | None = None,
    batch_size: int = 512,
    use_fp16: bool = False,
) -> RankFn:
    return build_dense_ranker(
        model_name,
        corpus,
        query_prefix="Represent this sentence for searching relevant passages: ",
        device=device,
        batch_size=batch_size,
        use_fp16=use_fp16,
    )
