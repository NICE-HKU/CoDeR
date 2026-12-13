from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

try:
    from llama_index.core import Document, Settings, VectorStoreIndex
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.core.retrievers import VectorIndexRetriever
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
except ImportError:  # pragma: no cover - optional dependency
    Document = Settings = VectorStoreIndex = SentenceSplitter = VectorIndexRetriever = HuggingFaceEmbedding = None

try:
    from transformers import AutoModel, AutoTokenizer
except Exception:  # pragma: no cover - optional dependency or broken binary wheel
    AutoModel = AutoTokenizer = None

from common import resolve_local_model_path

RankFn = Callable[[str], list[int]]


def _cosine_score(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((F.cosine_similarity(left.unsqueeze(0), right.unsqueeze(0), dim=1).item() + 1.0) / 2.0)


def build_nsir_ranker(
    corpus: list[dict],
    encoder_model_name: str,
    generator_model_name: str,
    api_key: str,
    base_url: str,
    device: str,
    retrieve_k: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    distortion_ratio: float,
    sinkhorn: bool,
    epsilon: float,
    stop_thr: float,
    num_itermax: int,
    wait_till_success: bool,
    cache_path: str | Path | None = None,
    request_timeout: float = 120.0,
    max_retries: int = 6,
    retry_base_delay: float = 1.0,
    retry_max_delay: float = 16.0,
    inter_request_delay: float = 0.5,
) -> RankFn:
    build_start = time.perf_counter()
    if any(item is None for item in (Document, Settings, VectorStoreIndex, SentenceSplitter, VectorIndexRetriever, HuggingFaceEmbedding)):
        raise ImportError(
            "llama_index is required for the NS-IR ranker. Install it with `pip install llama-index`."
        )
    if any(item is None for item in (AutoModel, AutoTokenizer)):
        raise ImportError(
            "transformers is required for the NS-IR ranker. Install or repair it before enabling NS-IR."
        )

    from utils.nsir_utils import (
        FolGenerationCache,
        _openai_client,
        doc2fol,
        query2fol,
        updated_embeddings,
    )

    resolved_encoder_model = resolve_local_model_path(encoder_model_name)
    Settings.embed_model = HuggingFaceEmbedding(model_name=resolved_encoder_model, device=device)

    doc_texts = []
    corpus_dict: dict[str, int] = {}
    for idx, row in enumerate(corpus):
        text = row["text"]
        doc_texts.append(text)
        corpus_dict[text] = idx

    # Store the original corpus index in node metadata so that text
    # normalisation performed by llama_index during indexing/retrieval
    # does not cause a KeyError when mapping node.text back to a doc_id.
    documents = [Document(text=text, metadata={"doc_idx": idx}) for idx, text in enumerate(doc_texts)]
    splitter = SentenceSplitter(chunk_size=1000000)
    index = VectorStoreIndex.from_documents(documents, transformations=[splitter])
    retriever = VectorIndexRetriever(index=index, similarity_top_k=retrieve_k)

    tokenizer = AutoTokenizer.from_pretrained(resolved_encoder_model)
    model = AutoModel.from_pretrained(resolved_encoder_model).to(device)
    model.eval()
    telemetry: dict[str, float | int] = {
        "request_count": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "api_tokens": 0,
        "api_cost_usd": 0.0,
    }
    client = _openai_client(api_key, base_url, request_timeout)
    args_namespace = SimpleNamespace(
        api_key=api_key,
        base_url=base_url,
        client=client,
        generator_model=generator_model_name,
        wait_till_success=wait_till_success,
        telemetry=telemetry,
        request_timeout=request_timeout,
        max_retries=max_retries,
        retry_base_delay=retry_base_delay,
        retry_max_delay=retry_max_delay,
        inter_request_delay=max(inter_request_delay, 0.0),
        _last_request_ts=0.0,
    )
    fol_cache = FolGenerationCache(cache_path)

    def rank(query: str) -> list[int]:
        start_time = time.perf_counter()
        telemetry["last_call_seconds"] = 0.0
        bge_nodes = retriever.retrieve(query)
        if len(bge_nodes) == 0:
            telemetry["last_call_seconds"] = time.perf_counter() - start_time
            return []

        reranked: list[tuple[int, float]] = []
        doc_reprs: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        doc_iterator = tqdm(bge_nodes, desc="NS-IR docs", leave=False, total=len(bge_nodes))

        def maybe_wait_for_next_request() -> None:
            delay = getattr(args_namespace, "inter_request_delay", 0.0)
            if delay <= 0.0:
                return
            last_request_ts = getattr(args_namespace, "_last_request_ts", 0.0)
            if last_request_ts <= 0.0:
                return
            elapsed = time.perf_counter() - last_request_ts
            remaining = delay - elapsed
            if remaining > 0.0:
                time.sleep(remaining)

        for node in doc_iterator:
            doc_text = node.text
            # Prefer metadata-based lookup (immune to text normalisation by
            # llama_index); fall back to the text-based dict for safety.
            if "doc_idx" in node.metadata:
                doc_id = node.metadata["doc_idx"]
            else:
                doc_id = corpus_dict[doc_text]
            maybe_wait_for_next_request()
            doc_premise = doc2fol(doc_text, args_namespace, cache=fol_cache)
            args_namespace._last_request_ts = time.perf_counter()
            doc_embedding, doc_word_embedding = updated_embeddings(
                model,
                tokenizer,
                doc_text,
                doc_premise,
                device=device,
                distortion_ratio=distortion_ratio,
                sinkhorn=sinkhorn,
                epsilon=epsilon,
                stop_thr=stop_thr,
                num_itermax=num_itermax,
            )
            doc_reprs.append((doc_id, doc_embedding, doc_word_embedding))

        maybe_wait_for_next_request()
        query_premise = query2fol(query, args_namespace, cache=fol_cache)
        args_namespace._last_request_ts = time.perf_counter()
        query_embedding, query_word_embedding = updated_embeddings(
            model,
            tokenizer,
            query,
            query_premise,
            device=device,
            distortion_ratio=distortion_ratio,
            sinkhorn=sinkhorn,
            epsilon=epsilon,
            stop_thr=stop_thr,
            num_itermax=num_itermax,
        )

        for idx, doc_embedding, doc_word_embedding in doc_reprs:
            score = _cosine_score(query_embedding, doc_embedding) + _cosine_score(query_word_embedding, doc_word_embedding)
            reranked.append((idx, score))

        reranked.sort(key=lambda item: item[1], reverse=True)
        telemetry["last_call_seconds"] = time.perf_counter() - start_time
        return [idx for idx, _ in reranked]

    rank.api_stats = telemetry
    rank.build_stats = {"build_time": time.perf_counter() - build_start}
    return rank
