from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from utils.data_loader import GenericDataLoader


def _load_query_extra_fields(query_file: str | Path) -> dict[str, dict]:
    """Read query_id → {category, constraint_satisfying_doc_ids, constraint_violating_doc_ids}
    directly from the JSONL query file, if those fields are present."""
    extra: dict[str, dict] = {}
    path = Path(query_file)
    if not path.exists():
        return extra
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            query_id = str(payload.get("query_id") or payload.get("_id") or "").strip()
            if not query_id:
                continue
            entry: dict = {}
            if "category" in payload:
                entry["query_category"] = payload["category"]
            if "constraint_satisfying_doc_ids" in payload:
                entry["constraint_satisfying_doc_ids"] = list(payload["constraint_satisfying_doc_ids"])
            if "constraint_violating_doc_ids" in payload:
                entry["constraint_violating_doc_ids"] = list(payload["constraint_violating_doc_ids"])
            if entry:
                extra[query_id] = entry
    return extra


def load_beir_dataset(corpus_file: str | Path, query_file: str | Path, qrels_file: str | Path) -> tuple[list[dict], list[dict]]:
    loader = GenericDataLoader(
        corpus_file=str(corpus_file),
        query_file=str(query_file),
        qrels_file=str(qrels_file),
    )
    corpus, queries, qrels = loader.load_custom()

    # Load extra fields (category, constraint doc ids) directly from the JSONL file,
    # since GenericDataLoader only exposes query text.
    query_extra = _load_query_extra_fields(query_file)

    corpus_rows = [
        {
            "doc_id": doc_id,
            "text": (payload.get("text") or "").strip(),
            "title": payload.get("title") or "",
            "body": payload.get("text") or "",
        }
        for doc_id, payload in corpus.items()
    ]
    benchmark_rows = [
        {
            "query_id": query_id,
            "query": query_text,
            "graded_relevance": {doc_id: float(score) for doc_id, score in qrels.get(query_id, {}).items() if float(score) > 0.0},
            **query_extra.get(query_id, {}),
        }
        for query_id, query_text in queries.items()
        if query_id in qrels
    ]
    return corpus_rows, benchmark_rows


def load_query_labels(query_label_file: str | Path) -> tuple[dict[str, str], str]:
    label_path = Path(query_label_file)
    if not label_path.exists():
        raise FileNotFoundError(f"Query label file not found: {label_path}")

    labels: dict[str, str] = {}
    methods: set[str] = set()
    with label_path.open("r", encoding="utf-8") as f:
        for line_number, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            query_id = str(payload.get("query_id") or payload.get("_id") or "").strip()
            formulation = str(payload.get("formulation") or "").strip()
            method = str(payload.get("method") or "").strip()
            if not query_id:
                raise ValueError(f"Missing query_id in {label_path} line {line_number}")
            if not formulation:
                raise ValueError(f"Missing formulation for query_id={query_id} in {label_path} line {line_number}")
            if query_id in labels:
                raise ValueError(f"Duplicate query_id={query_id} found in {label_path}")
            labels[query_id] = formulation
            if method:
                methods.add(method)

    if not labels:
        raise ValueError(f"No query labels loaded from: {label_path}")
    label_method = methods.pop() if len(methods) == 1 else label_path.stem
    return labels, label_method


def attach_query_labels(benchmark: list[dict], query_labels: dict[str, str]) -> tuple[list[dict], dict[str, object]]:
    benchmark_query_ids = {item["query_id"] for item in benchmark}
    missing_query_ids = [item["query_id"] for item in benchmark if item["query_id"] not in query_labels]
    extra_query_ids = [query_id for query_id in query_labels if query_id not in benchmark_query_ids]
    if missing_query_ids:
        preview = ", ".join(missing_query_ids[:5])
        raise ValueError(f"Missing labels for benchmark query ids: {preview}")

    labeled_benchmark = [
        {
            **item,
            "query_category": query_labels[item["query_id"]],
        }
        for item in benchmark
    ]
    return labeled_benchmark, {
        "category_counts": dict(Counter(item["query_category"] for item in labeled_benchmark)),
        "labeled_query_count": len(labeled_benchmark),
        "ignored_label_only_query_count": len(extra_query_ids),
    }
