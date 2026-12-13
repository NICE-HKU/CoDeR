from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from tqdm.auto import tqdm

from metrics import csr_at_k, ndcg_at_k, recall_at_k
from eval_common import (
    CONSTRAINT_K_VALUES,
    METHOD_ORDER,
    RankFn,
    first_violating_rank,
    mean,
    method_api_stats,
    method_build_stats,
    violation_at_k,
)


def average_precision_at_k(ranked_doc_ids: Sequence[str], relevant_doc_ids: Iterable[str], k: int) -> float:
    if k <= 0:
        return 0.0
    relevant = set(relevant_doc_ids)
    if not relevant:
        return 0.0

    hit_count = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id not in relevant:
            continue
        hit_count += 1
        precision_sum += hit_count / rank

    return precision_sum / min(len(relevant), k)


def _sanitize_method_name(method_name: str) -> str:
    sanitized = [ch if ch.isalnum() else "_" for ch in method_name]
    result = "".join(sanitized).strip("_")
    return result or "method"



def _write_worker_report(report_path: Path, report: dict) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def compute_overall_metrics(per_query: list[dict]) -> dict[str, float]:
    base_metrics = ["recall@5", "recall@10", "ndcg@5", "ndcg@10", "map@5", "map@10"]
    result = {
        metric_name: mean([float(row[metric_name]) for row in per_query if metric_name in row])
        for metric_name in base_metrics
    }
    # Constraint metrics: only average over rows that have the field
    for k in CONSTRAINT_K_VALUES:
        csr_key = f"csr@{k}"
        v_key = f"v@{k}"
        csr_vals = [float(row[csr_key]) for row in per_query if csr_key in row]
        v_vals = [float(row[v_key]) for row in per_query if v_key in row]
        if csr_vals:
            result[csr_key] = mean(csr_vals)
        if v_vals:
            result[v_key] = mean(v_vals)
    # FVR: only when present
    fvr_vals = [float(row["first_violating_rank"]) for row in per_query if "first_violating_rank" in row]
    if fvr_vals:
        result["fvr_mean"] = mean(fvr_vals)
    return result


def summarize_per_category(per_query: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for row in per_query:
        category = row.get("query_category")
        if not category:
            continue
        grouped.setdefault(category, []).append(row)

    return {
        category: {
            "query_count": len(rows),
            "overall": compute_overall_metrics(rows),
            "per_query": rows,
        }
        for category, rows in grouped.items()
    }


def compute_method_report(
    method_name: str,
    benchmark: list[dict],
    doc_ids: list[str],
    rank_fn: RankFn,
    checkpoint_path: str | Path | None = None,
    progress_report_callback: Callable[[dict], None] | None = None,
) -> dict:
    checkpoint_file = Path(checkpoint_path) if checkpoint_path else None
    checkpoint_rows: dict[str, dict] = {}
    if checkpoint_file and checkpoint_file.exists():
        with checkpoint_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                query_id = str(row.get("query_id") or "").strip()
                if query_id:
                    checkpoint_rows[query_id] = row

    metric_values: dict[str, list[float]] = {
        "recall@5": [],
        "recall@10": [],
        "ndcg@5": [],
        "ndcg@10": [],
        "map@5": [],
        "map@10": [],
        **{f"csr@{k}": [] for k in CONSTRAINT_K_VALUES},
        **{f"v@{k}": [] for k in CONSTRAINT_K_VALUES},
    }
    fvr_values: list[int] = []
    per_query: list[dict] = []
    for row in checkpoint_rows.values():
        per_query.append(row)
        for metric_name in metric_values:
            if metric_name in row:
                metric_values[metric_name].append(float(row[metric_name]))
        if "first_violating_rank" in row:
            fvr_values.append(int(row["first_violating_rank"]))

    method_start_time = time.perf_counter()
    iterator = tqdm(benchmark, desc=f"Evaluating {method_name}", total=len(benchmark), leave=False) if method_name == "NS-IR" else benchmark

    if checkpoint_file:
        checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

    def build_method_report() -> dict:
        spend_time = time.perf_counter() - method_start_time
        api_stats = method_api_stats(rank_fn)
        build_stats = method_build_stats(rank_fn)
        build_time = build_stats["build_time"]
        overall: dict = {}
        for metric_name, values in metric_values.items():
            if values:
                overall[metric_name] = mean(values)
        if fvr_values:
            overall["fvr_mean"] = mean(fvr_values)
        overall["build_time"] = build_time
        overall["spend_time"] = spend_time
        overall["total_time"] = build_time + spend_time
        overall["api_cost"] = api_stats["api_cost_usd"]
        overall["api_token"] = api_stats["api_tokens"]
        fvr_report: dict = {}
        if fvr_values:
            import statistics as _stats
            fvr_report = {
                "first_violating_rank": {
                    "mean": mean(fvr_values),
                    "median": float(_stats.median(fvr_values)),
                    "values": list(fvr_values),
                }
            }
        return {
            "method": method_name,
            "overall": overall,
            "api_usage": api_stats,
            **fvr_report,
            "per_query": list(per_query),
            "summary_by_category": summarize_per_category(per_query),
        }

    for item in iterator:
        query_id = item["query_id"]
        if query_id in checkpoint_rows:
            continue

        ranked_idx = rank_fn(item["query"])
        ranked_doc_ids = [doc_ids[i] for i in ranked_idx]
        graded_relevance = item["graded_relevance"]
        relevant_doc_ids = list(graded_relevance.keys())

        row: dict = {
            "query_id": query_id,
            "query": item["query"],
            "query_category": item.get("query_category"),
            "recall@5": recall_at_k(ranked_doc_ids, relevant_doc_ids, 5),
            "recall@10": recall_at_k(ranked_doc_ids, relevant_doc_ids, 10),
            "ndcg@5": ndcg_at_k(ranked_doc_ids, graded_relevance, 5),
            "ndcg@10": ndcg_at_k(ranked_doc_ids, graded_relevance, 10),
            "map@5": average_precision_at_k(ranked_doc_ids, relevant_doc_ids, 5),
            "map@10": average_precision_at_k(ranked_doc_ids, relevant_doc_ids, 10),
            "top10_doc_ids": ranked_doc_ids[:10],
        }

        # Constraint-aware metrics: only computed when the benchmark provides the fields
        satisfying_ids = item.get("constraint_satisfying_doc_ids")
        violating_ids_list = item.get("constraint_violating_doc_ids")
        if satisfying_ids is not None:
            for k in CONSTRAINT_K_VALUES:
                row[f"csr@{k}"] = csr_at_k(ranked_doc_ids, satisfying_ids, k)
        if violating_ids_list is not None:
            violating_set = set(violating_ids_list)
            for k in CONSTRAINT_K_VALUES:
                row[f"v@{k}"] = violation_at_k(ranked_doc_ids, violating_set, k)
            # FVR: rank of first violating doc within top-10
            fvr = first_violating_rank(ranked_doc_ids, violating_set, max_k=10)
            row["first_violating_rank"] = fvr
            fvr_values.append(fvr)

        per_query.append(row)
        checkpoint_rows[query_id] = row
        for metric_name in metric_values:
            if metric_name in row:
                metric_values[metric_name].append(float(row[metric_name]))
        if checkpoint_file:
            with checkpoint_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if progress_report_callback is not None:
            progress_report_callback(build_method_report())

    final_report = build_method_report()
    if progress_report_callback is not None:
        progress_report_callback(final_report)
    return final_report


def plot_beir_metric_bars(summary: dict, out_path: Path) -> None:
    methods = [name for name in METHOD_ORDER if name in summary]
    if not methods:
        return

    metrics = ["recall@5", "recall@10", "ndcg@5", "ndcg@10", "map@5", "map@10"]
    x = np.arange(len(metrics))
    width = 0.12 if len(methods) > 4 else 0.18

    plt.figure(figsize=(11.5, 5.2))
    for idx, method_name in enumerate(methods):
        offset = (idx - (len(methods) - 1) / 2) * width
        heights = [summary[method_name]["overall"][metric] for metric in metrics]
        plt.bar(x + offset, heights, width=width, label=method_name)

    plt.xticks(x, [metric.upper() for metric in metrics])
    plt.ylabel("Score")
    plt.title("BEIR Retrieval Metrics")
    plt.ylim(0.0, 1.0)
    plt.grid(axis="y", alpha=0.25, linestyle=":")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
