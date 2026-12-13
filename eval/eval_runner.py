from __future__ import annotations

import json
import time
from pathlib import Path

from tqdm.auto import tqdm

from metrics import csr_at_k, ndcg_at_k, recall_at_k
from eval_common import (
    K_VALUES,
    PRIMARY_K,
    TARGET_CATEGORIES,
    first_violating_rank,
    mean,
    median,
    method_api_stats,
    method_build_stats,
    violation_at_k,
)


def load_existing_report(report_path: Path) -> dict | None:
    if not report_path.exists():
        return None
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Warning: failed to load existing report {report_path}: {exc}")
        return None


def ordered_subset(source: dict, order: tuple[str, ...]) -> dict:
    return {name: source[name] for name in order if name in source}


def merge_reports(existing_report: dict | None, current_report: dict, order: tuple[str, ...]) -> dict:
    if not existing_report:
        return {
            **current_report,
            "summary": ordered_subset(current_report.get("summary", {}), order),
            "models": ordered_subset(current_report.get("models", {}), order),
            "dual_config": ordered_subset(current_report.get("dual_config", {}), order),
        }

    merged_summary = {**existing_report.get("summary", {}), **current_report.get("summary", {})}
    merged_models = {**existing_report.get("models", {}), **current_report.get("models", {})}
    merged_dual_config = {**existing_report.get("dual_config", {}), **current_report.get("dual_config", {})}

    merged_report = {**existing_report, **current_report}
    merged_report["summary"] = ordered_subset(merged_summary, order)
    merged_report["models"] = ordered_subset(merged_models, order)
    merged_report["dual_config"] = ordered_subset(merged_dual_config, order)
    return merged_report


def violating_doc_set(item: dict) -> set[str]:
    explicit_violating = item.get("constraint_violating_doc_ids")
    if explicit_violating is not None:
        return set(explicit_violating)

    topical = set(item["topical_relevant_doc_ids"])
    satisfying = set(item["constraint_satisfying_doc_ids"])
    return topical - satisfying


def compute_method_report(
    method_name: str,
    benchmark: list[dict],
    doc_ids: list[str],
    rank_fn,
    max_k: int,
    checkpoint_path: str | Path | None = None,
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

    overall_violation: dict[int, list[float]] = {k: [] for k in K_VALUES if k <= max_k}
    overall_csr: dict[int, list[float]] = {k: [] for k in K_VALUES if k <= max_k}
    category_violation5: dict[str, list[float]] = {cat: [] for cat in TARGET_CATEGORIES}
    recall5_values: list[float] = []
    recall10_values: list[float] = []
    ndcg5_values: list[float] = []
    ndcg10_values: list[float] = []
    fvr_values: list[int] = []
    per_query: list[dict] = []

    for row in checkpoint_rows.values():
        per_query.append(row)
        recall5_values.append(float(row.get("recall@5", 0.0)))
        recall10_values.append(float(row.get("recall@10", 0.0)))
        ndcg5_values.append(float(row.get("ndcg@5", 0.0)))
        ndcg10_values.append(float(row.get("ndcg@10", 0.0)))
        fvr_values.append(int(row.get("first_violating_rank", max_k + 1)))
        for k in overall_violation:
            overall_violation[k].append(float(row.get(f"v@{k}", 0.0)))
        for k in overall_csr:
            if f"csr@{k}" in row:
                overall_csr[k].append(float(row[f"csr@{k}"]))
        category = row.get("category", "unknown")
        if PRIMARY_K <= max_k and category in category_violation5:
            category_violation5[category].append(float(row.get(f"v@{PRIMARY_K}", 0.0)))

    method_start_time = time.perf_counter()
    iterator = tqdm(benchmark, desc=f"Evaluating {method_name}", total=len(benchmark), leave=False) if method_name == "NS-IR" else benchmark

    if checkpoint_file:
        checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

    def build_method_report() -> dict:
        spend_time = time.perf_counter() - method_start_time
        api_stats = method_api_stats(rank_fn)
        build_stats = method_build_stats(rank_fn)
        build_time = build_stats["build_time"]
        csr_overall = {f"csr@{k}": mean(values) for k, values in overall_csr.items() if values}
        return {
            "method": method_name,
            "overall": {
                "recall@5": mean(recall5_values),
                "recall@10": mean(recall10_values),
                "ndcg@5": mean(ndcg5_values),
                "ndcg@10": mean(ndcg10_values),
                **{f"v@{k}": mean(values) for k, values in overall_violation.items()},
                **csr_overall,
                "fvr_mean": mean(fvr_values),
                "build_time": build_time,
                "spend_time": spend_time,
                "total_time": build_time + spend_time,
                "api_cost": api_stats["api_cost_usd"],
                "api_token": api_stats["api_tokens"],
            },
            "first_violating_rank": {
                "max_k": max_k,
                "no_violation_value": max_k + 1,
                "mean": mean(fvr_values),
                "median": median(fvr_values),
                "values": fvr_values,
            },
            "api_usage": api_stats,
            "by_category": {
                category: {f"v@{PRIMARY_K}": mean(values), "count": len(values)}
                for category, values in category_violation5.items()
            },
            "per_query": list(per_query),
        }

    for item in iterator:
        query_id = item["query_id"]
        if query_id in checkpoint_rows:
            continue

        ranked_idx = rank_fn(item["query"])
        ranked_doc_ids = [doc_ids[i] for i in ranked_idx]
        violating_ids = violating_doc_set(item)
        category = item.get("category", "unknown")
        topical_ids = item["topical_relevant_doc_ids"]
        graded_relevance = item.get("graded_relevance", {})

        violation_row = {f"v@{k}": violation_at_k(ranked_doc_ids, violating_ids, k) for k in overall_violation}
        recall5 = recall_at_k(ranked_doc_ids, topical_ids, 5)
        recall10 = recall_at_k(ranked_doc_ids, topical_ids, 10)
        ndcg5 = ndcg_at_k(ranked_doc_ids, graded_relevance, 5)
        ndcg10 = ndcg_at_k(ranked_doc_ids, graded_relevance, 10)
        fvr = first_violating_rank(ranked_doc_ids, violating_ids, max_k=max_k)

        # CSR@k: only when constraint_satisfying_doc_ids is present in the benchmark item
        satisfying_ids = item.get("constraint_satisfying_doc_ids")
        csr_row: dict = {}
        if satisfying_ids is not None:
            csr_row = {f"csr@{k}": csr_at_k(ranked_doc_ids, satisfying_ids, k) for k in overall_csr}

        row = {
            "query_id": query_id,
            "query": item["query"],
            "category": category,
            "recall@5": recall5,
            "recall@10": recall10,
            "ndcg@5": ndcg5,
            "ndcg@10": ndcg10,
            **violation_row,
            **csr_row,
            "first_violating_rank": fvr,
            "top10_doc_ids": ranked_doc_ids[:max_k],
            "violating_doc_ids": sorted(violating_ids),
        }
        per_query.append(row)
        checkpoint_rows[query_id] = row
        recall5_values.append(recall5)
        recall10_values.append(recall10)
        ndcg5_values.append(ndcg5)
        ndcg10_values.append(ndcg10)
        fvr_values.append(fvr)

        if PRIMARY_K <= max_k and category in category_violation5:
            category_violation5[category].append(violation_row[f"v@{PRIMARY_K}"])

        for k in overall_violation:
            overall_violation[k].append(violation_row[f"v@{k}"])
        for k in overall_csr:
            if f"csr@{k}" in csr_row:
                overall_csr[k].append(csr_row[f"csr@{k}"])

        if checkpoint_file:
            with checkpoint_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return build_method_report()
