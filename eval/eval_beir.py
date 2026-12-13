from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from eval_beir_data import attach_query_labels, load_beir_dataset, load_query_labels
from eval_beir_runner import _sanitize_method_name, _write_worker_report, compute_method_report
from eval_common import (
    BEIR_K_VALUES,
    DEFAULT_MODELS,
    HYDE_BASE_URL,
    METHOD_ORDER,
    NSIR_BASE_URL,
    RankFn,
    resolve_method_filter,
    wants_method,
)
from common import FIGURES_DIR, REPORTS_DIR, ensure_project_dirs
from rankers.bm25_ranker import build_bm25_ranker
from rankers.bge_ranker import build_bge_ranker
from rankers.coder_ranker import build_coder_ranker, build_coder_ranker_v2
from rankers.contriever_ranker import build_contriever_ranker
from rankers.hyde_ranker import build_hyde_ranker
from rankers.nsir_ranker import build_nsir_ranker

DEFAULT_BEIR_DATASET_DIR = PROJECT_ROOT / "data" / "beir" / "scifact"
DEFAULT_BEIR_CORPUS_FILE = DEFAULT_BEIR_DATASET_DIR / "corpus.jsonl"
DEFAULT_BEIR_QUERY_FILE = DEFAULT_BEIR_DATASET_DIR / "queries.jsonl"
DEFAULT_BEIR_QRELS_FILE = DEFAULT_BEIR_DATASET_DIR / "qrels" / "test.tsv"
DEFAULT_BEIR_REPORT_FILE = REPORTS_DIR / "eval" / "eval_summary_beir_scifact.json"
DEFAULT_BEIR_FIG_DIR = FIGURES_DIR / "eval_beir_scifact"
DEFAULT_BEIR_HYDE_CACHE_FILE = REPORTS_DIR / "hyde_generation_data" / "hyde_generations_scifact_beir.jsonl"
DEFAULT_BEIR_NSIR_CACHE_FILE = REPORTS_DIR / "nsir_generation_data" / "nsir_generations_scifact_beir.jsonl"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval methods on BEIR-format datasets.")
    parser.add_argument("--corpus-file", type=str, default=str(DEFAULT_BEIR_CORPUS_FILE))
    parser.add_argument("--query-file", type=str, default=str(DEFAULT_BEIR_QUERY_FILE))
    parser.add_argument("--qrels-file", type=str, default=str(DEFAULT_BEIR_QRELS_FILE))
    parser.add_argument("--report-file", type=str, default=str(DEFAULT_BEIR_REPORT_FILE))
    parser.add_argument("--fig-dir", type=str, default=str(DEFAULT_BEIR_FIG_DIR))
    parser.add_argument("--topic-model", type=str, default=DEFAULT_MODELS["TopicEncoder"])
    parser.add_argument("--bge-model", type=str, default=DEFAULT_MODELS["BGE"])
    parser.add_argument("--contriever-model", type=str, default=DEFAULT_MODELS["Contriever"])
    parser.add_argument("--constraint-model", type=str, default=DEFAULT_MODELS["ConstraintEncoder"])
    parser.add_argument("--dual-alpha", type=float, default=0.0)
    parser.add_argument("--dual-tau", type=float, default=0.6)
    parser.add_argument("--dual-retrieve-k", type=int, default=100)
    # New architecture control parameters (build_coder_ranker_v2)
    parser.add_argument(
        "--coder-use-new-arch",
        action="store_true",
        help=(
            "Use the new CoDeR architecture (build_coder_ranker_v2): "
            "union candidate pool, query-level score normalization, "
            "relative percentile filtering, and soft-rerank fallback."
        ),
    )
    parser.add_argument(
        "--coder-new-k-b",
        type=int,
        default=100,
        help="Number of top candidates retrieved by Encoder B in the new architecture (default: 100).",
    )
    parser.add_argument(
        "--coder-new-norm-method",
        type=str,
        default="rank",
        choices=["zscore", "rank"],
        help="Score normalization method for the new architecture: 'rank' (default) or 'zscore'.",
    )
    parser.add_argument(
        "--coder-new-filter-percentile",
        type=float,
        default=0.5,
        help=(
            "Fraction of candidates to keep by constraint score in the new architecture "
            "(relative percentile filter, default: 0.5 = top 50%%)."
        ),
    )
    parser.add_argument("--enable-hyde", action="store_true", help="Enable HyDE baseline")
    parser.add_argument("--hyde-api-key", type=str, default="", help="API key for OpenAI-compatible endpoint.")
    parser.add_argument("--hyde-base-url", type=str, default=HYDE_BASE_URL, help="OpenAI-compatible base URL.")
    parser.add_argument("--hyde-encoder-model", type=str, default=DEFAULT_MODELS["Contriever"])
    parser.add_argument("--hyde-generator-model", type=str, default=DEFAULT_MODELS["HyDE_Generator"])
    parser.add_argument("--hyde-task", type=str, default="web search")
    parser.add_argument("--hyde-n", type=int, default=8)
    parser.add_argument("--hyde-max-tokens", type=int, default=512)
    parser.add_argument("--hyde-temperature", type=float, default=0.7)
    parser.add_argument("--hyde-top-p", type=float, default=1.0)
    parser.add_argument(
        "--hyde-cache-file",
        type=str,
        default=str(DEFAULT_BEIR_HYDE_CACHE_FILE),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="",
        help="Optional directory for resumable per-method checkpoints. Defaults to <report_dir>/checkpoints.",
    )
    parser.add_argument("--hyde-wait-till-success", action="store_true")
    parser.add_argument("--hyde-request-timeout", type=float, default=120.0)
    parser.add_argument("--hyde-max-retries", type=int, default=6)
    parser.add_argument("--hyde-retry-base-delay", type=float, default=1.0)
    parser.add_argument("--hyde-retry-max-delay", type=float, default=16.0)
    parser.add_argument("--enable-nsir", action="store_true", help="Enable NS-IR baseline")
    parser.add_argument("--nsir-api-key", type=str, default="", help="API key for OpenAI-compatible endpoint.")
    parser.add_argument("--nsir-base-url", type=str, default=NSIR_BASE_URL)
    parser.add_argument("--nsir-encoder-model", type=str, default=DEFAULT_MODELS["NSIR_Encoder"])
    parser.add_argument("--nsir-generator-model", type=str, default=DEFAULT_MODELS["NSIR_Generator"])
    parser.add_argument("--nsir-retrieve-k", type=int, default=100)
    parser.add_argument("--nsir-max-tokens", type=int, default=512)
    parser.add_argument("--nsir-temperature", type=float, default=0.0)
    parser.add_argument("--nsir-top-p", type=float, default=1.0)
    parser.add_argument("--nsir-distortion", type=float, default=0.2)
    parser.add_argument("--nsir-sinkhorn", action="store_true")
    parser.add_argument("--nsir-epsilon", type=float, default=0.1)
    parser.add_argument("--nsir-stop-thr", type=float, default=1e-6)
    parser.add_argument("--nsir-num-iter-max", type=int, default=1000)
    parser.add_argument(
        "--nsir-cache-file",
        type=str,
        default=str(DEFAULT_BEIR_NSIR_CACHE_FILE),
    )
    parser.add_argument("--nsir-wait-till-success", action="store_true")
    parser.add_argument("--nsir-request-timeout", type=float, default=120.0)
    parser.add_argument("--nsir-max-retries", type=int, default=6)
    parser.add_argument("--nsir-retry-base-delay", type=float, default=1.0)
    parser.add_argument("--nsir-retry-max-delay", type=float, default=60.0)
    parser.add_argument("--nsir-inter-request-delay", type=float, default=0.5)
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=512,
        help="Batch size for document/query encoding. Larger values use more VRAM but run faster.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Load dense models in fp16 to halve VRAM usage and speed up encoding on supported GPUs.",
    )
    parser.add_argument(
        "--merge-existing-report",
        action="store_true",
        help="Merge current results into an existing report file if it exists.",
    )
    parser.add_argument(
        "--query-label-file",
        type=str,
        default="",
        help="Optional JSONL file mapping query_id to formulation for category-wise evaluation.",
    )
    parser.add_argument(
        "--include-methods",
        nargs="+",
        default=None,
        help="Optional subset of methods to run, e.g. HyDE NS-IR.",
    )
    parser.add_argument(
        "--exclude-methods",
        nargs="+",
        default=None,
        help="Optional subset of methods to exclude from the run, e.g. HyDE NS-IR.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Optional compute device override for dense rankers, e.g. cuda:0 or cpu.",
    )
    parser.add_argument(
        "--run-index",
        type=int,
        default=1,
        help="Optional 1-based run index for repeated evaluation orchestration.",
    )
    parser.add_argument(
        "--total-runs",
        type=int,
        default=1,
        help="Optional total run count for repeated evaluation orchestration.",
    )
    return parser.parse_args()


def resolve_beir_dataset_name(corpus_file: str | Path, query_file: str | Path) -> str:
    corpus_path = Path(corpus_file)
    query_path = Path(query_file)
    parent_name = corpus_path.parent.name or query_path.parent.name or "dataset"
    return f"{parent_name}_beir"



def resolve_beir_report_path(corpus_file: str | Path, query_file: str | Path, report_file: str | Path) -> Path:
    report_path = Path(report_file)
    if report_path.name != DEFAULT_BEIR_REPORT_FILE.name:
        return report_path
    dataset_name = resolve_beir_dataset_name(corpus_file, query_file)
    return REPORTS_DIR / "eval" / f"eval_summary_{dataset_name}.json"



def resolve_beir_fig_dir(corpus_file: str | Path, query_file: str | Path, fig_dir: str | Path) -> Path:
    fig_path = Path(fig_dir)
    if fig_path.name != DEFAULT_BEIR_FIG_DIR.name:
        return fig_path
    dataset_name = resolve_beir_dataset_name(corpus_file, query_file)
    return FIGURES_DIR / f"eval_{dataset_name}"



def resolve_beir_hyde_cache_path(corpus_file: str | Path, query_file: str | Path, hyde_cache_file: str | Path) -> Path:
    cache_path = Path(hyde_cache_file)
    if cache_path.name != DEFAULT_BEIR_HYDE_CACHE_FILE.name:
        return cache_path
    dataset_name = resolve_beir_dataset_name(corpus_file, query_file)
    return REPORTS_DIR / "hyde_generation_data" / f"hyde_generations_{dataset_name}.jsonl"



def resolve_beir_nsir_cache_path(corpus_file: str | Path, query_file: str | Path, nsir_cache_file: str | Path) -> Path:
    cache_path = Path(nsir_cache_file)
    if cache_path.name != DEFAULT_BEIR_NSIR_CACHE_FILE.name:
        return cache_path
    dataset_name = resolve_beir_dataset_name(corpus_file, query_file)
    return REPORTS_DIR / "nsir_generation_data" / f"nsir_generations_{dataset_name}.jsonl"


def main() -> None:
    args = parse_args()
    ensure_project_dirs()

    method_filter = resolve_method_filter(args.include_methods, args.exclude_methods, METHOD_ORDER)

    hyde_selected = wants_method(method_filter, "HyDE")
    nsir_selected = wants_method(method_filter, "NS-IR")
    if hyde_selected and not args.hyde_api_key:
        raise ValueError("--hyde-api-key is required when HyDE is selected.")
    if nsir_selected and not args.nsir_api_key:
        raise ValueError("--nsir-api-key is required when NS-IR is selected.")

    corpus, benchmark = load_beir_dataset(args.corpus_file, args.query_file, args.qrels_file)
    if not corpus:
        raise RuntimeError(f"Empty corpus: {args.corpus_file}")
    if not benchmark:
        raise RuntimeError(f"Empty benchmark derived from qrels: {args.qrels_file}")

    query_label_metadata: dict[str, object] | None = None
    if args.query_label_file:
        query_labels, label_method = load_query_labels(args.query_label_file)
        benchmark, label_stats = attach_query_labels(benchmark, query_labels)
        query_label_metadata = {
            "label_file": args.query_label_file,
            "label_method": label_method,
            **label_stats,
        }

    doc_ids = [row["doc_id"] for row in corpus]
    report_path = resolve_beir_report_path(args.corpus_file, args.query_file, args.report_file)
    fig_dir = resolve_beir_fig_dir(args.corpus_file, args.query_file, args.fig_dir)
    hyde_cache_path = resolve_beir_hyde_cache_path(args.corpus_file, args.query_file, args.hyde_cache_file)
    nsir_cache_path = resolve_beir_nsir_cache_path(args.corpus_file, args.query_file, args.nsir_cache_file)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else report_path.parent / "checkpoints"
    run_checkpoint_dir = checkpoint_dir / f"run_{args.run_index}"

    dense_device = args.device.strip() or None
    encode_batch_size: int = args.encode_batch_size
    use_fp16: bool = args.fp16
    rankers: dict[str, RankFn] = {}
    if wants_method(method_filter, "BM25"):
        rankers["BM25"] = build_bm25_ranker(corpus)
    if wants_method(method_filter, "BGE"):
        rankers["BGE"] = build_bge_ranker(args.bge_model, corpus, device=dense_device, batch_size=encode_batch_size, use_fp16=use_fp16)
    if wants_method(method_filter, "Contriever"):
        rankers["Contriever"] = build_contriever_ranker(args.contriever_model, corpus, device=dense_device, batch_size=encode_batch_size, use_fp16=use_fp16)
    if wants_method(method_filter, "CoDeR"):
        if args.coder_use_new_arch:
            rankers["CoDeR"] = build_coder_ranker_v2(
                topic_model_name=args.topic_model,
                constraint_model_name=args.constraint_model,
                corpus=corpus,
                alpha=args.dual_alpha,
                retrieve_k_a=args.dual_retrieve_k,
                retrieve_k_b=args.coder_new_k_b,
                filter_percentile=args.coder_new_filter_percentile,
                norm_method=args.coder_new_norm_method,
                topic_device=dense_device,
                constraint_device=dense_device,
                batch_size=encode_batch_size,
                use_fp16=use_fp16,
            )
        else:
            rankers["CoDeR"] = build_coder_ranker(
                topic_model_name=args.topic_model,
                constraint_model_name=args.constraint_model,
                corpus=corpus,
                alpha=args.dual_alpha,
                tau=args.dual_tau,
                retrieve_k=args.dual_retrieve_k,
                topic_device=dense_device,
                constraint_device=dense_device,
                batch_size=encode_batch_size,
                use_fp16=use_fp16,
            )
    if wants_method(method_filter, "HyDE") and args.enable_hyde:
        rankers["HyDE"] = build_hyde_ranker(
                corpus=corpus,
                encoder_name=args.hyde_encoder_model,
                api_key=args.hyde_api_key,
                generator_model_name=args.hyde_generator_model,
                base_url=args.hyde_base_url,
                cache_path=hyde_cache_path,
                hyde_task=args.hyde_task,
                hyde_n=args.hyde_n,
                hyde_max_tokens=args.hyde_max_tokens,
                hyde_temperature=args.hyde_temperature,
                hyde_top_p=args.hyde_top_p,
                wait_till_success=args.hyde_wait_till_success,
                request_timeout=args.hyde_request_timeout,
                max_retries=args.hyde_max_retries,
                retry_base_delay=args.hyde_retry_base_delay,
                retry_max_delay=args.hyde_retry_max_delay,
            )
    if wants_method(method_filter, "NS-IR") and args.enable_nsir:
        nsir_device = dense_device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        rankers["NS-IR"] = build_nsir_ranker(
            corpus=corpus,
            encoder_model_name=args.nsir_encoder_model,
            generator_model_name=args.nsir_generator_model,
            api_key=args.nsir_api_key,
            base_url=args.nsir_base_url,
            device=nsir_device,
            retrieve_k=args.nsir_retrieve_k,
            max_tokens=args.nsir_max_tokens,
            temperature=args.nsir_temperature,
            top_p=args.nsir_top_p,
            distortion_ratio=args.nsir_distortion,
            sinkhorn=args.nsir_sinkhorn,
            epsilon=args.nsir_epsilon,
            stop_thr=args.nsir_stop_thr,
            num_itermax=args.nsir_num_iter_max,
            wait_till_success=args.nsir_wait_till_success,
            cache_path=nsir_cache_path,
            request_timeout=args.nsir_request_timeout,
            max_retries=args.nsir_max_retries,
            retry_base_delay=args.nsir_retry_base_delay,
            retry_max_delay=args.nsir_retry_max_delay,
            inter_request_delay=args.nsir_inter_request_delay,
        )

    if not rankers:
        raise RuntimeError("No methods selected; enable at least one ranker.")

    models: dict[str, object] = {}
    if "BM25" in rankers:
        models["BM25"] = "BM25"
    if "BGE" in rankers:
        models["BGE"] = args.bge_model
    if "Contriever" in rankers:
        models["Contriever"] = args.contriever_model
    _beir_new_arch_extra: dict = (
        {
            "arch": "v2_union_normalized",
            "retrieve_k_b": args.coder_new_k_b,
            "norm_method": args.coder_new_norm_method,
            "filter_percentile": args.coder_new_filter_percentile,
        }
        if args.coder_use_new_arch
        else {}
    )
    if "CoDeR" in rankers:
        models["CoDeR"] = {
            "topic_model": args.topic_model,
            "constraint_model": args.constraint_model,
            "alpha": args.dual_alpha,
            **({"tau": args.dual_tau} if not args.coder_use_new_arch else {}),
            "retrieve_k": args.dual_retrieve_k,
            **_beir_new_arch_extra,
        }
    if "HyDE" in rankers:
        models["HyDE"] = {
            "encoder": args.hyde_encoder_model,
            "generator": args.hyde_generator_model,
            "api_base_url": args.hyde_base_url or HYDE_BASE_URL,
            "task": args.hyde_task,
            "n": args.hyde_n,
            "max_tokens": args.hyde_max_tokens,
            "temperature": args.hyde_temperature,
            "top_p": args.hyde_top_p,
            "cache_file": str(hyde_cache_path),
        }
    if "NS-IR" in rankers:
        models["NS-IR"] = {
            "encoder": args.nsir_encoder_model,
            "generator": args.nsir_generator_model,
            "api_base_url": args.nsir_base_url or NSIR_BASE_URL,
            "retrieve_k": args.nsir_retrieve_k,
            "max_tokens": args.nsir_max_tokens,
            "temperature": args.nsir_temperature,
            "top_p": args.nsir_top_p,
            "distortion": args.nsir_distortion,
            "sinkhorn": args.nsir_sinkhorn,
            "epsilon": args.nsir_epsilon,
            "stop_thr": args.nsir_stop_thr,
            "num_itermax": args.nsir_num_iter_max,
            "cache_file": str(nsir_cache_path),
        }

    report_base = {
        "dataset_type": "beir",
        "dataset_name": resolve_beir_dataset_name(args.corpus_file, args.query_file),
        "corpus_file": args.corpus_file,
        "query_file": args.query_file,
        "qrels_file": args.qrels_file,
        "run_metadata": {
            "run_index": args.run_index,
            "total_runs": args.total_runs,
        },
        "query_label_metadata": query_label_metadata,
        "models": models,
        "metric_definition": {
            "recall@5": "Recall over BEIR qrels-positive documents at top-5.",
            "recall@10": "Recall over BEIR qrels-positive documents at top-10.",
            "ndcg@5": "nDCG@5 computed from BEIR qrels scores.",
            "ndcg@10": "nDCG@10 computed from BEIR qrels scores.",
            "map@5": "Mean Average Precision at top-5 over BEIR qrels-positive documents.",
            "map@10": "Mean Average Precision at top-10 over BEIR qrels-positive documents.",
            "build_time": "Wall-clock build time in seconds for model loading, document encoding, index construction, and cache initialization before online queries.",
            "spend_time": "Wall-clock execution time in seconds for the online query stage over all queries in this report.",
            "total_time": "Sum of build_time and spend_time in seconds.",
            "api_cost": "Accumulated API cost in USD reported by the provider response when available; otherwise 0.0.",
            "api_token": "Accumulated API tokens reported by the provider response when available; otherwise 0.",
        },
        "k_values": list(BEIR_K_VALUES),
        "summary": {},
    }

    summary: dict[str, dict] = {}
    completed_methods: list[str] = []
    report_to_write = {**report_base, "summary": {}}
    for method_name in METHOD_ORDER:
        if method_name not in rankers:
            continue
        checkpoint_path = run_checkpoint_dir / f"{_sanitize_method_name(method_name)}.jsonl"

        def publish_report(current_method_report: dict, *, _method_name: str = method_name) -> None:
            current_report = {
                **report_base,
                "summary": {
                    **{name: summary[name] for name in METHOD_ORDER if name in summary},
                    _method_name: current_method_report,
                },
            }
            if args.merge_existing_report and report_path.exists():
                try:
                    existing = json.loads(report_path.read_text(encoding="utf-8"))
                except Exception:
                    existing = None
                if existing:
                    merged = {**existing, **current_report}
                    merged["summary"] = {**existing.get("summary", {}), **current_report.get("summary", {})}
                    merged["models"] = {**existing.get("models", {}), **current_report.get("models", {})}
                    current_report = merged
            nonlocal report_to_write
            report_to_write = current_report
            _write_worker_report(report_path, report_to_write)

        summary[method_name] = compute_method_report(
            method_name,
            benchmark,
            doc_ids,
            rankers[method_name],
            checkpoint_path=checkpoint_path,
            progress_report_callback=publish_report,
        )
        completed_methods.append(method_name)
        publish_report(summary[method_name])

    for method_name in completed_methods:
        checkpoint_path = run_checkpoint_dir / f"{_sanitize_method_name(method_name)}.jsonl"
        if checkpoint_path.exists():
            checkpoint_path.unlink()

    final_summary = report_to_write.get("summary", {})
    compact = {
        name: {
            "recall@5": final_summary[name]["overall"].get("recall@5", 0.0),
            "recall@10": final_summary[name]["overall"].get("recall@10", 0.0),
            "ndcg@5": final_summary[name]["overall"].get("ndcg@5", 0.0),
            "ndcg@10": final_summary[name]["overall"].get("ndcg@10", 0.0),
            "map@5": final_summary[name]["overall"].get("map@5", 0.0),
            "map@10": final_summary[name]["overall"].get("map@10", 0.0),
            "build_time": final_summary[name]["overall"].get("build_time", 0.0),
            "spend_time": final_summary[name]["overall"].get("spend_time", 0.0),
            "total_time": final_summary[name]["overall"].get("total_time", 0.0),
            "api_cost": final_summary[name]["overall"].get("api_cost", 0.0),
            "api_token": final_summary[name]["overall"].get("api_token", 0),
            "by_category": {
                category: category_report["overall"]
                for category, category_report in final_summary[name].get("summary_by_category", {}).items()
            },
        }
        for name in final_summary
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    print(f"Saved BEIR summary to: {report_path}")


if __name__ == "__main__":
    main()
