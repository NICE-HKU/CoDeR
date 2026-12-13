from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from eval_common import (
    DEFAULT_MODELS,
    HYDE_BASE_URL,
    K_VALUES,
    METHOD_ORDER,
    NSIR_BASE_URL,
    PRIMARY_K,
    TARGET_CATEGORIES,
    resolve_method_filter,
    wants_method,
)
from eval_runner import compute_method_report, load_existing_report, merge_reports
from common import FIGURES_DIR, REPORTS_DIR, ensure_project_dirs, read_jsonl
from rankers.bm25_ranker import build_bm25_ranker
from rankers.bge_ranker import build_bge_ranker
from rankers.coder_ranker import build_coder_ranker, build_coder_ranker_v2
from rankers.contriever_ranker import build_contriever_ranker
from rankers.hyde_ranker import build_hyde_ranker
from rankers.nsir_ranker import build_nsir_ranker

DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "self_built_datasets" / "antonym"
DEFAULT_BENCHMARK_FILE = DEFAULT_DATASET_DIR / "queries.jsonl"
DEFAULT_CORPUS_FILE = DEFAULT_DATASET_DIR / "corpus.jsonl"
DEFAULT_REPORT_FILE = REPORTS_DIR / "eval" / "eval_summary_antonym.json"
DEFAULT_FIG_DIR = FIGURES_DIR / "eval_antonym"
DEFAULT_HYDE_CACHE_FILE = REPORTS_DIR / "hyde_generation_data" / "hyde_generations_antonym.jsonl"
DEFAULT_NSIR_CACHE_FILE = REPORTS_DIR / "nsir_generation_data" / "nsir_generations_antonym.jsonl"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Motivation analysis: characterize constraint-violating evidence exposure in standard retrieval and HyDE."
    )
    parser.add_argument(
        "--benchmark-file",
        type=str,
        default=str(DEFAULT_BENCHMARK_FILE),
    )
    parser.add_argument(
        "--corpus-file",
        type=str,
        default=str(DEFAULT_CORPUS_FILE),
    )
    parser.add_argument("--topic-model", type=str, default=DEFAULT_MODELS["TopicEncoder"])
    parser.add_argument("--bge-model", type=str, default=DEFAULT_MODELS["BGE"])
    parser.add_argument("--contriever-model", type=str, default=DEFAULT_MODELS["Contriever"])
    parser.add_argument("--constraint-model", type=str, default=DEFAULT_MODELS["ConstraintEncoder"])
    parser.add_argument("--dual-alpha", type=float, default=0.0)
    parser.add_argument("--dual-tau", type=float, default=0.6)
    parser.add_argument("--dual-retrieve-k", type=int, default=100)
    parser.add_argument("--max-k", type=int, default=10)
    parser.add_argument(
        "--report-file",
        type=str,
        default=str(DEFAULT_REPORT_FILE),
    )
    parser.add_argument(
        "--fig-dir",
        type=str,
        default=str(DEFAULT_FIG_DIR),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="",
        help="Optional directory for resumable per-method checkpoints. Defaults to <report_dir>/checkpoints.",
    )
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
    parser.add_argument(
        "--enable-hyde",
        action="store_true",
        help="Enable HyDE baseline",
    )
    parser.add_argument("--hyde-api-key", type=str, default="", help="API key for OpenAI-compatible endpoint.")
    parser.add_argument("--hyde-base-url", type=str, default=HYDE_BASE_URL, help="OpenAI-compatible base URL.")
    parser.add_argument("--hyde-encoder-model", type=str, default=DEFAULT_MODELS["Contriever"])
    parser.add_argument("--hyde-generator-model", type=str, default=DEFAULT_MODELS["HyDE_Generator"])
    parser.add_argument("--hyde-task", type=str, default="web search")
    parser.add_argument("--hyde-n", type=int, default=8, help="Number of hypothetical documents, matching official HyDE default.")
    parser.add_argument("--hyde-max-tokens", type=int, default=512)
    parser.add_argument("--hyde-temperature", type=float, default=0.7)
    parser.add_argument("--hyde-top-p", type=float, default=1.0)
    parser.add_argument(
        "--hyde-cache-file",
        type=str,
        default=str(DEFAULT_HYDE_CACHE_FILE),
    )
    parser.add_argument(
        "--hyde-wait-till-success",
        action="store_true",
        help="Retry generation requests until success, mirroring the official implementation option.",
    )
    parser.add_argument("--hyde-request-timeout", type=float, default=120.0)
    parser.add_argument("--hyde-max-retries", type=int, default=6)
    parser.add_argument("--hyde-retry-base-delay", type=float, default=1.0)
    parser.add_argument("--hyde-retry-max-delay", type=float, default=16.0)
    parser.add_argument("--enable-nsir", action="store_true", help="Enable NS-IR baseline")
    parser.add_argument("--nsir-api-key", type=str, default="", help="API key for OpenAI-compatible endpoint.")
    parser.add_argument("--nsir-base-url", type=str, default=NSIR_BASE_URL, help="OpenAI-compatible base URL.")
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
        default=str(DEFAULT_NSIR_CACHE_FILE),
    )
    parser.add_argument(
        "--nsir-wait-till-success",
        action="store_true",
        help="Retry generation requests until success, mirroring the official implementation option.",
    )
    parser.add_argument("--nsir-request-timeout", type=float, default=120.0)
    parser.add_argument("--nsir-max-retries", type=int, default=6)
    parser.add_argument("--nsir-retry-base-delay", type=float, default=1.0)
    parser.add_argument("--nsir-retry-max-delay", type=float, default=60.0)
    parser.add_argument("--nsir-inter-request-delay", type=float, default=0.5)
    parser.add_argument(
        "--merge-existing-report",
        action="store_true",
        help="Merge current results into an existing report file if it exists.",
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


def resolve_eval_dataset_name(benchmark_file: str | Path, corpus_file: str | Path) -> str:
    benchmark_name = Path(benchmark_file).stem
    corpus_name = Path(corpus_file).stem

    if benchmark_name.startswith("queries_"):
        suffix = benchmark_name.removeprefix("queries_")
        return f"scifact_{suffix}"
    if corpus_name.startswith("corpus_"):
        suffix = corpus_name.removeprefix("corpus_")
        return f"scifact_{suffix}"
    return benchmark_name



def resolve_report_path(benchmark_file: str | Path, corpus_file: str | Path, report_file: str | Path) -> Path:
    report_path = Path(report_file)
    if report_path.name != DEFAULT_REPORT_FILE.name:
        return report_path
    dataset_name = resolve_eval_dataset_name(benchmark_file, corpus_file)
    return REPORTS_DIR / "eval" / f"eval_summary_{dataset_name}.json"



def resolve_fig_dir(benchmark_file: str | Path, corpus_file: str | Path, fig_dir: str | Path) -> Path:
    fig_path = Path(fig_dir)
    if fig_path.name != DEFAULT_FIG_DIR.name:
        return fig_path
    dataset_name = resolve_eval_dataset_name(benchmark_file, corpus_file)
    return FIGURES_DIR / f"eval_{dataset_name}"



def resolve_hyde_cache_path(benchmark_file: str | Path, corpus_file: str | Path, hyde_cache_file: str | Path) -> Path:
    cache_path = Path(hyde_cache_file)
    if cache_path.name != DEFAULT_HYDE_CACHE_FILE.name:
        return cache_path
    dataset_name = resolve_eval_dataset_name(benchmark_file, corpus_file)
    return REPORTS_DIR / "hyde_generation_data" / f"hyde_generations_{dataset_name}.jsonl"



def resolve_nsir_cache_path(benchmark_file: str | Path, corpus_file: str | Path, nsir_cache_file: str | Path) -> Path:
    cache_path = Path(nsir_cache_file)
    if cache_path.name != DEFAULT_NSIR_CACHE_FILE.name:
        return cache_path
    dataset_name = resolve_eval_dataset_name(benchmark_file, corpus_file)
    return REPORTS_DIR / "nsir_generation_data" / f"nsir_generations_{dataset_name}.jsonl"


def main() -> None:
    args = parse_args()
    ensure_project_dirs()

    method_filter = resolve_method_filter(args.include_methods, args.exclude_methods, METHOD_ORDER)

    benchmark = read_jsonl(Path(args.benchmark_file))
    corpus = read_jsonl(Path(args.corpus_file))
    if not benchmark:
        raise RuntimeError(f"Empty benchmark: {args.benchmark_file}")
    if not corpus:
        raise RuntimeError(f"Empty corpus: {args.corpus_file}")
    if args.max_k < PRIMARY_K:
        raise ValueError(f"--max-k must be at least {PRIMARY_K} to draw the category-level Violation@5 figure.")
    hyde_selected = wants_method(method_filter, "HyDE")
    nsir_selected = wants_method(method_filter, "NS-IR")
    if hyde_selected and not args.hyde_api_key:
        raise ValueError("--hyde-api-key is required when HyDE is selected.")
    if nsir_selected and not args.nsir_api_key:
        raise ValueError("--nsir-api-key is required when NS-IR is selected.")

    fig_dir = resolve_fig_dir(args.benchmark_file, args.corpus_file, args.fig_dir)
    report_path = resolve_report_path(args.benchmark_file, args.corpus_file, args.report_file)
    hyde_cache_path = resolve_hyde_cache_path(args.benchmark_file, args.corpus_file, args.hyde_cache_file)
    doc_ids = [row["doc_id"] for row in corpus]
    nsir_cache_path = resolve_nsir_cache_path(args.benchmark_file, args.corpus_file, args.nsir_cache_file)
    existing_report = load_existing_report(report_path) if args.merge_existing_report else None
    if existing_report:
        print(f"Loaded existing report from {report_path}")

    dense_device = args.device.strip() or None
    encode_batch_size: int = args.encode_batch_size
    use_fp16: bool = args.fp16
    rankers: dict[str, Callable[[str], list[int]]] = {}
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
        raise RuntimeError("No methods selected; enable at least one baseline or NS-IR.")

    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else report_path.parent / "checkpoints"
    run_checkpoint_dir = checkpoint_dir / f"run_{args.run_index}"
    current_summary = {
        method_name: compute_method_report(
            method_name,
            benchmark,
            doc_ids,
            rank_fn,
            max_k=args.max_k,
            checkpoint_path=(run_checkpoint_dir / f"{method_name}.jsonl") if method_name == "NS-IR" else None,
        )
        for method_name, rank_fn in rankers.items()
    }

    current_models: dict[str, object] = {}
    current_models["BM25"] = "BM25"
    current_models["BGE"] = args.bge_model
    current_models["Contriever"] = args.contriever_model
    if "CoDeR" in rankers:
        _new_arch_extra: dict = (
            {
                "arch": "v2_union_normalized",
                "retrieve_k_b": args.coder_new_k_b,
                "norm_method": args.coder_new_norm_method,
                "filter_percentile": args.coder_new_filter_percentile,
            }
            if args.coder_use_new_arch
            else {}
        )
        current_models["CoDeR"] = {
                "topic_model": args.topic_model,
                "constraint_model": args.constraint_model,
                "alpha": args.dual_alpha,
                **({"tau": args.dual_tau} if not args.coder_use_new_arch else {}),
                "retrieve_k": args.dual_retrieve_k,
                **_new_arch_extra,
            }
        if "HyDE" in rankers:
            current_models["HyDE"] = {
                "encoder": args.hyde_encoder_model,
                "generator": args.hyde_generator_model,
                "api_base_url": args.hyde_base_url or HYDE_BASE_URL,
                "task": args.hyde_task,
                "n": args.hyde_n,
                "max_tokens": args.hyde_max_tokens,
                "temperature": args.hyde_temperature,
                "top_p": args.hyde_top_p,
                "cache_file": str(hyde_cache_path),
                "implementation_note": (
                    "Aligned with texttron/hyde on the query side: web-search prompt + "
                    "AutoQueryEncoder(pooling='mean') + mean embedding of [query] and generated hypothetical documents. "
                    "Retrieval remains over the local motivation corpus "
                    "instead of the official MS MARCO Faiss index so the topical/constraint labels stay valid."
                ),
            }

    if "NS-IR" in rankers:
        current_models["NS-IR"] = {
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
            "implementation_note": (
                "Aligned with NS-IR-main: initial dense retrieval on the topic encoder, then query/doc FOL generation, "
                "OT-based logic alignment, connective masking, and candidate-only reranking. The local motivation utils "
                "module mirrors the original control flow and prompt parsing."
            ),
            "cache_file": str(nsir_cache_path),
        }

    _dual_new_extra: dict = (
        {
            "arch": "v2_union_normalized",
            "retrieve_k_b": args.coder_new_k_b,
            "norm_method": args.coder_new_norm_method,
            "filter_percentile": args.coder_new_filter_percentile,
        }
        if args.coder_use_new_arch
        else {}
    )
    current_dual_config = {
        name: config
        for name, config in {
            "CoDeR": {
                "topic_model": args.topic_model,
                "constraint_model": args.constraint_model,
                "alpha": args.dual_alpha,
                **({"tau": args.dual_tau} if not args.coder_use_new_arch else {}),
                "retrieve_k": args.dual_retrieve_k,
                **_dual_new_extra,
            },
        }.items()
        if name in current_models
    }

    current_report = {
        "benchmark_file": args.benchmark_file,
        "corpus_file": args.corpus_file,
        "dataset_name": resolve_eval_dataset_name(args.benchmark_file, args.corpus_file),
        "run_metadata": {
            "run_index": args.run_index,
            "total_runs": args.total_runs,
        },
        "models": current_models,
        "metric_definition": {
            "violation_doc": "A document listed in constraint_violating_doc_ids; if absent, fallback to topical_relevant_doc_ids minus constraint_satisfying_doc_ids.",
            "recall@5": "Recall on topical_relevant_doc_ids at top-5.",
            "recall@10": "Recall on topical_relevant_doc_ids at top-10.",
            "ndcg@5": "nDCG@5 computed from graded_relevance labels.",
            "ndcg@10": "nDCG@10 computed from graded_relevance labels.",
            "violation_at_k": "Probability that at least one violating document appears within top-k, averaged over queries.",
            "first_violating_rank": f"Rank position of the first violating document within top-{args.max_k}; {args.max_k + 1} means none found.",
            "build_time": "Wall-clock build time in seconds for model loading, document encoding, index construction, and cache initialization before online queries.",
            "spend_time": "Wall-clock execution time in seconds for the online query stage over all queries in this report.",
            "total_time": "Sum of build_time and spend_time in seconds.",
            "api_cost": "Accumulated API cost in USD reported by the provider response when available; otherwise 0.0.",
            "api_token": "Accumulated API tokens reported by the provider response when available; otherwise 0.",
            "coder": (
                "CoDeR v1 (default): combines encoder A and encoder B scores with alpha weighting and tau filtering. "
                "CoDeR v2 (--coder-use-new-arch): union candidate pool (A top-k_A ∪ B top-k_B), "
                "query-level score normalization (zscore or rank), relative percentile constraint filtering, "
                "and soft-rerank fallback instead of reverting to Encoder A order."
            ),
        },
        "dual_config": current_dual_config,
        "target_categories": list(TARGET_CATEGORIES),
        "k_values": list(k for k in K_VALUES if k <= args.max_k),
        "summary": current_summary,
    }

    report = merge_reports(existing_report, current_report, METHOD_ORDER)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    compact = {
        name: {
            "recall@5": report["summary"][name]["overall"].get("recall@5", 0.0),
            "recall@10": report["summary"][name]["overall"].get("recall@10", 0.0),
            "ndcg@5": report["summary"][name]["overall"].get("ndcg@5", 0.0),
            "ndcg@10": report["summary"][name]["overall"].get("ndcg@10", 0.0),
            "v@1": report["summary"][name]["overall"].get("v@1", 0.0),
            "v@2": report["summary"][name]["overall"].get("v@2", 0.0),
            "v@3": report["summary"][name]["overall"].get("v@3", 0.0),
            "fvr_mean": report["summary"][name]["overall"].get("fvr_mean", report["summary"][name].get("first_violating_rank", {}).get("mean", 0.0)),
            "build_time": report["summary"][name]["overall"].get("build_time", 0.0),
            "spend_time": report["summary"][name]["overall"].get("spend_time", 0.0),
            "total_time": report["summary"][name]["overall"].get("total_time", report["summary"][name]["overall"].get("build_time", 0.0) + report["summary"][name]["overall"].get("spend_time", 0.0)),
            "api_cost": report["summary"][name]["overall"].get("api_cost", 0.0),
            "api_token": report["summary"][name]["overall"].get("api_token", 0),
        }
        for name in report["summary"]
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    print(f"Saved summary to: {report_path}")


if __name__ == "__main__":
    main()
