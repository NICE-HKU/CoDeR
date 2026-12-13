from __future__ import annotations

import time
from typing import Callable, Literal

import numpy as np

from common import load_sentence_encoder

RankFn = Callable[[str], list[int]]

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def build_coder_ranker(
    topic_model_name: str,
    constraint_model_name: str,
    corpus: list[dict],
    alpha: float,
    tau: float,
    retrieve_k: int,
    topic_device: str | None = None,
    constraint_device: str | None = None,
    batch_size: int = 512,
    use_fp16: bool = False,
) -> RankFn:
    build_start = time.perf_counter()
    topic_model = load_sentence_encoder(topic_model_name, device=topic_device, use_fp16=use_fp16)
    constraint_model = load_sentence_encoder(constraint_model_name, device=constraint_device, use_fp16=use_fp16)
    doc_texts = [row["text"] for row in corpus]
    topic_doc_emb = topic_model.encode(
        doc_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True, batch_size=batch_size
    )
    constraint_doc_emb = constraint_model.encode(
        doc_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True, batch_size=batch_size
    )

    def rank(query: str) -> list[int]:
        q_topic = topic_model.encode(
            [f"{QUERY_PREFIX}{query}"], convert_to_numpy=True, normalize_embeddings=True, batch_size=batch_size
        )[0]
        q_constraint = constraint_model.encode(
            [f"{QUERY_PREFIX}{query}"], convert_to_numpy=True, normalize_embeddings=True, batch_size=batch_size
        )[0]

        topic_scores = np.dot(topic_doc_emb, q_topic)
        constraint_scores = np.dot(constraint_doc_emb, q_constraint)

        topic_idx = np.argsort(-topic_scores)
        retrieve_idx = topic_idx[: min(retrieve_k, len(topic_idx))]
        if len(retrieve_idx) == 0:
            return []

        final_scores = alpha * topic_scores[retrieve_idx] + (1.0 - alpha) * constraint_scores[retrieve_idx]
        keep_local = [j for j, i in enumerate(retrieve_idx) if float(constraint_scores[i]) >= tau]
        if keep_local:
            kept_idx = retrieve_idx[keep_local]
            kept_scores = final_scores[keep_local]
            order = np.argsort(-kept_scores)
            fused_idx = kept_idx[order]
        else:
            fused_idx = retrieve_idx

        fused_set = set(fused_idx)
        return list(fused_idx) + [i for i in topic_idx if i not in fused_set]

    rank.build_stats = {"build_time": time.perf_counter() - build_start}
    return rank


def build_coder_ranker_v2(
    topic_model_name: str,
    constraint_model_name: str,
    corpus: list[dict],
    alpha: float,
    retrieve_k_a: int = 100,
    retrieve_k_b: int = 100,
    filter_percentile: float = 0.5,
    norm_method: Literal["zscore", "rank"] = "rank",
    topic_device: str | None = None,
    constraint_device: str | None = None,
    batch_size: int = 512,
    use_fp16: bool = False,
) -> RankFn:
    """New CoDeR ranker architecture: union candidates, normalized fusion, and relative filtering.

    Improvements over build_coder_ranker:
    1. Candidate recall: uses A top-k_A ∪ B top-k_B to avoid missing satisfying documents retrieved by Encoder B only.
    2. Score normalization: applies query-level z-score or rank-based normalization inside the candidate pool to reduce scale mismatch between encoders.
    3. Relative thresholding: keeps the top filter_percentile fraction by constraint score instead of using the fixed absolute threshold tau.
    4. Safe fallback: if filtering produces no candidates, falls back to soft reranking by final_score instead of reverting to the raw Encoder A order.

    Parameters
    ----------
    topic_model_name : Path to Encoder A, which models topic relevance.
    constraint_model_name : Path to Encoder B, which models constraint satisfaction.
    corpus : Document list; each item must contain a "text" field.
    alpha : Topic score weight in [0, 1]; (1 - alpha) is the constraint score weight.
    retrieve_k_a : Number of candidates retrieved by Encoder A.
    retrieve_k_b : Number of candidates retrieved by Encoder B.
    filter_percentile : Fraction of candidates to keep by constraint-score rank in [0, 1]; for example, 0.5 keeps the top 50%.
    norm_method : Normalization method, either "zscore" or "rank". "rank" is recommended because it does not rely on score calibration.
    topic_device : Compute device for Encoder A.
    constraint_device : Compute device for Encoder B.
    batch_size : Encoding batch size.
    use_fp16 : Whether to load the models in fp16.
    """
    build_start = time.perf_counter()
    topic_model = load_sentence_encoder(topic_model_name, device=topic_device, use_fp16=use_fp16)
    constraint_model = load_sentence_encoder(constraint_model_name, device=constraint_device, use_fp16=use_fp16)
    doc_texts = [row["text"] for row in corpus]
    topic_doc_emb = topic_model.encode(
        doc_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True, batch_size=batch_size
    )
    constraint_doc_emb = constraint_model.encode(
        doc_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True, batch_size=batch_size
    )

    def _zscore_normalize(scores: np.ndarray) -> np.ndarray:
        """Apply z-score normalization to a 1D array; return zeros when the standard deviation is zero."""
        std = float(np.std(scores))
        if std < 1e-12:
            return np.zeros_like(scores)
        return (scores - float(np.mean(scores))) / std

    def _rank_normalize(scores: np.ndarray) -> np.ndarray:
        """Convert scores to rank-based normalized values in the form 1/rank.
        Higher scores receive smaller ranks (rank=1 is the highest) and therefore larger normalized values.
        """
        # Use argsort twice to obtain each element's rank; rank=1 corresponds to the highest score.
        order = np.argsort(-scores)          # Indices sorted from high to low.
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(scores) + 1)  # 1-based rank.
        return 1.0 / ranks.astype(float)

    def rank(query: str) -> list[int]:
        q_topic = topic_model.encode(
            [f"{QUERY_PREFIX}{query}"], convert_to_numpy=True, normalize_embeddings=True, batch_size=batch_size
        )[0]
        q_constraint = constraint_model.encode(
            [f"{QUERY_PREFIX}{query}"], convert_to_numpy=True, normalize_embeddings=True, batch_size=batch_size
        )[0]

        # Step 1: Compute full-corpus scores for subsequent candidate-pool normalization.
        topic_scores_all = np.dot(topic_doc_emb, q_topic)       # shape: (N,)
        constraint_scores_all = np.dot(constraint_doc_emb, q_constraint)  # shape: (N,)

        # Step 2: Build the candidate pool from A top-k_A ∪ B top-k_B.
        k_a = min(retrieve_k_a, len(topic_scores_all))
        k_b = min(retrieve_k_b, len(constraint_scores_all))
        top_a_idx = set(np.argsort(-topic_scores_all)[:k_a].tolist())
        top_b_idx = set(np.argsort(-constraint_scores_all)[:k_b].tolist())
        candidate_idx = sorted(top_a_idx | top_b_idx)  # Keep deterministic ordering.

        if not candidate_idx:
            return []

        candidate_arr = np.array(candidate_idx, dtype=np.int64)
        topic_cand = topic_scores_all[candidate_arr]
        constraint_cand = constraint_scores_all[candidate_arr]

        # Step 3: Apply query-level normalization inside the candidate pool.
        if norm_method == "zscore":
            topic_norm = _zscore_normalize(topic_cand)
            constraint_norm = _zscore_normalize(constraint_cand)
        else:  # rank is the default and is more stable.
            topic_norm = _rank_normalize(topic_cand)
            constraint_norm = _rank_normalize(constraint_cand)

        # Step 4: Fuse the normalized scores.
        final_scores = alpha * topic_norm + (1.0 - alpha) * constraint_norm

        # Step 5: Relative thresholding: keep the top filter_percentile candidates by constraint score.
        n_keep = max(1, int(np.ceil(len(candidate_arr) * filter_percentile)))
        # Select the local indices of the top n_keep items sorted by constraint_norm descending.
        constraint_rank_order = np.argsort(-constraint_norm)
        keep_local = constraint_rank_order[:n_keep]

        if len(keep_local) > 0:
            kept_arr = candidate_arr[keep_local]
            kept_scores = final_scores[keep_local]
            order = np.argsort(-kept_scores)
            fused_idx = kept_arr[order]
        else:
            # Step 6: Fallback to soft reranking instead of reverting to the raw Encoder A order.
            order = np.argsort(-final_scores)
            fused_idx = candidate_arr[order]

        # Append documents outside the candidate pool by topic_score to return a complete ranking.
        fused_set = set(fused_idx.tolist())
        tail = [i for i in np.argsort(-topic_scores_all).tolist() if i not in fused_set]
        return list(fused_idx.tolist()) + tail

    rank.build_stats = {"build_time": time.perf_counter() - build_start}
    return rank
