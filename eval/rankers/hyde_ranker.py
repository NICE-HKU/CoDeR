from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable

import numpy as np
from openai import OpenAI

from common import resolve_local_model_path

try:
    from pyserini.encode import AutoQueryEncoder
except ImportError:  # pragma: no cover - optional dependency
    AutoQueryEncoder = None

HYDE_WEB_SEARCH_PROMPT = """Please write a passage to answer the question.
Question: {}
Passage:"""

RankFn = Callable[[str], list[int]]



def _as_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0



def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0



def _merge_api_usage(stats: dict[str, float | int], payload: dict) -> None:
    usage = payload.get("usage") if isinstance(payload, dict) else None
    usage = usage if isinstance(usage, dict) else {}

    prompt_tokens = _as_int(usage.get("prompt_tokens"))
    completion_tokens = _as_int(usage.get("completion_tokens"))
    total_tokens = _as_int(usage.get("total_tokens"))
    if total_tokens == 0:
        total_tokens = prompt_tokens + completion_tokens

    prompt_tokens_details = usage.get("prompt_tokens_details")
    prompt_tokens_details = prompt_tokens_details if isinstance(prompt_tokens_details, dict) else {}
    cached_tokens = _as_int(
        prompt_tokens_details.get("cached_tokens")
        or usage.get("cached_tokens")
        or payload.get("cached_tokens")
    )
    non_cached_prompt_tokens = max(prompt_tokens - cached_tokens, 0)

    cost = 0.0
    for candidate in (
        usage.get("cost"),
        usage.get("total_cost"),
        usage.get("response_cost"),
        payload.get("cost"),
        payload.get("total_cost"),
        payload.get("response_cost"),
    ):
        parsed = _as_float(candidate)
        if parsed > 0.0:
            cost = parsed
            break

    if cost == 0.0:
        prompt_cost = non_cached_prompt_tokens / 1_000_000 * 2.50
        completion_cost = completion_tokens / 1_000_000 * 10.00
        cache_read_cost = cached_tokens / 1_000_000 * 1.25
        cost = prompt_cost + completion_cost + cache_read_cost

    stats["request_count"] = _as_int(stats.get("request_count", 0)) + 1
    stats["prompt_tokens"] = _as_int(stats.get("prompt_tokens", 0)) + prompt_tokens
    stats["completion_tokens"] = _as_int(stats.get("completion_tokens", 0)) + completion_tokens
    stats["total_tokens"] = _as_int(stats.get("total_tokens", 0)) + total_tokens
    stats["api_tokens"] = _as_int(stats.get("api_tokens", 0)) + total_tokens
    stats["api_cost_usd"] = _as_float(stats.get("api_cost_usd", 0.0)) + cost


def _is_retryable_api_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in {408, 409, 429, 500, 502, 503, 504}:
        return True

    response = getattr(exc, "response", None)
    response_status = getattr(response, "status_code", None)
    if isinstance(response_status, int) and response_status in {408, 409, 429, 500, 502, 503, 504}:
        return True

    message = str(exc).lower()
    retryable_markers = (
        "timeout",
        "timed out",
        "connection",
        "temporarily unavailable",
        "bad gateway",
        "gateway timeout",
        "internal server error",
        "rate limit",
        "server disconnected",
    )
    return any(marker in message for marker in retryable_markers)



def _compute_retry_delay(attempt_index: int, base_delay: float, max_delay: float) -> float:
    capped_attempt = min(attempt_index, 8)
    delay = min(base_delay * (2 ** capped_attempt), max_delay)
    jitter = random.uniform(0.0, min(base_delay, delay * 0.2))
    return delay + jitter



class HydeOpenAIGenerator:
    """OpenAI-compatible generator aligned with texttron/hyde defaults.

    Original repository defaults:
    - n=8
    - max_tokens=512
    - temperature=0.7
    - top_p=1
    - stop=["\n\n\n"]

    Here we keep the same exposed defaults but issue one request per sample for
    compatibility with GPT-style chat APIs that may not reliably support n>1 or
    completion logprobs in the same way as the original codebase.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str,
        base_url: str = "",
        n: int = 8,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        wait_till_success: bool = False,
        request_timeout: float = 120.0,
        max_retries: int = 6,
        retry_base_delay: float = 1.0,
        retry_max_delay: float = 16.0,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url
        self.n = n
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.stop = stop if stop is not None else ["\n\n\n"]
        self.wait_till_success = wait_till_success
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.request_timeout)
        self.stats: dict[str, float | int] = {
            "request_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "api_tokens": 0,
            "api_cost_usd": 0.0,
        }

    def generate(self, prompt: str) -> list[str]:
        outputs: list[str] = []
        consecutive_failures = 0
        while len(outputs) < self.n:
            try:
                result = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_completion_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    stop=self.stop,
                )
                response_payload = result.model_dump()
                _merge_api_usage(self.stats, response_payload)
                text = (result.choices[0].message.content or "").strip()
                if text:
                    outputs.append(text)
                else:
                    outputs.append("")
                consecutive_failures = 0
            except Exception as exc:
                if not _is_retryable_api_error(exc):
                    raise

                consecutive_failures += 1
                if not self.wait_till_success and consecutive_failures > self.max_retries:
                    raise

                delay = _compute_retry_delay(
                    consecutive_failures - 1,
                    base_delay=self.retry_base_delay,
                    max_delay=self.retry_max_delay,
                )
                print(
                    f"[HyDE] retryable API error after {len(outputs)}/{self.n} generations "
                    f"(attempt {consecutive_failures}): {exc}. sleeping {delay:.2f}s before retry..."
                )
                time.sleep(delay)
        return outputs


class HydePromptor:
    def __init__(self, task: str = "web search"):
        if task != "web search":
            raise ValueError(f"Unsupported HyDE task: {task}")
        self.task = task

    def build_prompt(self, query: str) -> str:
        return HYDE_WEB_SEARCH_PROMPT.format(query)


class HydeCache:
    def __init__(self, cache_path: str | Path | None = None):
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            print(f"Loading HyDE cache from {self.cache_path}...")
            with self.cache_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    query = row.get("query")
                    if query:
                        self._cache[query] = row

    def get(self, query: str) -> dict | None:
        return self._cache.get(query)

    def set(self, query: str, payload: dict) -> None:
        self._cache[query] = payload
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _require_pyserini_auto_query_encoder() -> type:
    if AutoQueryEncoder is None:
        raise ImportError(
            "Pyserini is required for the HyDE ranker in official-encoder mode. "
            "Install it with `pip install pyserini` and ensure Java is available."
        )
    return AutoQueryEncoder


def build_hyde_ranker(
    corpus: list[dict],
    encoder_name: str,
    api_key: str,
    generator_model_name: str,
    base_url: str = "",
    cache_path: str | Path | None = None,
    hyde_task: str = "web search",
    hyde_n: int = 8,
    hyde_max_tokens: int = 512,
    hyde_temperature: float = 0.7,
    hyde_top_p: float = 1.0,
    hyde_stop: list[str] | None = None,
    wait_till_success: bool = False,
    request_timeout: float = 120.0,
    max_retries: int = 6,
    retry_base_delay: float = 1.0,
    retry_max_delay: float = 16.0,
) -> RankFn:
    """Build a HyDE ranker aligned with texttron/hyde under the local-corpus setup."""

    build_start = time.perf_counter()
    auto_query_encoder_cls = _require_pyserini_auto_query_encoder()
    resolved_encoder_name = resolve_local_model_path(encoder_name)
    encoder = auto_query_encoder_cls(encoder_dir=resolved_encoder_name, pooling="mean")
    doc_texts = [row["text"] for row in corpus]
    doc_emb = np.asarray([np.asarray(encoder.encode(text), dtype=np.float32) for text in doc_texts], dtype=np.float32)

    promptor = HydePromptor(task=hyde_task)
    generator = HydeOpenAIGenerator(
        api_key=api_key,
        model_name=generator_model_name,
        base_url=base_url,
        n=hyde_n,
        max_tokens=hyde_max_tokens,
        temperature=hyde_temperature,
        top_p=hyde_top_p,
        stop=hyde_stop,
        wait_till_success=wait_till_success,
        request_timeout=request_timeout,
        max_retries=max_retries,
        retry_base_delay=retry_base_delay,
        retry_max_delay=retry_max_delay,
    )
    cache = HydeCache(cache_path)

    def rank(query: str) -> list[int]:
        cached = cache.get(query)
        if cached is None:
            prompt = promptor.build_prompt(query)
            hypothetical_docs = generator.generate(prompt)
            cached = {
                "query": query,
                "prompt": prompt,
                "hypothetical_documents": hypothetical_docs,
                "generator": {
                    "model_name": generator_model_name,
                    "base_url": base_url,
                    "n": hyde_n,
                    "max_tokens": hyde_max_tokens,
                    "temperature": hyde_temperature,
                    "top_p": hyde_top_p,
                    "stop": hyde_stop if hyde_stop is not None else ["\n\n\n"],
                },
            }
            cache.set(query, cached)

        hypothesis_documents = list(cached.get("hypothetical_documents", []))
        encode_inputs = [query] + hypothesis_documents
        emb = np.asarray([np.asarray(encoder.encode(text), dtype=np.float32) for text in encode_inputs], dtype=np.float32)
        q_emb = np.mean(emb, axis=0)
        scores = np.dot(doc_emb, q_emb)
        return list(np.argsort(-scores))

    rank.api_stats = generator.stats
    rank.build_stats = {"build_time": time.perf_counter() - build_start}
    return rank
