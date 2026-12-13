#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

DATASET_DIR="${PROJECT_ROOT}/data/beir/scifact"
CORPUS_FILE=""
QUERY_FILE=""
QRELS_FILE=""
REPORT_FILE=""
FIG_DIR=""
CHECKPOINT_DIR=""
HYDE_CACHE_FILE=""
NSIR_CACHE_FILE=""
QUERY_LABEL_FILE=""
METHODS=(BM25 BGE Contriever CoDeR)
DEVICE=""
ENCODE_BATCH_SIZE=512
USE_FP16=0
CODER_NEW_ARCH=0
ENABLE_HYDE=0
ENABLE_NSIR=0
API_KEY="${OPENAI_API_KEY:-}"
EXTRA_ARGS=()

usage() {
  cat >&2 <<'EOF'
Usage: scripts/run_eval_beir.sh [options]

Examples:
  scripts/run_eval_beir.sh
  scripts/run_eval_beir.sh --dataset-dir data/beir/nfcorpus
  scripts/run_eval_beir.sh --dataset-dir data/beir/cqadupstack/android --methods BM25 BGE CoDeR
  scripts/run_eval_beir.sh --coder-new-arch --device cuda:0 --fp16
  scripts/run_eval_beir.sh --enable-hyde --enable-nsir --api-key YOUR_API_KEY

Options:
  --dataset-dir <dir>        Directory containing corpus.jsonl, queries.jsonl and qrels/test.tsv.
  --corpus-file <path>       Explicit corpus JSONL file.
  --query-file <path>        Explicit queries JSONL file.
  --qrels-file <path>        Explicit qrels TSV file.
  --report-file <path>       Output report JSON path.
  --fig-dir <dir>            Output figure directory.
  --checkpoint-dir <dir>     Directory for resumable per-method checkpoints.
  --hyde-cache-file <path>   HyDE generation cache JSONL path.
  --nsir-cache-file <path>   NS-IR generation cache JSONL path.
  --query-label-file <path>  Optional query label JSONL for category/formulation summary.
  --methods <m...>           Methods to run, e.g. BM25 BGE Contriever CoDeR HyDE NS-IR.
  --device <device>          Dense model device, e.g. cuda:0 or cpu.
  --encode-batch-size <n>    Encoding batch size. Default: 512.
  --fp16                     Load dense models in fp16.
  --coder-new-arch           Enable CoDeR v2 architecture.
  --enable-hyde              Enable HyDE baseline. Requires --api-key or OPENAI_API_KEY.
  --enable-nsir              Enable NS-IR baseline. Requires --api-key or OPENAI_API_KEY.
  --api-key <key>            API key for HyDE/NS-IR.
  --extra-args <args...>     Pass remaining arguments directly to eval_beir.py.
  -h, --help                 Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dataset-dir)
      DATASET_DIR="$2"
      shift 2
      ;;
    --corpus-file)
      CORPUS_FILE="$2"
      shift 2
      ;;
    --query-file)
      QUERY_FILE="$2"
      shift 2
      ;;
    --qrels-file)
      QRELS_FILE="$2"
      shift 2
      ;;
    --report-file)
      REPORT_FILE="$2"
      shift 2
      ;;
    --fig-dir)
      FIG_DIR="$2"
      shift 2
      ;;
    --checkpoint-dir)
      CHECKPOINT_DIR="$2"
      shift 2
      ;;
    --hyde-cache-file)
      HYDE_CACHE_FILE="$2"
      shift 2
      ;;
    --nsir-cache-file)
      NSIR_CACHE_FILE="$2"
      shift 2
      ;;
    --query-label-file)
      QUERY_LABEL_FILE="$2"
      shift 2
      ;;
    --methods)
      shift
      METHODS=()
      while [[ $# -gt 0 && "$1" != --* ]]; do
        METHODS+=("$1")
        shift
      done
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --encode-batch-size)
      ENCODE_BATCH_SIZE="$2"
      shift 2
      ;;
    --fp16)
      USE_FP16=1
      shift
      ;;
    --coder-new-arch)
      CODER_NEW_ARCH=1
      shift
      ;;
    --enable-hyde)
      ENABLE_HYDE=1
      shift
      ;;
    --enable-nsir)
      ENABLE_NSIR=1
      shift
      ;;
    --api-key)
      API_KEY="$2"
      shift 2
      ;;
    --extra-args)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${CORPUS_FILE}" ]]; then
  CORPUS_FILE="${DATASET_DIR}/corpus.jsonl"
fi
if [[ -z "${QUERY_FILE}" ]]; then
  QUERY_FILE="${DATASET_DIR}/queries.jsonl"
fi
if [[ -z "${QRELS_FILE}" ]]; then
  QRELS_FILE="${DATASET_DIR}/qrels/test.tsv"
fi

CMD=(
  python -u eval/eval_beir.py
  --corpus-file "${CORPUS_FILE}"
  --query-file "${QUERY_FILE}"
  --qrels-file "${QRELS_FILE}"
  --include-methods "${METHODS[@]}"
  --encode-batch-size "${ENCODE_BATCH_SIZE}"
)

if [[ -n "${REPORT_FILE}" ]]; then
  CMD+=(--report-file "${REPORT_FILE}")
fi
if [[ -n "${FIG_DIR}" ]]; then
  CMD+=(--fig-dir "${FIG_DIR}")
fi
if [[ -n "${CHECKPOINT_DIR}" ]]; then
  CMD+=(--checkpoint-dir "${CHECKPOINT_DIR}")
fi
if [[ -n "${HYDE_CACHE_FILE}" ]]; then
  CMD+=(--hyde-cache-file "${HYDE_CACHE_FILE}")
fi
if [[ -n "${NSIR_CACHE_FILE}" ]]; then
  CMD+=(--nsir-cache-file "${NSIR_CACHE_FILE}")
fi
if [[ -n "${QUERY_LABEL_FILE}" ]]; then
  CMD+=(--query-label-file "${QUERY_LABEL_FILE}")
fi
if [[ -n "${DEVICE}" ]]; then
  CMD+=(--device "${DEVICE}")
fi
if (( USE_FP16 )); then
  CMD+=(--fp16)
fi
if (( CODER_NEW_ARCH )); then
  CMD+=(--coder-use-new-arch --coder-new-k-b 100 --coder-new-norm-method rank --coder-new-filter-percentile 0.5)
fi
if (( ENABLE_HYDE )); then
  if [[ -z "${API_KEY}" ]]; then
    echo "Error: --enable-hyde requires --api-key or OPENAI_API_KEY." >&2
    exit 1
  fi
  CMD+=(--enable-hyde --hyde-api-key "${API_KEY}")
fi
if (( ENABLE_NSIR )); then
  if [[ -z "${API_KEY}" ]]; then
    echo "Error: --enable-nsir requires --api-key or OPENAI_API_KEY." >&2
    exit 1
  fi
  CMD+=(--enable-nsir --nsir-api-key "${API_KEY}")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "Running BEIR-format evaluation:"
printf '  %q' "${CMD[@]}"
echo
exec "${CMD[@]}"
