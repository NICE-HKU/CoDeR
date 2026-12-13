# CoDeR: Local Negation-Aware Dense Retrieval Beyond Semantic Similarity

Official implementation of **CoDeR** (**AAAI 2027 Main Track**).

**Authors:** Xingkun Yin, Xuebin Tang, Hongyang Du\*  
**Affiliation:** The University of Hong Kong  
**Extended Version (arXiv):** <https://arxiv.org/abs/2606.13204>  
**Code:** <https://github.com/NICE-HKU/CoDeR>

## Overview

Dense retrievers rely primarily on semantic similarity, which often ranks topically related but **conflicting** passages ahead of **aligned** evidence under sentential negation, exclusion, or antonymic opposition.

**CoDeR** is a local negation-aware dense retrieval framework that separates topical relevance from negation alignment without external LLM calls at inference time:

- **Topical Encoder ($E_T$):** Preserves topical candidate coverage.
- **Negation Alignment Encoder ($E_C$):** A bi-encoder trained with two-stage negation-contrast supervision (word-level WordNet contrasts followed by sentence-level contrasts) to distinguish aligned evidence from topically similar conflicting evidence.
- **Modular Integration Policies:**
  - **CoDeR-Seq** (default): Scores and filters topical candidates $\mathcal{C}_T(q)$ with $E_C$ and fuses topical and alignment scores.
  - **CoDeR-Union** (`--coder-new-arch`): Retrieves candidates from both $E_T$ and $E_C$, merges $\mathcal{C}_T(q) \cup \mathcal{C}_C(q)$, applies rank normalization and query-relative alignment filtering, and ranks by the fused score.

---

## Environment Setup

Create and activate a conda environment:

```bash
conda create -n coder python=3.10 -y
conda activate coder
```

Install Java JDK 21 (required by `pyserini` for BM25 evaluation):

```bash
conda install -n coder -c conda-forge openjdk=21 -y
java -version
```

Install Python dependencies from the repository root:

```bash
pip install -r requirements.txt
```

> **Note:** If you need a specific CUDA build of PyTorch (for example CUDA 12.6), install PyTorch first with the corresponding index URL (e.g., `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126`) and then run `pip install -r requirements.txt`.

---

## Model Preparation

### 1. Download Base Encoders

Use `scripts/download_model.py` to download the base dense encoders into `models/`:

```bash
python scripts/download_model.py BAAI/bge-large-en-v1.5
python scripts/download_model.py facebook/contriever
python scripts/download_model.py sentence-transformers/all-MiniLM-L6-v2
```

*(By default models are downloaded from `https://huggingface.co`. Pass `--endpoint https://hf-mirror.com` if you prefer a mirror.)*

### 2. Train the Negation Alignment Encoder ($E_C$)

Two-stage training data (`data/train_data/word_level_triplets.jsonl` and `data/train_data/sentence_level_triplets.jsonl`, with all test queries/documents excluded) is included in this repository. Train $E_C$ initialized from `bge-large-en-v1.5`:

```bash
python encoder_trainer/train_BGE_Constraint_Encoder.py \
  --base-model models/BAAI_bge-large-en-v1.5 \
  --output-root models/trained_bge_constraint_encoder \
  --stage both
```

This saves the Stage-1 checkpoint to `models/trained_bge_constraint_encoder-stage1` and the final Stage-2 checkpoint to `models/trained_bge_constraint_encoder`.

Default model paths are configured in `DEFAULT_MODELS` in `eval/eval_common.py`:

```text
models/
├── sentence-transformers_all-MiniLM-L6-v2
├── BAAI_bge-large-en-v1.5
├── facebook_contriever
└── trained_bge_constraint_encoder
```

You can override any model path at runtime via `--topic-model`, `--bge-model`, `--contriever-model`, and `--constraint-model`.

---

## Dataset Preparation

### Diagnostic & Published Negation-Aware Benchmarks (Included)

The repository already includes:

- **Self-constructed diagnostic datasets** (`data/self_built_datasets/`): `antonym`, `negation`, `exclusion`
- **Published negation-aware benchmarks** (`data/published_benchmark/`): `NevIR`, `ExcluIR`, `NegConstraint`

### General Retrieval Benchmarks (BEIR)

For topical-retrieval preservation experiments, download BEIR datasets from <https://github.com/beir-cellar/beir> and place them under `data/beir/`:

- `nfcorpus`, `fiqa`, `arguana`, `scidocs`, `scifact`
- `cqadupstack/android` (from `cqadupstack.zip` at <https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets>)

```text
data/beir/
├── nfcorpus/
├── fiqa/
├── arguana/
├── scidocs/
├── scifact/
└── cqadupstack/
    └── android/
```

---

## Evaluation

All evaluation shell scripts are located in `scripts/` and should be run from the repository root.

### 1. Negation-Aware Retrieval (Diagnostics & Published Benchmarks)

- **Run CoDeR-Seq** (default sequential integration) on Antonym / Negation / Exclusion or NevIR / ExcluIR:

```bash
scripts/run_eval_constraint.sh \
  --dataset-dir data/self_built_datasets/antonym \
  --methods BM25 BGE Contriever CoDeR \
  --device cuda:0 \
  --fp16
```

- **Run CoDeR-Union** (union candidate integration, enabled via `--coder-new-arch`):

```bash
scripts/run_eval_constraint.sh \
  --dataset-dir data/published_benchmark/ExcluIR \
  --methods BM25 BGE Contriever CoDeR \
  --coder-new-arch \
  --device cuda:0 \
  --fp16
```

- **Include API-based LLM baselines (HyDE and NS-IR):**

```bash
scripts/run_eval_constraint.sh \
  --dataset-dir data/self_built_datasets/negation \
  --methods BM25 BGE Contriever CoDeR HyDE NS-IR \
  --enable-hyde \
  --enable-nsir \
  --api-key YOUR_API_KEY
```

### 2. General Retrieval Preservation (BEIR)

- **Run CoDeR-Seq on BEIR** (default dataset: `data/beir/scifact`):

```bash
scripts/run_eval_beir.sh \
  --dataset-dir data/beir/scifact \
  --methods BM25 BGE Contriever CoDeR \
  --device cuda:0 \
  --fp16
```

- **Run CoDeR-Union on BEIR** (e.g., `cqadupstack/android`):

```bash
scripts/run_eval_beir.sh \
  --dataset-dir data/beir/cqadupstack/android \
  --methods BM25 BGE Contriever CoDeR \
  --coder-new-arch \
  --device cuda:0 \
  --fp16
```

Pass additional arguments directly to `eval.py` or `eval_beir.py` via `--extra-args` (for example, `--extra-args --merge-existing-report`). Both shell scripts also support `--report-file`, `--checkpoint-dir`, `--device`, `--encode-batch-size`, `--fp16`, `--coder-new-arch`, `--enable-hyde`, and `--enable-nsir`.

### 3. Direct Python Entry Points

For fine-grained control over all hyperparameters (such as $\alpha$, $\tau$, candidate pool sizes, and relative filter percentile $\gamma_q$), invoke the Python scripts directly:

```bash
python eval/eval.py --include-methods BM25 BGE Contriever CoDeR
python eval/eval_beir.py --include-methods BM25 BGE Contriever CoDeR
```

---

## Project Structure

```text
CoDeR/
├── data/
│   ├── self_built_datasets/    # Controlled diagnostics (antonym, negation, exclusion)
│   ├── published_benchmark/    # Held-out NevIR, ExcluIR, and NegConstraint splits
│   └── train_data/             # Two-stage negation-contrast training triplets
├── encoder_trainer/            # Negation alignment encoder (E_C) training script
├── eval/
│   ├── eval.py                 # Negation-aware retrieval evaluation entry point
│   ├── eval_beir.py            # BEIR general retrieval evaluation entry point
│   ├── eval_common.py          # Shared model defaults, metrics, and method filters
│   ├── rankers/                # BM25, BGE, Contriever, CoDeR (Seq/Union), HyDE, NS-IR
│   └── utils/                  # Data loaders, NS-IR logic utilities, and plotting helpers
├── scripts/
│   ├── download_model.py       # Base encoder download helper
│   ├── run_eval_constraint.sh  # Negation-aware retrieval evaluation wrapper
│   └── run_eval_beir.sh        # BEIR evaluation wrapper
├── README.md
└── requirements.txt
```

Evaluation outputs are written to `outputs/reports/` (JSON summaries including aggregate nDCG, MAP, V@$k$, FVR, per-query rankings, and timing/API statistics) and `outputs/figures/`.

---

## Citation

If you find this code or paper useful, please cite:

```bibtex
@inproceedings{yin2027coder,
  title     = {{CoDeR}: Local Negation-Aware Dense Retrieval Beyond Semantic Similarity},
  author    = {Yin, Xingkun and Tang, Xuebin and Du, Hongyang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License & Acknowledgments

This codebase is released under the [MIT License](LICENSE).

This repository builds on public benchmarks and resources from [BEIR](https://github.com/beir-cellar/beir), [NevIR](https://github.com/orionw/NevIR), [ExcluIR](https://github.com/zwh-sdu/ExcluIR), NegConstraint (NS-IR), and WordNet. Third-party benchmark files under `data/published_benchmark/` remain subject to their original licenses; please cite the respective original works when using those datasets.
