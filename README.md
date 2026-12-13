# Multimodal and Multi-Vector RAG for Image-Centric Product Knowledge

A retrieval-augmented system for product catalogs where the photo matters as much as the text.
Every product is represented by several vectors in one shared embedding space, one per aspect
(photo, title, description, …); a query (text, photo, or photo + text) is compared with each
aspect, the per-aspect scores are calibrated and fused, a multimodal reranker reorders the best
candidates, and a vision-language model answers the customer from the retrieved products, citing
them.

This repository holds the system as a Python package (`ragmm`), the configuration that
reproduces the MSc thesis it comes from, and the thesis notebooks.

## 1. What the system does

```
catalog ──► records: one vector per product aspect (image, title, description blocks, …)
                         │   Qwen3-VL-Embedding-2B, one space for images and text
query ───► query vector ─┤
                         ▼
          S3  per-aspect cosine → max per product and aspect → z-score calibration
              (statistics from background queries) → log-sum-exp fusion (τ = 1)
                         ▼   top 50
          S4  Qwen3-VL-Reranker-2B reorders the candidates
                         ▼   top 5
          answer  Gemma 3 12B (or a GPT model) writes a short answer citing [P1]…[P5],
                  with an explicit outcome: recommend / partial / none
```

- **Query types.** Text queries; photo-only queries; photo + text queries ("like this, but in
  red"), encoded jointly and calibrated with their own background set.
- **Aspects (channels).** Chosen automatically on a new catalog by backward elimination with a
  non-inferiority rule on generated background queries, or fixed in the configuration.
- **Background queries.** Needed for the calibration; given as files, or generated from the
  catalog by Gemma 3 12B (text queries, and photo + text pairs built from main photos).
- **Evaluation.** Seed-product metrics (R@k, nDCG@5, MRR), a VLM relevance judge
  (Qwen2.5-VL-7B), paired bootstrap and permutation tests with Holm correction; for answers, a
  Claude judge that extracts and verifies the atomic claims (faithfulness, contradictions) and
  the decision F1.
- **Large catalogs.** Every stage works by blocks of products; above a size threshold the search
  preselects candidates with an IVF per aspect (see section 6).

## 2. Installation

Python ≥ 3.10.

```bash
git clone https://github.com/Simo2808/Multimodal-and-Multi-Vector-RAG-for-Image-Centric-Product-Knowledge-.git
cd Multimodal-and-Multi-Vector-RAG-for-Image-Centric-Product-Knowledge-
pip install -e ".[models]"          # encoders, reranker, generator, VLM judge (GPU)
pip install -e ".[api]"             # optional: GPT generator, Claude judge of the answers
pip install -U "transformers>=4.57.3" "qwen-vl-utils>=0.0.14"

# the official code of the joint photo + text encoder and of the reranker
git clone https://github.com/QwenLM/Qwen3-VL-Embedding
```

Point `encoder.repo_dir` and `reranker.repo_dir` to the `Qwen3-VL-Embedding` clone (default:
`./Qwen3-VL-Embedding`). Gemma 3 is a gated model: accept its license on Hugging Face and log in
(`huggingface-cli login`). The API judge and generator read `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`.

Hardware: everything was developed and checked on Kaggle with 2× NVIDIA T4 (16 GB each). The
models are loaded one stage at a time and released before the next one.

Tests (no GPU, no model downloads: stand-in models on a synthetic catalog):

```bash
pip install -e ".[dev]" && pytest
```

## 3. Data format

The catalog is a JSON Lines file, one product per line, plus a folder with the main photo of each
product. The field names are mapped in the configuration (`catalog.fields`):

| Internal name | Default field | Content |
|---|---|---|
| `id` | `parent_asin` | unique product id |
| `title` | `title` | string |
| `categories` | `categories` | category path, list of strings (the first level is skipped) |
| `description` | `description` | string or list of strings (HTML tags are removed) |
| `features` | `features` | list of strings |
| `details` | `details` | dict of attributes |
| `image` | `image_path` | file name of the main photo (looked up in `catalog.images_dir`) |
| `audience`, `group` | – | optional: intended wearer and product group, used to build balanced background queries |

Query files for evaluation are CSV files with a query id, the query text (`query`), and, for
seed-product metrics, the id of the product the query was written for (`seed_id`); photo queries
add a column with the photo file name.

## 4. Running it on a new catalog

Write a small configuration that extends the default one:

```yaml
# configs/my_catalog.yaml
extends: default.yaml
catalog:
  name: my_catalog
  path: data/my_catalog.jsonl
  images_dir: data/my_images
encoder:
  query_instruction: "Retrieve products relevant to the query."
```

Then build the artifacts (under `artifacts/my_catalog/`) and use them:

```bash
ragmm --config configs/my_catalog.yaml build --progress
#   index        records and vectors (by blocks, resumable)
#   background   background queries generated with Gemma 3 12B
#   selection    channel selection (fusion.channels: auto)
#   calibration  per-channel statistics for text and photo + text queries
#   ivf          only for large catalogs (section 6)

ragmm --config configs/my_catalog.yaml search "black leather ankle boots with a low heel"
ragmm --config configs/my_catalog.yaml search --image photo.jpg "the same but in brown"
ragmm --config configs/my_catalog.yaml answer "a light linen shirt for a summer wedding"

ragmm --config configs/my_catalog.yaml generate --queries queries.csv --out answers.csv
ragmm --config configs/my_catalog.yaml evaluate-retrieval --queries test.csv --out runs/test [--judge]
ragmm --config configs/my_catalog.yaml evaluate-generation --queries queries.csv \
      --generations answers.csv --out runs/answers --judge-contexts
```

Each build stage is recorded in `artifacts/<name>/manifest.json` with a hash of the
configuration it used: a stage already built with the same settings is skipped, a changed
setting rebuilds only the stages that depend on it, and `--force` rebuilds anyway. Single stages:
`build-index`, `import-index` (existing vectors), `background`, `select`, `calibrate`,
`build-ivf`. Any configuration value can be overridden with `--set section.key=value`.

From Python:

```python
from ragmm.config import load_config
from ragmm.pipeline import RetrievalPipeline

pipe = RetrievalPipeline.from_config(load_config("configs/my_catalog.yaml"))
pipe.search("black leather ankle boots", k=10)        # DataFrame: rank, product, title, S3 score, logit
pipe.search(photo="photo.jpg", text="in brown")
pipe.answer("a light linen shirt for a summer wedding")
```

All settings, with comments, are in `configs/default.yaml`. One-line instructions live in the
YAML; longer prompts live in `prompts/` and are referenced by path (their sha256 is recorded with
the outputs that use them).

## 5. Reproducing the thesis

`configs/thesis.yaml` extends the default configuration with the thesis catalog, the fashion
query instruction, the fixed channels (image, title, description) and the thesis background
queries (533 text queries; 495 photo + text queries). The data files are not in the repository:
`data/README.md` lists them with their sha256.

```bash
ragmm --config configs/thesis.yaml import-index --emb data/emb_v3.npy \
      --rec-prod data/rec_prod_v3.npy --rec-type data/rec_type_v3.npy   # or: build-index
ragmm --config configs/thesis.yaml build
ragmm --config configs/thesis.yaml evaluate-retrieval --queries data/testC_query.csv --out runs/testC
```

The package was written step by step from the thesis notebooks, and each step was checked against
the published numbers on the real data (`checks/step_XX.ipynb`, run on Kaggle; the log of every
step, with the outputs of the checks and the few documented deviations, is `docs/DEVLOG.md`).
The last check runs the whole system through `ragmm` commands and reproduces the calibration,
S3 and S4 on set C, M-joint and M-RR on test M, and the pilot answers word for word.

## 6. Large catalogs

The thesis catalog has 2483 products; the package is meant to run on much larger ones.

- **Index.** Built by blocks of products, each block saved as soon as it is done (an interrupted
  build resumes); can be stored in float16 and opened as a memory map (`index.dtype`,
  `index.mmap`).
- **No query × product matrices.** Exhaustive search, calibration statistics, channel selection
  and evaluation all go through the catalog by blocks (`retrieval.block_products`) and give the
  same results as the full computation.
- **IVF per channel.** With `retrieval.preselect.kind: auto` (default), catalogs of at least
  `auto_min_products` products (50 000) use an IVF per channel: k-means on each channel's vectors,
  the `nprobe` nearest clusters per channel give the candidates, and S3 is computed exactly on
  them (the calibration is global, so a candidate keeps its exhaustive score). Defaults:
  `nlist` = 4·√products, `nprobe` = `nlist`/16; k-means is trained on a sample for large
  catalogs. On the thesis catalog, at 18% of the dot products of the exhaustive search, the IVF
  keeps 92% of the exhaustive top 50 (seed R@50 90.8 vs 92.4), and 98% at 29%.
  `ragmm.evaluation.efficiency` draws the cost/quality curve on any catalog to choose `nprobe`.

## 7. Results and notebooks

Main results of the thesis on its catalog (2483 fashion products; seed-product metrics, %):

| Queries | System | R@1 | R@10 | MRR |
|---|---|---|---|---|
| Set C, known-item (text) | S0: raw max over aspects | 39.0 | 68.0 | 48.11 |
| | S3: calibrated LSE fusion | 40.5 | 83.5 | 54.07 |
| | S4: S3 + reranker on the top 50 | 52.5 | – | 65.54 |
| Test M (photo + text) | M-joint: joint encoding, S3 | 30.97 | 72.57 | 44.98 |
| | M-RR: M-joint + reranker | 41.15 | 85.40 | 55.80 |

Answer generation (pilot, 20 answers, Gemma 3 12B 4-bit): decision F1 macro 0.729,
faithfulness 0.888, contradiction rate 0.038, answers without contradictions 66.7% (the pilot's
judge saw longer product cards than the generator; the package gives both the same cards, see
`docs/DEVLOG.md`, step 9).

`experiments/` holds the 47 thesis notebooks, grouped by topic (dataset, early baselines, query
sets and judge, filters, channels and calibration, reranker, photo and mixed queries,
efficiency, generation); `docs/NOTEBOOK_MAP.md` says what each one does, its role in the thesis
and the module that copies its logic. Catalog photos were removed from the notebook outputs.

Repository layout:

```
src/ragmm/          the package: catalog, records, encoders, index, calibration, retriever, ivf,
                    reranker, background, selection, generation/, evaluation/, pipeline, cli
configs/            default.yaml (any catalog), thesis.yaml (reproduction)
prompts/            multi-line prompts (background generation, judges, generator)
checks/             the real-data check of every development step (Kaggle notebooks)
experiments/        the thesis notebooks
docs/               DEVLOG.md (development log), NOTEBOOK_MAP.md
data/README.md      the data files and their sha256 (no data in git)
tests/              unit and end-to-end tests with stand-in models
```

## 8. License

[CC BY 4.0](LICENSE). The catalog data come from the Amazon Reviews 2023 dataset (*Clothing,
Shoes and Jewelry* metadata) and are not redistributed here; the models are used under their own
licenses (Qwen3-VL-Embedding, Qwen3-VL-Reranker, Gemma 3, Qwen2.5-VL).
