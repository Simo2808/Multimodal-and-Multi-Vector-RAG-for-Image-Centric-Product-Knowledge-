# Notebook map

For each notebook in `experiments/`: what it does, its role in the thesis, and the package module
whose logic comes from it. "Reference" means the module copies code from that notebook;
"–" means the notebook stays as documentation only (baselines, discarded directions, analyses).

## 00_dataset

| Notebook | Content | Role | Module |
|---|---|---|---|
| dataset-tesi-prima-prova | first catalog sample (3000 products, first valid ones) | superseded | – |
| dataset_v2 | builds `dataset_fashion_v3.jsonl`: 4 groups (shoes, dresses, tops, activewear), adults only, reservoir sampling, title de-duplication, main photo download | catalog used everywhere | `catalog` (field names only) |

## 01_early_baselines

| Notebook | Content | Role | Module |
|---|---|---|---|
| tesi-seconda-prova | ColPali + MUVERA + Qdrant, one and two stages | baseline B1 (first version) | – |
| tesi-baseline-2 | BGE-M3 + Marqo-FashionSigLIP, parallel channels, RRF | early B2 | – |
| tesi-baseline-3 | Qwen3-VL-Embedding-2B, multi-vector, max | early B3 (= S0) | – |
| baseline-2-def, baseline-3-def | final B2 and B3 definitions on queries_v2 | baselines | – |
| baseline-modello-unificato | single model, one collection, first modality-gap calibration | origin of the single-space idea | – |
| test-analisi-di-non-inferiorita | single model vs parallel channels, non-inferiority | baseline comparison | – |
| bootstrap-test | per-query metrics and paired bootstrap | first statistics code | `evaluation` (reference) |
| metriche-di-efficienza, -v2 | latency, VRAM, encoding time of B2 and B3 | efficiency table | – |

## 02_query_sets_and_judge

| Notebook | Content | Role | Module |
|---|---|---|---|
| creazione-test-set-v2 | 233 queries in 5 strata (V, T, M, I, D) from Qwen2.5-VL-7B, validators, image check | `queries_v2` (development set) | `background` (text generation pattern) |
| test-2-vlm-as-judge | first VLM judge on generic queries | judge development | – |
| test-vlm-as-a-judge-v3 | VLM judge v3 (rubric 0/1/2), bootstrap | judge used afterwards | `evaluation` (reference) |

## 03_filters

| Notebook | Content | Role | Module |
|---|---|---|---|
| filtro-0-oracolo-b3 | oracle filter (audience, group, fine labels) | upper bound | – |
| filtro-1-rules, filtro-1-rules-new-dataset | rule-based filter from catalog labels | discarded direction | – |
| filtro-2-gliner-new-dataset | GLiNER filter | discarded direction | – |
| filtro-3-1-llm, filtro-3-2-llm-new-dataset, filtro-3-3-llm-new-dataset | LLM filters (prompt C, probabilities, graded 0/1/2) | discarded direction | – |
| vlm-as-a-judge-filtro-3-3-llm | judge on generic queries: no filter vs LLM filters A and B | filter evaluation | – |
| confronto-gliner-llm | cases where the filters drop the right product | filter analysis | – |

## 04_channels_calibration_fusion

| Notebook | Content | Role | Module |
|---|---|---|---|
| ablation-tipi | full run and one channel removed at a time (6 types) | evidence for image, title, description | `selection` (reference) |
| exp-1-calibrazione | per-query vs global calibration, 3 and 6 types | global z calibration | `calibration` (reference) |
| exp-3-fusione | max, mean, log-sum-exp of calibrated channels | LSE, τ = 1 | `scoring`, `retriever` (reference) |
| exp-3-1-validazione-fusione | judge validation of 3 channels + LSE (with filter B) | S3 validation | – |
| confronto-calibrazione-per-query-vs-globale | three-query demonstration of the two calibrations | explanatory figure | – |
| baseline-vs-config-finale-confronto | baseline vs filter B vs final configuration | contribution of each part | – |

## 05_confirmation_and_reranker

| Notebook | Content | Role | Module |
|---|---|---|---|
| test-finale-new-test-set | pre-registered confirmation S0 vs S3 on sets A and B | confirmation of S3 | `retriever` (check) |
| exp-4-reranker | reranker on top of S3, development on set A | S4 configuration | `reranker` (reference) |
| test-c | generation of set C (400 queries, Gemma 3 12B) | set C | `background` (text prompt, Gemma) |
| baselne-sistemi-test-c | S0, S1, S3, S4 on set C, judge, pre-registered tests | main results | `records`, `channels`, `reranker`, `evaluation` (reference) |
| baseline-b1-b2-b3 | B1, B2, B3 on the same catalog and queries | baseline table | – |
| baseline-bm25 | lexical baseline B0 (BM25) | baseline table | – |

## 06_image_and_mixed_queries

| Notebook | Content | Role | Module |
|---|---|---|---|
| query-con-immagini | test V: secondary photos, photo filter, V-img/V0/V1/V3/V4 | photo-only queries | `encoders`, `calibration` (reference) |
| test-set-query-img | test M construction: R → T pairs, Gemma text, checks | `testM_query.csv` | `background` (pairs and prompt, reference) |
| query-sfondo-img-txt | background for test M (`bgM_query.csv`) | mixed calibration | `background` (reference) |
| query-miste-testing | M-6, M-4, M-joint, M-RR on test M | mixed-query results | `encoders`, `reranker` (reference) |
| analisi-dello-spazio-query-miste | geometry of the joint vector, modality gap | analysis | – |
| test-esempi-query-miste | worked example M_127 for the slides | example | – |
| tesi-sfondo-foto-principali | background with main photos instead of secondary | justifies main photos | `background` (check) |

## 07_efficiency

| Notebook | Content | Role | Module |
|---|---|---|---|
| selective-search-0 | selective search and per-channel IVF vs exhaustive S3 | result; the chosen strategy (IVF per channel) | `ivf`, `evaluation.efficiency` |

## 08_generation

| Notebook | Content | Role | Module |
|---|---|---|---|
| generation-0 | 20-query pilot with Gemma 3 12B (gen-v3; cards 150/60/40 words), OOC judgments | prompt pilot | `generation` |
| tesi-generazione | one generator at a time (Gemma, GPT) with `gen_lib.py` | final generation | `generation` (reference) |
| generation-eval | decision F1, faithfulness, contradictions, clean answers (Claude judge) | generation evaluation | `evaluation` (reference) |
| gen_lib.py | prompt, product cards, adapters, parsing | shared library | `generation` (reference) |
