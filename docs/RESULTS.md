# Results registry

Every numerical result of every experiment of the thesis, in the order the experiments were run, with
the notebook and the cell it comes from (`experiments/<folder>/<notebook>.ipynb`, cell `[n]`). It is the
single place to take numbers from when writing the thesis: a number that is not here has not been
measured.

Conventions:
- Seed metrics (the rank of the product a known-item query was written from) are in percent:
  R@k (= hit@k) and MRR (cut at 100 unless stated), nDCG@5 on the seed only.
- Judge metrics come from the VLM judge (Qwen2.5-VL-7B-Instruct 4-bit, rubric 0/1/2, expected score
  E = p1 + 2·p2): mean score@10 (mean E over the top-10), P@10 (grade ≥ 1 and grade = 2), nDCG@10 with
  the ideal list taken from the pool of the systems judged in that notebook (so nDCG values from
  different notebooks are not comparable).
- Paired comparisons: bootstrap over queries (B = 10,000), 95% percentile interval; where stated,
  two-sided paired permutation (sign-flip) p-value and Holm correction.
- `[superseded]` marks results replaced by a later run; they are kept for the history.

Index by thesis chapter is at the end ([Index](#index-by-thesis-chapter-and-research-question)).

---

## 0. Catalog and query sets

### 0.1 Catalog (`00_dataset/dataset_v2`)

Amazon Reviews 2023, `Clothing_Shoes_and_Jewelry` metadata: 7,218,481 products scanned [4].
Eligible per group (adults only, one group, non-empty title / description / main category / image):
shoes 784,397 · dresses 96,443 · tops & knitwear 235,542 · activewear 130,309.
Rejected: not clothing / novelty 1,734,572 · no group 1,605,914 · empty description 1,254,237 · no
Women/Men 1,186,668 · no main category 180,894 · two groups 9,287 · empty title 213 · no image 5.

3,200 candidates (800 per group, titles deduplicated) [5]; 617 photo downloads failed; **final
catalog 2,483 products** (`dataset_fashion_v3.jsonl`): shoes 750, dresses 750, tops 612, activewear
371 [7]. Audience of the candidates: women 2,302 (dresses all women), men 898 [6]. The cleaned version
(`dataset_fashion_v3_clean.jsonl`, used by the early baselines) has 2,482 products (1 dropped) [11].

Earlier attempt (`00_dataset/dataset-tesi-prima-prova`): target 3,000 products via HF streaming; no
outputs kept.

### 0.2 Query sets

| Set | Size | How it was built | Notebook |
|---|---|---|---|
| `queries_v2` | 233 known-item (5 strata: V visual 50, M mixed 50, I implicit 50, D difficult 42, T textual 41; dev 123 / test 110) | Qwen2.5-VL-7B from product photos, checks and retries | `02/creazione-test-set-v2` |
| generic queries | 300 exploratory, no seed | Gemini | used from `01/tesi-baseline-3` on |
| set A | 400 (200 known-item + 200 exploratory, 100 per group), held-out, configuration frozen before | new LLM and prompt | `05/test-finale-new-test-set` |
| set B | 50 (products excluded from set C) | — | — |
| set C | 400 (200 known-item + 200 exploratory), customer-like | Gemma 3 12B, profiles with exact quotas | `05/test-c` |
| test V | 400 photo-only queries (a secondary photo of the product) | Amazon secondary photos, VLM photo filter | `06/query-con-immagini` |
| test M | 226 photo + text queries | secondary photo of R + completion text (Gemma 3 12B) → T | `06/test-set-query-img`, `06/query-miste-testing` |
| background | 533 text (233 `queries_v2` + 300 generic); 495 photo + text (`bgM_query`) | | `05/baselne-sistemi-test-c` |

`queries_v2` generation [11]: acceptance (`ok`) and mean tries per stratum: D 0.66 / 2.30, I 0.58 /
2.68, M 0.90 / 1.60, T 0.76 / 1.96, V 0.96 / 1.12. Automatic checks [13]: 7 T queries copy the title,
1 colour in T.

---

## 1. Early baselines (`01_early_baselines`)

All on `queries_v2` (233), catalog v3 clean (2,482 products), K = 10.

### 1.1 ColPali + MUVERA (`tesi-seconda-prova`)

Single-stage and two-stage (MUVERA FDE + ColPali rerank) pipeline on Qdrant. Outputs were not kept in
the notebook; the ColPali run used for the first VLM-judge test is `two_stage_p100` (§2.2).

### 1.2 B2, parallel channels (`tesi-baseline-2`, first version: BGE-M3 text + Marqo-FashionSigLIP image)

Hit@10 by stratum [17]:

| stratum | b2_image | b2_rrf_multi | b2_rrf_single | b2_text_multi | b2_text_single |
|---|---|---|---|---|---|
| V | 0.96 | 0.62 | 0.58 | 0.16 | 0.26 |
| T | 0.56 | 0.85 | 0.83 | 0.68 | 0.63 |
| M | 0.96 | 0.92 | 0.80 | 0.50 | 0.60 |
| I | 0.44 | 0.44 | 0.40 | 0.28 | 0.40 |
| D | 0.71 | 0.71 | 0.74 | 0.50 | 0.45 |

Paired bootstrap (`bootstrap-test` [5], hit@10 and MRR, points):

| A − B | ALL hit@10 | ALL MRR |
|---|---|---|
| b2_rrf_multi − b2_rrf_single | +4.3 [−0.9, 9.4] n.s. | −1.3 [−4.8, 2.3] n.s. |
| b2_rrf_multi − b2_image | −3.0 [−8.6, 2.6] n.s. | −8.0 [−13.7, −2.2] image better |
| b2_rrf_multi − b2_text_multi | +29.2 [23.2, 35.2] | +17.6 [13.7, 21.5] |

By stratum, image beats fusion on V (hit −34.0, MRR −50.3) and fusion beats image on T (+29.3 / +22.8).

### 1.3 B3, unified model (`tesi-baseline-3`: Qwen3-VL-Embedding-2B, 10,669 vectors, 4.3 per product)

Description length (words) [5]: mean 74.1, median 55, p90 172, max 382; 47 products under 5 words.
Hit@10 by stratum [15]:

| stratum | b3_all | b3_image | b3_rrf | b3_text |
|---|---|---|---|---|
| V | 0.86 | 0.86 | 0.78 | 0.36 |
| T | 0.80 | 0.54 | 0.66 | 0.80 |
| M | 0.70 | 0.78 | 0.82 | 0.60 |
| I | 0.32 | 0.26 | 0.36 | 0.32 |
| D | 0.64 | 0.57 | 0.64 | 0.64 |

Top-10 of b3_all on the 300 generic queries saved for the judge (`run_generiche_top10.csv`) [17].

### 1.4 Non-inferiority, unified vs parallel (`test-analisi-di-non-inferiorita`)

Hit@10 by stratum [5]:

| system | D | I | M | T | V | ALL |
|---|---|---|---|---|---|---|
| b2_text_single | 45 | 40 | 60 | 63 | 26 | 46 |
| b2_text_multi | 50 | 28 | 50 | 68 | 16 | 41 |
| b2_image | 71 | 44 | 96 | 56 | 96 | 73 |
| b2_rrf_single | 74 | 40 | 80 | 83 | 58 | 66 |
| b2_rrf_multi | 71 | 44 | 92 | 85 | 62 | 70 |
| b3_all | 64 | 32 | 70 | 80 | 86 | 66 |
| b3_image | 57 | 26 | 78 | 54 | 86 | 61 |
| b3_text | 64 | 32 | 60 | 80 | 36 | 53 |
| b3_rrf | 64 | 36 | 82 | 66 | 78 | 65 |

Modality-gap shift (`unified`: image scores + Δ, Δ from dev queries without labels) [7]: text top-1 >
image top-1 in 80% of queries; mean gap by stratum D 0.139, I 0.170, M 0.067, T 0.204, V −0.052;
**Δ = 0.10**; unified hit@10 70.4, MRR 52.4.

Unified vs parallel [9] (diff [95% CI], NI@m = non-inferior at margin m points):

| comparison | set | hit@10 | MRR |
|---|---|---|---|
| unified − b2_rrf_multi | all 233 | 0.0 [−5.6, 5.6] (NI@10) | +8.5 [2.7, 14.3] |
| unified − b2_rrf_single | all | +4.3 [−2.1, 10.7] (NI@3) | +7.2 [1.1, 13.5] |
| unified − b2_image | all | −3.0 [−9.0, 3.0] (NI@10) | +0.5 [−4.5, 5.6] (NI@5) |
| unified − b2_rrf_multi | test 110 | +4.5 [−2.7, 11.8] | +7.7 [−0.3, 15.7] |

Same-model and cross-model comparisons, hit@10, all queries [11]: b3_all − b3_rrf +0.9 [−4.7, 6.4];
b3_all − b2_rrf_multi −4.3 [−10.3, 1.7]; b3_rrf − b2_rrf_multi −5.2 [−10.7, 0.4]; unified − b3_all
+4.3 [0.9, 8.2]. By stratum b3_all beats b2_rrf_multi on V (+24.0) and loses on M (−22.0).

### 1.5 Final B2 (generalist models) and B3 (`baseline-2-def`, `baseline-3-def`, `baseline-modello-unificato`)

B2 = Qwen3-Embedding-0.6B (text) + OpenCLIP ViT-bigG-14 (image), RRF; B3 = Qwen3-VL-Embedding-2B,
`b3_all` (single pool, max per product, no calibration).

| system | R@1 | R@5 | R@10 | nDCG@5 | MRR |
|---|---|---|---|---|---|
| B2 `b2_rrf_multi` [15] | 29.6 | 51.5 | 64.8 | 40.9 | 40.6 |
| B3 `b3_all` [14] | 39.5 | 58.8 | 66.5 | 49.2 | 48.1 |

By stratum, R@10 / MRR: B2 V 70.0/36.4, M 90.0/67.0, I 36.0/16.5, D 61.9/38.6, T 65.9/45.1;
B3 V 86.0/68.0, M 72.0/49.6, I 32.0/14.4, D 64.3/42.5, T 80.5/69.0.

### 1.6 Efficiency (`metriche-di-efficienza` [48] [superseded], `metriche-di-efficienza-v2` [43])

T4 GPU, 2,482 products, 233 queries; encoding time = model forward only; Qdrant in memory (exact).

| | B3 `b3_all` | B2 `b2_rrf_multi` |
|---|---|---|
| models | 1 | 2 |
| parameters (M) | 2,128 | 3,135 |
| model weights in VRAM (GB) | 4.26 | 6.48 |
| vectors (per product) | 10,669 (4.30) | 10,669 (4.30) |
| vector size | 2048 | 1024 text + 1280 image |
| index per product (KB) | 35.2 | 18.6 |
| encoding text / images (s) | 459.1 / 178.8 | 65.4 / 169.5 |
| encoding per product (ms) | 257.0 | 94.7 |
| total latency, median (ms) | 181.1 | 204.2 |
| R@10 / MRR (check) [41] [25] | 66.5 / 48.1 | 64.8 / 40.6 |

First version [48] (with the Δ-shifted `unified` and BGE-M3/CLIP B2): peak VRAM 6.51 vs 11.5 GB; index
87.4 vs 46.2 MB; calibration 65.6 s; latency median 559.3 vs 156.7 ms (search + fusion 506 ms in the
unified pool); unified hit@10 70.0 / MRR 52.4 vs b2_rrf_multi 65.2 / 41.2.

---

## 2. Query sets and the VLM judge (`02_query_sets_and_judge`)

### 2.1 First judge test on ColPali (`test-2-vlm-as-judge`)

900 pairs (top-3 of `two_stage_p100` on the 300 generic queries) judged [10]; qualitative check on 8
queries [8]. No aggregate metrics in the notebook.

### 2.2 Judge on B3 (`test-vlm-as-a-judge-v3`)

3,000 pairs (top-10 of `b3_all` on the 300 generic queries) [10]. Grade distribution 0 / 1 / 2:
47.4% / 28.9% / 23.7%; mean grade by position 1.08 (rank 1) → 0.54 (rank 10) [12].

| metric (b3_all) | mean | 95% CI [16] |
|---|---|---|
| nDCG@10 (grade) | 0.411 | [0.383, 0.440] |
| nDCG@10 (expected score) | 0.415 | [0.391, 0.438] |
| P@10 (grade ≥ 1) | 0.526 | [0.493, 0.558] |
| P@10 (grade = 2) | 0.237 | [0.211, 0.264] |

---

## 3. Query-derived catalog filters (`03_filters`) — path closed

Hard filters on audience and category extracted from the query, applied before retrieval. Reference
without filter: B3 `b3_all` on the clean catalog (R@1 39.5, R@5 58.8, R@10 66.5, nDCG@5 49.2, MRR
48.1) or, on dataset v3 with 6 vector types and raw cosine, **S0** (38.2 / 57.1 / 66.1 / 47.7 / 46.7).

### 3.1 Oracle filter (`filtro-0-oracolo-b3`)

Filter = audience + group + fine labels of the seed product (upper bound). Products admitted: median
51 (min 1, max 750 of 2,482); 41 queries with ≤ 10 admitted (seed in the top-10 by construction) [15].

| | R@1 | R@5 | R@10 | nDCG@5 | MRR |
|---|---|---|---|---|---|
| oracle | 52.8 | 72.1 | 81.5 | 62.5 | 61.3 |
| no filter | 39.5 | 58.8 | 66.5 | 49.2 | 48.1 |
| difference | +13.3 | +13.3 | +15.0 | +13.3 | +13.2 |

Largest gain on I (+28.0 R@10), smallest on T (+9.8).

### 3.2 Rules (`filtro-1-rules`, `filtro-1-rules-new-dataset`)

Dictionary built only from the catalog (label names + category words, OR over groups).
- Clean catalog, audience + group [21]: filter on 95.3% of queries, seed excluded in 5 (2.1%), admitted
  median 1,120; extraction 0.029 ms. R@1 39.5, R@5 58.4, R@10 65.2, nDCG@5 48.9, MRR 47.8
  (−0.3 MRR vs no filter; V −4.0). On the 300 generic queries 96.0% get a filter [19].
- Dataset v3, category nodes [12] [24]: filter on 91.8%, admitted median 297, seed excluded in 47;
  extraction 0.252 ms; retrieval 511 vs 267 ms. R@1 30.5, R@5 45.5, R@10 52.4, nDCG@5 38.2, MRR 37.4
  (**−9.3 MRR**, −13.7 R@10). Judge on the 300 generic queries [32] (pool of the two systems):
  no filter nDCG@10 0.769, P@10 0.517 / 0.228, mean score 0.767; rules 0.679, 0.460 / 0.198, 0.691;
  differences −0.090 [−0.119, −0.062], −0.057 [−0.078, −0.038], −0.030 [−0.043, −0.019],
  −0.075 [−0.103, −0.049]. Top-10 balance [34]: 968 products removed (mean score 0.64, 57.5% grade 0),
  885 entered (mean 0.40, 72.9% grade 0).

### 3.3 GLiNER (`filtro-2-gliner-new-dataset`)

`urchade/gliner_large-v2.1`, labels = category names + Women/Men; extraction 259.3 ms per query [11].

| threshold | filter on (queries_v2) | seed excluded | admitted (median) | R@1 | R@5 | R@10 | nDCG@5 | MRR |
|---|---|---|---|---|---|---|---|---|
| none | — | — | 2,483 | 38.2 | 57.1 | 66.1 | 47.7 | 46.7 |
| 0.3 | 98.7% | 46 | 381 | 33.0 | 48.1 | 54.5 | 40.9 | 40.2 |
| 0.5 | 94.4% | 62 | 239 | 30.0 | 45.1 | 50.6 | 38.0 | 37.1 |
| 0.7 | 77.3% | 59 | 456 | 30.0 | 45.1 | 51.5 | 38.0 | 37.3 |

Judge, GLiNER 0.5 − no filter (300 generic queries) [32]: nDCG@10 −0.125 [−0.159, −0.091], P@10 ≥ 1
−0.077 [−0.102, −0.053], P@10 = 2 −0.048 [−0.063, −0.033], mean score −0.115 [−0.149, −0.082]. Top-10
overlap with no filter: 6.47 products per query [26].

### 3.4 LLM extractor

- Prompt C, direct filter on audience and category nodes (`filtro-3-1-llm`) [9] [25]: 1,805 ms per
  query; 2 answers without valid JSON; 14 out-of-catalog values dropped; seed excluded in 47 queries.
  R@1 33.5, R@5 48.9, R@10 55.4, nDCG@5 41.3, MRR 40.5 (−7.6 MRR vs b3_all).
- Probability per label with thresholds τ (`filtro-3-2-llm-new-dataset`) [22]: extraction 4,827 ms per
  query (108 yes/no questions). Category τ only: −0.4 on every metric (filter ineffective: ~545
  products admitted, 100% coverage); with audience τ 0.5 or 0.9: R@1 36.9, R@10 64.4, MRR 45.4
  (−1.3 MRR).
- Graded 0/1/2 with adaptive selection α (`filtro-3-3-llm-new-dataset`) [22]: extraction 5,226 ms.
  Without excluding frequent labels every α equals no filter (46.7 MRR). Excluding `Clothing`: α 0.3
  45.1, 0.5 43.8, 0.7 43.3, 0.9 42.9 MRR; α 0.5 + audience τ 1.0 41.9, τ 1.5 42.8. Default config
  (α 0.5, frequent excluded, audience τ 1.0) [23]: R@1 33.5, R@5 52.4, R@10 60.5, nDCG@5 42.9, MRR
  41.9 (−4.8); seed excluded in 18 queries.
- Judge on the 300 generic queries (`vlm-as-a-judge-filtro-3-3-llm`) [28]; A = α 0.3, frequent
  excluded, no audience; B = α 0.5, frequent excluded, audience τ 1.5; grade distribution over all
  pairs 0 / 1 / 2: 49.9 / 28.5 / 21.6% [26]:

| system | nDCG@10 | P@10 ≥ 1 | P@10 = 2 | mean score |
|---|---|---|---|---|
| baseline | 0.779 | 0.517 | 0.228 | 0.767 |
| A | 0.785 | 0.520 | 0.230 | 0.771 |
| B | 0.807 | 0.536 | 0.237 | 0.790 |

  B − baseline: nDCG@10 +0.028 [0.015, 0.041], P@10 ≥ 1 +0.019 [0.008, 0.030], P@10 = 2 +0.009
  [0.003, 0.015]; A − baseline: nDCG@10 +0.006 [0.001, 0.011], mean score +0.004 [0.000, 0.008],
  P@10 n.s.

### 3.5 Why the seed is excluded (`confronto-gliner-llm`) [8]

| filter | seed excluded | by audience | by category | of which rank 1 without filter | of which top-10 |
|---|---|---|---|---|---|
| GLiNER 0.5 | 62 | 1 | 61 | 25 | 39 |
| LLM config B | 15 | 6 | 9 | 9 | 12 |

Decision (2026-11-06): no filter in the final system; scalability handled by selective search (§7).

---

## 4. Channels, calibration, fusion (`04_channels_calibration_fusion`)

Dataset v3 (2,483 products), 6 vector types: 16,220 vectors, 6.5 per product (image 2,483, title
2,483, category 2,483, desc 3,223, feat 3,065, det 2,483). `queries_v2` (233; dev 123 / test 110);
calibration background = the 300 generic queries. Exact search in numpy.

### 4.1 Ablation by vector type (`ablation-tipi`)

Full run (6 types, raw cosine, max) = **S0**: R@1 38.6, R@5 57.5, R@10 66.5, nDCG@5 48.2, MRR 47.2
(Qdrant reference 38.2 / 57.1 / 66.1 / 47.7 / 46.7) [16].

| variant [18] [20] | R@1 | R@5 | R@10 | nDCG@5 | MRR | ΔMRR vs full [95% CI] |
|---|---|---|---|---|---|---|
| full (6 types) | 38.6 | 57.5 | 66.5 | 48.2 | 47.2 | — |
| without image | 27.9 | 44.6 | 54.1 | 36.7 | 36.5 | −10.8 [−14.7, −7.0] |
| without title | 35.2 | 53.2 | 63.5 | 44.7 | 44.2 | −3.1 [−5.4, −1.1] |
| without category | 39.1 | 59.2 | 67.4 | 49.2 | 47.8 | +0.6 [−1.4, 2.6] |
| without desc | 32.2 | 54.1 | 62.2 | 43.3 | 41.9 | −5.3 [−8.7, −2.0] |
| without feat | 39.9 | 59.2 | 66.5 | 49.9 | 48.7 | +1.5 [0.1, 3.0] |
| without det | 38.6 | 57.5 | 66.5 | 48.2 | 47.2 | 0.0 |
| **image + title + desc** | 41.6 | 60.1 | 67.4 | 51.1 | 50.0 | +2.8 [0.4, 5.3] |
| image + title + desc + category | 39.9 | 59.2 | 66.5 | 49.9 | 48.7 | +1.5 [0.1, 3.0] |

Other intervals for image + title + desc vs full: R@1 +3.0 [0.4, 6.0], R@10 +0.9 [−3.0, 4.7], nDCG@5
+2.9 [0.2, 5.5]. Same signs on dev and test [22] (e.g. without image ΔMRR −10.2 dev / −11.4 test;
image + title + desc +2.1 / +3.6). Cosine by type [24]: mean (sd) image 0.175 (0.100), title 0.299
(0.088), category 0.317 (0.103), desc 0.293 (0.089), feat 0.310 (0.087), det 0.282 (0.059); share of
top-10 decisions: image 12.5%, title 16.3%, category 28.3%, desc 25.3%, feat 17.6%, det 0.04%.

### 4.2 Calibration (`exp-1-calibrazione`)

Per-vector-type z-score; global statistics from the 300 generic queries (no labels) vs per-query
statistics vs RRF [16] [18]:

| system | R@1 | R@5 | R@10 | nDCG@5 | MRR | ΔMRR vs raw [95% CI] |
|---|---|---|---|---|---|---|
| 3 types, raw | 41.6 | 60.1 | 67.4 | 51.1 | 50.0 | — |
| 3 types, per query (catalog) | 34.8 | 57.1 | 66.1 | 46.4 | 45.2 | −4.8 [−7.7, −2.1] |
| 3 types, per query (top 100) | 39.9 | 64.8 | 71.7 | 53.1 | 50.9 | +0.8 [−2.2, 4.0] |
| **3 types, global** | 43.8 | 63.5 | 70.8 | 54.0 | 52.7 | +2.6 [0.9, 4.5] |
| 3 types, RRF | 25.8 | 48.1 | 57.1 | 37.2 | 36.2 | −13.8 [−19.4, −8.1] |
| 6 types, raw | 38.6 | 57.5 | 66.5 | 48.2 | 47.2 | — |
| 6 types, per query (catalog) | 18.0 | 45.9 | 58.4 | 32.2 | 30.7 | −16.5 [−21.0, −12.1] |
| 6 types, per query (top 100) | 28.3 | 58.4 | 65.7 | 44.0 | 41.4 | −5.8 [−9.8, −1.8] |
| 6 types, global | 42.1 | 62.7 | 69.1 | 52.7 | 51.2 | +4.0 [1.5, 6.6] |
| 6 types, RRF | 15.0 | 40.8 | 53.6 | 28.4 | 27.6 | −19.6 [−25.4, −14.1] |

3 types, global vs raw: R@10 +3.4 [0.9, 6.0], nDCG@5 +3.0 [1.0, 5.1]. Dev / test ΔMRR [20]: global
+3.1 / +2.1 (3 types), +2.8 / +5.3 (6 types). Which channel decides (3 types) [22], share of top-10 /
of rank 1: raw image 14.7 / 21.0%, title 35.0 / 26.6%, desc 50.3 / 52.4%; global image 35.1 / 30.5%,
title 17.5 / 13.7%, desc 47.4 / 55.8%.

### 4.3 Per-query vs global calibration, demonstration (`confronto-calibrazione-per-query-vs-globale`)

Global channel statistics on the 533 background queries [6]: μ / σ image 0.1695 / 0.0988, title
0.3001 / 0.0839, description 0.3024 / 0.0839. Top product per channel [10] (z per query vs z global):

| query | channel | top cosine | z per query | z global |
|---|---|---|---|---|
| out of catalog (ring) | image / title / desc | 0.399 / 0.530 / 0.594 | 3.58 / 4.04 / 5.14 | 2.33 / 2.74 / 3.47 |
| out of domain (drill) | image / title / desc | 0.360 / 0.403 / 0.408 | 5.23 / 4.63 / 4.20 | 1.93 / 1.23 / 1.26 |
| in catalog (control) | image / title / desc | 0.535 / 0.723 / 0.738 | 3.94 / 4.63 / 4.68 | 3.70 / 5.04 / 5.19 |

Per-query z gives the out-of-domain query top scores (~5.2) as high as the in-catalog one; global z
separates them (≤ 1.93 vs ≥ 3.70).

### 4.4 Fusion of calibrated channels (`exp-3-fusione`)

Channel score = max cosine over the channel's vectors; per-channel global z (300 generic queries):
μ / σ image 0.165 / 0.098, title 0.301 / 0.080, desc 0.302 / 0.080 [14]. 48 products (1.9%) without
description.

| fusion [16] | R@1 | R@5 | R@10 | nDCG@5 | MRR |
|---|---|---|---|---|---|
| max, per vector (S1 as before) | 43.8 | 63.5 | 70.8 | 54.0 | 52.7 |
| max, per channel (**S1**) | 44.2 | 63.9 | 70.4 | 54.6 | 53.3 |
| **LSE τ = 1, per channel (S3)** | 46.4 | 64.8 | 73.0 | 56.3 | 55.4 |
| mean of present channels | 36.5 | 55.4 | 60.9 | 46.5 | 45.6 |

Vs max per channel: LSE R@1 +2.1 [−1.3, 6.0], R@10 +2.6 [−0.4, 5.6], nDCG@5 +1.7 [−0.8, 4.2], MRR
+2.0 [−0.4, 4.6]; mean −7.8 MRR [−12.7, −2.9]. Dev / test ΔMRR of LSE: +3.3 / +0.6. By stratum, R@10
of LSE: V 86.0, M 86.0, I 34.0, D 71.4, T 90.2.

### 4.5 Judge check of 3 channels + LSE with filter B (`exp-3-1-validazione-fusione`)

300 generic queries; both systems with LLM filter B (admitted median 818; audience 79.3%) [18]; top-10
overlap 5.51 products; 4,900 judgments [22].

| system [24] | nDCG@10 | P@10 ≥ 1 | P@10 = 2 | mean score |
|---|---|---|---|---|
| filter B (6 types, raw) | 0.668 | 0.536 | 0.237 | 0.791 |
| 3 channels, LSE τ = 1 + filter B | 0.827 | 0.662 | 0.307 | 0.958 |
| difference | +0.160 [0.143, 0.177] | +0.125 [0.107, 0.144] | +0.069 [0.056, 0.083] | +0.167 [0.146, 0.188] |

Top-10 balance: 1,347 products out (mean score 0.54, 61.8% grade 0), 1,347 in (0.91, 33.9% grade 0).

### 4.6 Baseline vs final configuration (`baseline-vs-config-finale-confronto`)

CPU only, saved judgments. Systems: baseline (S0), filter B, final (= 3 channels LSE + filter B), and on
the seed also 3 channels LSE without filter.

Judge, 300 generic queries (nDCG pool of the three systems) [12] [14]:

| system | mean score | P@10 ≥ 1 | P@10 = 2 | nDCG@10 |
|---|---|---|---|---|
| baseline | 0.767 | 0.517 | 0.228 | 0.633 |
| filter B | 0.791 | 0.536 | 0.237 | 0.657 |
| final | 0.958 | 0.662 | 0.307 | 0.812 |

| comparison (mean score@10) | diff [95% CI] | p | won / tied / lost | p Holm (3) |
|---|---|---|---|---|
| final − baseline | +0.191 [0.168, 0.215] | 0.0001 | 260 / 0 / 40 | 0.0003 |
| filter B − baseline | +0.024 [0.009, 0.039] | 0.0010 | 126 / 112 / 62 | 0.0010 |
| final − filter B | +0.167 [0.146, 0.188] | 0.0001 | 252 / 0 / 48 | 0.0003 |

Secondary (Holm over 9, all significant): final − baseline P@10 ≥ 1 +0.145 [0.124, 0.165], P@10 = 2
+0.079 [0.064, 0.094], nDCG@10 +0.179 [0.160, 0.198]; filter B − baseline +0.019, +0.009, +0.023.

Seed, `queries_v2` [25]:

| system | R@1 | R@5 | R@10 | nDCG@5 | MRR |
|---|---|---|---|---|---|
| baseline (S0) | 38.6 | 57.5 | 66.5 | 48.2 | 47.2 |
| filter B | 35.2 | 54.1 | 61.4 | 44.7 | 43.5 |
| 3 channels, LSE (S3) | 46.4 | 64.8 | 73.0 | 56.3 | 55.3 |
| final (S3 + filter B) | 42.5 | 60.1 | 68.2 | 52.1 | 51.3 |

S3 − S0: R@1 +7.7 [3.9, 12.0], R@10 +6.4 [1.7, 11.6], nDCG@5 +8.1 [4.7, 11.6], MRR +8.1 [4.9,
11.4]; filter B − S0 MRR −3.7 [−6.4, −1.4]; final − S3 MRR −4.0 [−6.9, −1.4]. Decision: S3 without
the filter.

---

## 5. Confirmation on new queries, reranker, set C, lexical baseline (`05_confirmation_and_reranker`)

System names used from here on: **S0** = 6 vector types, raw cosine, max per product; **S1** = 3
channels (image, title, desc), per-channel global calibration, max; **S3** = S1 with LSE τ = 1;
**R10 / R20 / S4 (= R50)** = S3 with the top 10 / 20 / 50 reranked by Qwen3-VL-Reranker-2B (beyond K
the S3 order). Calibration background for sets A and C: the 533 existing queries (`queries_v2` +
generic). The thesis uses **K = 20**.

### 5.1 Pre-registered confirmation S0 vs S3 on set A (`test-finale-new-test-set`, SET = A)

Set A: 400 queries (200 known-item + 200 exploratory; 100 per group) [9]; reproduction check on
`queries_v2` passed (S0 38.6 / 66.5, S3 46.4 / 73.0) [15]; top-10 overlap S0–S3 5.02 [17]; 5,991
judgments [21].

| system [23] | mean score@10 | P@10 ≥ 1 | P@10 = 2 | nDCG@10 |
|---|---|---|---|---|
| S0 | 0.979 | 0.607 | 0.396 | 0.714 |
| S3 | 1.206 | 0.744 | 0.518 | 0.876 |

Main test [25]: S3 − S0 mean score@10 **+0.227 [0.199, 0.255]**, p = 0.0001, won / tied / lost 335 / 1
/ 64 → **confirmed**. Other metrics [27]: P@10 ≥ 1 +0.137 [0.119, 0.156], P@10 = 2 +0.122 [0.104,
0.142], nDCG@10 +0.163 [0.145, 0.180]. By subset (mean score S0 → S3): known-item 0.795 → 1.006
(+0.211 [0.182, 0.241]), exploratory 1.163 → 1.405 (+0.243 [0.197, 0.291]); dresses +0.284, shoes
+0.167, activewear +0.214, tops +0.243.

Seed, 200 known-item queries [31]:

| | R@1 | R@10 | nDCG@5 | MRR |
|---|---|---|---|---|
| S0 | 63.5 | 91.5 | 75.4 | 73.2 |
| S3 | 73.0 | 97.0 | 84.2 | 81.7 |
| S3 − S0 | +9.5 [4.0, 15.0] | +5.5 [1.5, 10.0] | +8.8 [5.4, 12.3] | +8.5 [4.9, 12.1] |

Set A was judged too easy (known-item queries share long title n-grams: ≥ 2 consecutive title words in
60% of them vs 16% in set C, see §5.4).

### 5.2 Reranker, development on set A (`exp-4-reranker`)

First-stage margin, R@k of S3 [15]: `queries_v2` R@1 46.4, R@10 73.0, R@20 80.3, R@50 86.3, R@100
91.0; set A known-item 73.0 / 97.0 / 99.0 / 100 / 100. Reranker Qwen3-VL-Reranker-2B fp16, 4.3 GB
[19]; latency 0.349 s per pair → 3.5 s (K = 10), **7.0 s (K = 20)**, 17.4 s (K = 50) per query on a
T4 [21]. Products changed in the top-10 vs S3: R20 3.61, R50 5.04 [25]. 8,299 judgments [29].

| system [31] | nDCG@10 | mean score@10 | mean score@5 | P@10 ≥ 1 | P@10 = 2 | seed MRR | seed R@1 | seed R@10 | seed nDCG@5 |
|---|---|---|---|---|---|---|---|---|---|
| S0 | 0.658 | 0.979 | 1.091 | 0.607 | 0.396 | 73.2 | 63.5 | 91.5 | 75.4 |
| S3 | 0.804 | 1.206 | 1.336 | 0.744 | 0.518 | 81.7 | 73.0 | 97.0 | 84.2 |
| R10 | 0.827 | 1.206 | 1.445 | 0.744 | 0.518 | 92.0 | 88.5 | 97.0 | 93.0 |
| **R20** | 0.874 | 1.314 | 1.472 | 0.802 | 0.588 | 92.5 | 88.5 | 98.5 | 93.8 |
| R50 | 0.886 | 1.342 | 1.476 | 0.819 | 0.608 | 92.5 | 88.5 | 98.0 | 93.8 |
| F50 (z + z) | 0.869 | 1.311 | 1.449 | 0.803 | 0.584 | 90.8 | 86.0 | 98.5 | 92.0 |

Differences vs S3 [35] (diff [95% CI], won / tied / lost):

| | nDCG@10 | mean score@10 | P@10 = 2 | seed MRR | seed R@1 |
|---|---|---|---|---|---|
| R10 | +0.023 [0.019, 0.028] | 0.000 | 0.000 | +10.3 [6.9, 13.9] | +15.5 [10.5, 21.0] |
| **R20** | +0.071 [0.061, 0.081] (324/0/76) | +0.108 [0.093, 0.123] | +0.069 [0.058, 0.082] | +10.8 [7.5, 14.4] | +15.5 [10.5, 21.0] |
| R50 | +0.083 [0.070, 0.096] (310/0/90) | +0.137 [0.117, 0.156] | +0.089 [0.074, 0.104] | +10.8 [7.4, 14.4] | +15.5 [10.5, 21.0] |
| F50 | +0.065 [0.057, 0.073] | +0.105 [0.092, 0.118] | +0.066 [0.057, 0.076] | +9.1 [6.2, 12.2] | +13.0 [8.0, 18.0] |

Development test R50 − S3 (Holm over 2) [33]: nDCG@10 +0.083 [0.070, 0.096], p Holm 0.0002; seed MRR
+10.8 [7.4, 14.4], p Holm 0.0002. Top-10 balance S3 → R50 [39]: 2,014 out (mean 0.97, 37.1% grade 0),
2,014 in (1.24, 22.2% grade 0). Circularity check [41]: relative gain R50 vs S3 nDCG@10 +10.3%
(known-item +7.4%) vs seed MRR +13.2%; Spearman reranker logit – judge score 0.71 over 7,468 pairs
(median per query 0.54).

### 5.3 B1, B2, B3 on `queries_v2` with dataset v3 (`baseline-b1-b2-b3`)

[5] B3 (= S0) R@1 38.6, R@5 57.5, R@10 66.5, nDCG@5 48.2, MRR 47.2; B2 28.8 / 54.9 / 65.2 / 42.9 /
41.5 (text channel alone 21.0 / 40.3 / 46.4 / 30.9 / 30.0; image channel alone 37.3 / 58.4 / 67.4 /
48.4 / 47.2). B1 (ColPali v1.3 + MUVERA, first stage on FDE then exact MaxSim on 200): section present,
outputs not saved.

### 5.4 Set C generation (`test-c`)

400 queries frozen (`testC_query.csv`, sha256 e82f0102…): 200 known-item (mode recall / need 100 / 100;
form description 50, sentence 100, keywords 50; audience explicit 80, unsaid 80, implicit 40) and 200
exploratory (constraints 1–4, negation 40, vague 80), 50 + 50 per group, Gemma 3 12B 4-bit
[7] [17] [19]. Regenerated after failed checks: 34 known-item, 22 exploratory; flagged 14 / 7.
Quality report [21]: words per form description 29.3, sentence 16.7, keywords 6.5 (mean 17.3 vs 6.2 in
set A); negation present in 100% of the queries that ask for it (2% of the others); explicit gender
word 100% / 0% / 0% for explicit / implicit / unsaid; known-item queries with ≥ 2 consecutive title
words 16% (set A 60%), ≥ 3 words 1% (set A 24%).

### 5.5 Set C, decomposition S0 → S1 → S3 → S4 (`baselne-sistemi-test-c`), pre-registered

Reproduction on `queries_v2` passed [17]. First-stage margin on set C known-item, R@k of S3 [21]: R@1
40.5, R@5 70.5, R@10 83.5, **R@20 88.5**, R@50 95.5, R@100 96.5. Reranker latency 0.363 s per pair →
K = 10 3.6 s, **K = 20 7.3 s**, K = 50 18.1 s per query [27]; 20,000 pairs scored (logit min −2.33,
median −0.37, max 1.72) [29]. 8,766 judgments [33].

| system [37] | mean score@10 | mean score@5 | P@10 ≥ 1 | P@10 = 2 | nDCG@10 | seed MRR | seed R@1 | seed R@10 | seed nDCG@5 |
|---|---|---|---|---|---|---|---|---|---|
| S0 | 1.111 | 1.180 | 0.712 | 0.445 | 0.695 | 48.1 | 39.0 | 68.0 | 49.1 |
| S1 | 1.218 | 1.298 | 0.772 | 0.516 | 0.765 | 54.9 | 43.5 | 79.0 | 57.2 |
| S3 | 1.270 | 1.361 | 0.799 | 0.546 | 0.798 | 54.1 | 40.5 | 83.5 | 56.4 |
| R10 | 1.270 | 1.474 | 0.799 | 0.546 | 0.828 | 64.1 | 52.0 | 83.5 | 67.1 |
| **R20** | **1.378** | 1.508 | 0.855 | 0.620 | **0.877** | **64.6** | **52.0** | **87.0** | **68.4** |
| S4 (K = 50) | 1.401 | 1.514 | 0.867 | 0.639 | 0.887 | 65.5 | 52.5 | 89.0 | 69.1 |

Pre-registered comparisons P1–P5 (two-sided permutation, bootstrap 95%, Holm over 5) [39] — all
**confirmed**, p = 0.0001, p Holm 0.0005:

| | comparison | diff [95% CI] | won / tied / lost |
|---|---|---|---|
| P1 | S3 − S0, mean score@10 | +0.159 [0.140, 0.179] | 327 / 0 / 73 |
| P2 | S1 − S0, mean score@10 | +0.108 [0.086, 0.129] | 276 / 7 / 117 |
| P3 | S3 − S1, mean score@10 | +0.052 [0.039, 0.064] | 257 / 3 / 140 |
| P4 | S4 − S3, judge nDCG@10 | +0.089 [0.077, 0.100] | 334 / 0 / 66 |
| P5 | S4 − S3, seed MRR | +11.5 [6.9, 16.0] | 80 / 89 / 31 |

With K = 20 (descriptive, same bootstrap) [41]: **R20 − S3** judge nDCG@10 +0.079 [0.069, 0.088]
(324 / 0 / 76, p 0.0001); seed MRR +10.5 [6.2, 14.9] (p 0.0002; 67 / 103 / 30); seed R@1 +11.5 [5.0,
18.0] (p 0.0012); seed R@10 +3.5 [0.0, 7.0] (p 0.095); seed nDCG@5 +12.0 [7.5, 16.6]. Mean score@10
R20 − S3 = +0.108 (interval not printed in the notebook). With p ≤ 0.0002 for the two P4/P5 metrics,
Holm over 5 keeps both significant for R20 too.

Other steps [41]: S1 − S0 mean score +0.108 [0.086, 0.129], mean score@5 +0.118 [0.091, 0.146], P@10 ≥ 1
+0.061 [0.045, 0.076], P@10 = 2 +0.070 [0.055, 0.086], nDCG@10 +0.070 [0.057, 0.083]. Share of the
total gain S4 − S0 per step: mean score S1 − S0 37.0%, S3 − S1 17.8%, S4 − S3 45.2% (total +0.29);
nDCG@10 36.6 / 17.2 / 46.2% (+0.19); seed MRR 38.8 / −4.7 / 65.8% (+17 points); seed R@1 33.3 / −22.2 /
88.9% (+14 points).

Known-item vs exploratory [43] (diff [95% CI]):

| step | known-item (200) | exploratory (200) |
|---|---|---|
| S1 − S0, mean score | 1.084 → 1.194, +0.110 [0.081, 0.139] | 1.137 → 1.242, +0.105 [0.073, 0.139] |
| S3 − S1, mean score | → 1.226, +0.032 [0.016, 0.048] | → 1.314, +0.071 [0.051, 0.091] |
| S4 − S3, nDCG@10 | 0.817 → 0.889, +0.072 [0.056, 0.088] | 0.780 → 0.885, +0.105 [0.089, 0.121] |
| S4 − S0, mean score | 1.084 → 1.337, +0.253 [0.222, 0.284] | 1.137 → 1.465, +0.328 [0.295, 0.361] |

By query profile [45], S1 − S0 mean score: need +0.073 [0.030, 0.118] vs recall +0.147 [0.112,
0.184]; description +0.158, sentence +0.099, keywords +0.074; audience explicit +0.105, implicit
+0.112, unsaid +0.108; negation +0.120 (without +0.101); vague +0.077 (not vague +0.123).

Quality vs K [47] (reranker latency per query; nDCG@10; mean score@10; mean score@5; seed MRR; seed R@1):
K = 0 (S3) 0 s, 0.798, 1.270, 1.361, 54.1, 40.5; K = 10 3.6 s, 0.828, 1.270, 1.474, 64.1, 52.0;
**K = 20 7.3 s, 0.877, 1.378, 1.508, 64.6, 52.0**; K = 50 18.1 s, 0.887, 1.401, 1.514, 65.5, 52.5.

Top-10 balance [49] (out → in: n, mean score, % grade 2, % grade 0): S0 → S1 1,913, 0.93 / 32.2% /
38.3% → 1.15 / 46.9% / 25.6%; S1 → S3 1,082, 1.00 / 37.7% / 33.9% → 1.19 / 49.1% / 24.1%; S3 → S4 2,056,
1.08 / 40.3% / 28.9% → 1.33 / 58.3%. Circularity [51]: S4 vs S3 relative gain judge
nDCG@10 +11.1% (known-item +8.8%), seed MRR +21.2%; Spearman reranker logit – judge score 0.69 over
8,082 pairs (median per query 0.53). 100 pairs exported for human validation (50 entered, 50 left)
[53].

### 5.6 Lexical baseline BM25 (`baseline-bm25`)

BM25 over all product texts (Porter stemming, English stop words; 12,129 terms, mean document length
143.9 tokens) [3].

| set | system | R@1 | R@5 | R@10 | nDCG@5 | MRR |
|---|---|---|---|---|---|---|
| `queries_v2` (233) [7] | BM25 (B0) | 34.8 | 53.6 | 60.5 | 44.7 | 43.5 |
| | S0 | 38.6 | 57.5 | 66.5 | 48.2 | 47.2 |
| set C known-item (200) [9] | BM25 | 10.5 | — | 30.5 | 16.6 | 17.3 |
| | S0 | 39.0 | — | 68.0 | 49.1 | 48.1 |
| | S4 (K = 50) | 52.5 | — | 89.0 | 69.1 | 65.5 |

BM25 by stratum on `queries_v2` [7] (R@1 / R@10 / MRR): V 14.0 / 46.0 / 24.9, M 44.0 / 80.0 / 53.6, I 10.0 /
18.0 / 13.4, D 38.1 / 69.0 / 50.2, T 75.6 / 97.6 / 83.7 (lexical wins on textual queries, loses on visual
and implicit ones). Queries whose seed shares no term with the query: 2 of 233, 3 of 200.

Judge on set C, 400 queries, pool of 7 systems (BM25 adds 6.66 never-seen products per query; 2,665
new pairs judged) [20]:

| system | mean score@10 | P@10 ≥ 1 | P@10 = 2 | nDCG@10 (pool of 7) |
|---|---|---|---|---|
| BM25 | 0.794 | 0.511 | 0.277 | 0.488 |
| S0 | 1.111 | 0.712 | 0.445 | 0.691 |
| S1 | 1.218 | 0.772 | 0.516 | 0.760 |
| S3 | 1.270 | 0.799 | 0.546 | 0.793 |
| R10 | 1.270 | 0.799 | 0.546 | 0.823 |
| R20 | 1.378 | 0.855 | 0.620 | 0.871 |
| S4 | 1.401 | 0.867 | 0.639 | 0.881 |

Differences (descriptive): S0 − BM25 mean score +0.316 [0.284, 0.349] (331 / 69), nDCG@10 +0.203
[0.181, 0.225]; S3 − BM25 +0.475 [0.443, 0.508], +0.305 [0.283, 0.327]; S4 − BM25 +0.607 [0.573,
0.640] (394 / 6), +0.393 [0.371, 0.415].

---

## 6. Photo queries and photo + text queries (`06_image_and_mixed_queries`)

### 6.1 Reference photos and test V (`query-con-immagini`, part A)

Secondary photos (`PT01`, `PT02`, …) of the catalog products [9]: 2,101 of 2,483 products have one (3.6
per product); 3,818 to download, 3,817 ok. Photo filter (Qwen2.5-VL-7B yes/no "is this a photo of the
garment") [17]: 200 not a photo of the item, 80 same image (hash), 105 near-duplicates (cosine) →
3,471 valid; **1,989 products** with a valid reference photo (shoes 693, dresses 606, tops 435,
activewear 255); 19 uncertain cases (0.2 < p < 0.8) [19]. Cosine with the main photo: median 0.880,
tertiles 0.852 / 0.904 [21]. **Test V**: 400 queries (100 per group; difficult 144, medium 122, easy
134), background 1,589 photos; sha256 `cb5f6422…` [23].

### 6.2 Photo-only queries (`query-con-immagini`, part B)

Systems: V-img = image channel only, raw cosine; V0 = 6 types raw max (as S0); V1 = 3 channels,
calibration from background photo queries, max (as S1); V3 = with LSE τ = 1 (as S3); V4 = V3 + reranker
on the top 50 with the photo as query (as S4). Calibration for photo queries vs text queries [26]:
image μ / σ 0.2005 / 0.1387 (text 0.1695 / 0.0988), title 0.2052 / 0.0919 (0.3001 / 0.0839), desc
0.2008 / 0.0875 (0.3024 / 0.0839). Reranker latency 0.382 s per pair, 19.1 s per query (K = 50) [30].

| system [32] | R@1 | R@10 | nDCG@5 | MRR |
|---|---|---|---|---|
| V-img | 93.8 | 98.0 | 95.6 | 95.3 |
| V0 | 93.8 | 98.0 | 95.5 | 95.3 |
| V1 | 91.2 | 97.2 | 94.3 | 93.8 |
| V3 | 89.5 | 97.5 | 93.5 | 92.8 |
| V4 (K = 50) | 95.2 | 99.5 | 97.6 | 97.0 |

Seed in the top 50 of V3: 99.5%. Pre-registered (MRR, Holm over 4) [34]: V1 − V0 −1.47 [−2.31, −0.71]
(contrary, p Holm 0.0004); V3 − V1 −1.01 [−2.10, 0.04] (not confirmed); V3 − V-img −2.55 [−3.91, −1.28]
(contrary); **V4 − V3 +4.19 [2.50, 6.02] (confirmed)**, won / tied / lost 35 / 359 / 6. In V1 the
channel that decides the seed's score is the image in 97.5% of queries. MRR on difficult queries [36]:
V-img 87.0, V3 82.0, V4 91.9. *K = 20 not computed: to derive from `rerank_scores_testV.csv`.*

### 6.3 Test M construction (`test-set-query-img`)

Candidate pairs R → T from metadata only (same group and category, title TF-IDF, main photos not
near-identical) [9]: 1,654 ordered pairs (40 removed as near-identical photos). Completion "Unlike the
provided image, the one I want …" by Gemma 3 12B [17]: 229 pairs tried, 227 valid (2 rejected for a
brand), 225 valid at the first try; 227 queries (60 / 60 / 60 / 47), audience differs in 35; median
completion 9 words; 124 compositional. Diagnostics on the 227 [19]: T at rank 1 with the photo alone 0%,
in the top 10 19.8%; with the text alone 8.4% / 30.8%; R at rank 1 with the photo alone 92.5%. sha256
of the 227-query file `341252ab…` [23]; the frozen test has 226 queries (one removed after the manual
check, sha `9cefc493…`).

### 6.4 Photo + text queries (`query-miste-testing`)

Test M 226 queries, background `bgM_query.csv` 495 queries (no product of test M) [0]. Systems: M-6 =
late fusion of the 6 pairs (photo, text) × (image, title, desc), z global, LSE; M-4 = M-6 without
photo → title and photo → desc; **M-joint** = photo and text encoded together into one vector, 3
channels, z global, LSE; **M-RR** = M-joint + reranker on the top 50 (mixed-query instruction).
Calibration [13] (μ / σ image, title, desc): photo + text 0.1897 / 0.1217, 0.2200 / 0.0899, 0.2131 /
0.0877; text 0.1972 / 0.0979, 0.3207 / 0.0815, 0.3168 / 0.0815. Reranker 0.454 s per pair [17].

| system [19] | R@1 | R@10 | R@50 | nDCG@5 | MRR | R at rank 1 (%) |
|---|---|---|---|---|---|---|
| photo only (ref.) | 0.0 | 20.8 | 53.5 | 7.3 | 7.7 | — |
| text only (ref.) | 8.8 | 32.3 | 57.1 | 16.8 | 16.5 | — |
| M-6 | 2.7 | 46.0 | 78.8 | 17.8 | 17.1 | 83.2 |
| M-4 | 4.0 | 40.3 | 74.8 | 16.4 | 16.0 | 81.9 |
| **M-joint** | 31.0 | 72.6 | 91.2 | 46.6 | 45.0 | 30.1 |
| **M-RR** (K = 50) | 41.2 | 85.4 | 91.2 | 59.1 | 55.8 | 33.2 |

Pre-registered (MRR, Holm over 3) [21]: M-4 − M-6 −1.03 [−2.50, 0.45] (not confirmed); **M-joint −
M-6 +27.9 [23.8, 32.0]** (182 / 23 / 21, confirmed); **M-RR − M-joint +10.8 [6.1, 15.5]** (98 / 92 /
36, confirmed). By subset [23], MRR M-joint / M-RR: compositional (119) 28.7 / 39.7; not compositional
(107) 63.1 / 73.7; audience differs (35) 45.0 / 55.0; dresses 33.3 / 47.7, shoes 42.4 / 53.1,
activewear 55.2 / 53.8, tops 51.5 / 68.2. With negation (37) 36.9 / 35.1 vs without 46.6 / 59.8; vague
text (46) 40.9 / 47.5 vs 46.0 / 57.9. *K = 20 not computed: to derive from `rerank_scores_testM.csv`.*

Where the joint vector J falls [30]: cosine J–photo 0.706, J–text 0.666, photo–text 0.276; α (0 = photo,
1 = text) median 0.48 [IQR 0.40, 0.55]; α lower with negation (0.399 vs 0.488, p = 0.001) and vague
text (0.434 vs 0.490, p = 0.007); Spearman α vs words 0.28, vs attributes 0.33.

### 6.5 Geometry of the space (`analisi-dello-spazio-query-miste`, descriptive)

Catalog modality gap [11]: distance between image and text centroids 0.488 (cosine 0.672); image–title
cosine same product 0.462 ± 0.083, random pairs 0.210 ± 0.095. Position on the gap axis (0 = texts, 1 =
images; median [IQR]) [13]: catalog images 1.02, catalog texts −0.01, set C text queries 0.47, test V
photos 0.99, test M photo 1.00, text 0.47, **photo + text (J) 0.92**. Top-50 overlap (Jaccard) [15]:
J–P 0.35, J–T 0.20, P–T 0.06; seed at rank 1 / top 10 / MRR / R at rank 1: P 0.9 / 27.0 / 10.3 / 89.4,
T 8.4 / 31.0 / 16.0 / 0.9, J 31.0 / 72.6 / 45.0 / 30.1. Margin seed − R in J's score positive in 47.8%
of queries (Spearman with α 0.47). Sweeps on a sample [19] (α, gap, seed MRR, seed in top 10, R at rank
1): photo only 0.02, 1.01, 7.75, 12.5%, 92.5%; prefix only 0.12, 0.86, 7.84; first attribute 0.30,
0.91, 19.96; full text 0.45, 0.91, 34.02, 67.5%, 42.5%; 224 px photo 0.49, 34.40; 112 px 0.59, 28.38;
photo of another query 0.81, 3.88; generic vs modification-specific instruction (all queries) MRR
44.98 vs 43.76.

### 6.6 Example M-6 vs M-joint (`test-esempi-query-miste`)

Reproduces M-6 (MRR 17.08, R first 83.19%) and M-joint (44.98, 30.09%) exactly [8]. M-6 puts R first
in 188 queries; M-joint puts T first in 70; both 53; with same audience and no negation 39 [10].

### 6.7 Background with main photos (`tesi-sfondo-foto-principali`; `risultati_sfondo_foto_principali.json`)

Same 495 background pairs, the photo of R replaced by its main catalog photo (as the repository does);
median cosine between the two query vectors 0.943. Photo + text statistics (μ / σ): published image
0.1897 / 0.1217, title 0.2200 / 0.0899, desc 0.2131 / 0.0877; with main photos 0.1889 / 0.1227, 0.2211
/ 0.0915, 0.2132 / 0.0888. Test M with M-joint, calibration from main photos vs published: R@1, R@10,
R@50 identical (31.0, 72.6, 91.2); nDCG@5 +0.03 [−0.66, 0.72]; MRR +0.03 [−0.63, 0.67] (45.00 vs 44.98).
Background used as a test (target = T), secondary vs main photo: R@1 25.1 → 19.6 (−5.5 [−8.1, −3.0]),
R@10 68.3 → 68.7, R@50 87.9 → 89.9, MRR 39.1 → 36.6 (−2.6 [−4.2, −1.0]), R at rank 1 32.7 → 55.2%
(+22.4): the main photo is easier to match to R itself. Background generation for test M
(`query-sfondo-img-txt`): same procedure as test M, products of test M excluded, placeholder photos
("No image available", 2 products) excluded.

---

## 7. Scalability: selective search vs IVF per channel (`07_efficiency/selective-search-0`)

Question: at a fixed cost (share of the catalog scored), how far are the top-50 candidates (those
passed to the reranker) from exhaustive S3? 933 queries (set A 400, generic 300, `queries_v2` 233; 433
with a seed) [4]. Exhaustive S3 reference on the seed (433 queries): R@1 59.4, R@10 84.1, R@50 92.4
[6]. Strategies: (1) selective search by product, spherical k-means on product summary vectors (k = 8,
16, 32 shards; part sizes for k = 32: min 33, median 70, max 156), shard selector by centroid or by
sample (ReDDE), S3 exact on the chosen shards; (2) **IVF per channel** (nlist 16 / 32 / 64), candidates =
union of the channels' probed lists, then full S3 score. 112 selective-search configurations in 20 s;
IVF built in 96 s; 142 configurations in total [16] [20]. Shard purity (k = 16, share of the dominant
group·audience): 0.74 [14].

Best configuration of each strategy at a fixed budget, all queries (cost = % of the catalog scored;
overlap with exhaustive S3) [25]:

| budget | strategy | configuration | cost % | overlap@50 | overlap@10 | seed R@10 | seed R@50 |
|---|---|---|---|---|---|---|---|
| 10% | SS centroids | k = 32, S = 2 | 7.9 | 0.687 | 0.793 | 75.3 | 81.5 |
| 10% | IVF per channel | nlist 32, nprobe 1 | 9.1 | 0.723 | 0.818 | 74.1 | 81.8 |
| 20% | SS centroids | k = 32, S = 5 | 17.6 | 0.892 | 0.940 | 82.0 | 89.6 |
| 20% | SS sample (ReDDE) | k = 32, S = 2 | 17.6 | 0.649 | 0.713 | 63.7 | 70.2 |
| 20% | **IVF per channel** | **nlist 64, nprobe 4** | 18.1 | **0.921** | **0.963** | **82.9** | **90.8** |
| 30% | SS centroids | k = 32, S = 8 | 27.0 | 0.956 | 0.977 | 83.6 | 91.7 |
| 30% | SS sample (ReDDE) | k = 32, S = 6 | 29.2 | 0.896 | 0.925 | 80.1 | 87.3 |
| 30% | IVF per channel | nlist 64, nprobe 8 | 28.9 | 0.978 | 0.992 | — | — |
| 50% | SS centroids | k = 32, S = 15 | 48.6 | 0.994 | 0.997 | — | — |
| 50% | SS sample (ReDDE) | k = 32, S = 13 | 48.8 | 0.988 | 0.994 | — | — |
| 50% | IVF per channel | nlist 64, nprobe 16 | 45.8 | 0.996 | 0.998 | — | — |

(— : value cut from the saved notebook output; in `selective_search_budget.csv`.) Products scored per
query at 20%: SS centroids 408, ReDDE 403, IVF 387. Worst queries at the best settings [27]: overlap@50
down to 0.42 (SS centroids), 0.04 (ReDDE), 0.62 (IVF). Decision: IVF per channel in the repository,
automatic above 50,000 products, nlist = 4·√N, nprobe = nlist / 16 (the ratio of the best ~20%-cost
setting).

---

## 8. Generation (`08_generation`) — pilot only

Task: the generator sees the query and the 5 context products (text card and photo; first 5 of S4)
and answers with OUTCOME recommend / partial / none and cited products [Pk]. Expected outcome = the
maximum judge grade among the 5 context products (2 → recommend, 1 → partial, 0 → none).
*The contexts so far come from S4 with K = 50; the final run uses K = 20.*

### 8.1 Pilot, Gemma 3 12B (`generation-0`)

Set C expected outcome over the 400 queries: recommend 386, partial 14 [14]. 50 out-of-catalog
queries (OOC); their expected outcome from the judge on their contexts [22]: far from the catalog none
25 / partial 8 / recommend 4, close none 3 / partial 6 / recommend 4. Samples [16] [22]: pilot = 12
set C (8 recommend, 4 partial) + 8 OOC (5 none, 2 partial, 1 recommend); final = 100 set C (97 / 3) +
42 OOC (23 none, 12 partial, 7 recommend), never overlapping the pilot. Prompt `gen-v3` (sha12
`707902ce20c6`), ~3,500 input tokens per query (median 3,488), 51 s per answer on a T4, peak GPU 12.8
GB, 4-bit nf4 with float32 compute [24] [26]. Format checks on 20 answers [30]: valid format 20,
citations in range 20, citations consistent between text and line 19, `none` without citations 20,
within 120 words 20.

### 8.2 Pilot evaluation, judge Claude Sonnet 5.5 (`generation-eval`)

Outcome confusion, Gemma, 20 answers [10] (rows expected, columns produced): recommend 8 / 1 / 0;
partial 2 / 3 / 1; none 0 / 1 / 4 → **macro F1 0.729**. Claims extracted [14]: 179 (161 about
products, 18 general); 0 claims about products not cited. Verdicts on the 161 product claims [16]:
SUPPORTED 143, REFUTED 6, NOT_ENOUGH_INFO 12 (7.5%).

| subset [18] | decision macro F1 | faithfulness | contradiction rate | clean answers |
|---|---|---|---|---|
| set C (12) | 0.778 | 0.893 | 0.031 | 0.667 |
| out of catalog (8) | 0.400 | 0.867 | 0.067 | 0.667 |
| all (20) | 0.729 | 0.888 | 0.038 | 0.667 |

Faithfulness and contradiction rate are means over the 15 answers with at least one product claim;
"clean answers" = share of those answers without any refuted claim. The three equal values are
consistent with 8 / 12 (set C), 2 / 3 (out of catalog) and 10 / 15 (all); the counts are reconstructed,
not printed by the notebook. Judge cost [22]: extraction 20 calls ($0.095), verification 35
calls ($0.231); $0.0163 per answer synchronous; estimate for 142 answers $2.31 (batch $1.16), for 284
answers $4.63 (batch $2.31).

### 8.3 Repository re-run of the pilot (step 9 and step 11 checks)

Regeneration of the 5 pilot answers with the repository: 5 / 5 identical (step 9); end-to-end CLI
`generate` on the same 5 queries with the pipeline's own S4 contexts: same contexts 5 / 5, check
passed (step 11; see `docs/DEVLOG.md`).

**To do (planned):** the same 20 queries with GPT; at most one revision of the judge, then frozen;
final sample 142 queries × 2 generators; human check of 30 answers never used to develop the judge.

---

## 9. Human validation of the retrieval judge (web form, December 2026)

150 set C (query, product) pairs rated 0 / 1 / 2 with the judge's rubric by 5 people (375 votes; 3
raters on part of the pairs); analysis scripts outside the notebooks (`hv/analysis.py`,
`alpha_compare.py`, `alttest_run.py`).

| measure | value [95% CI] |
|---|---|
| Krippendorff α (ordinal) among people | 0.692 [0.589, 0.781] |
| α with the judge replacing one person (mean over people) | 0.62 [0.53, 0.70]; Δ = −0.07 [−0.11, −0.03] |
| α judge replacing each person | 0.625, 0.655, 0.631, 0.619, 0.586 |
| α judge vs human median | 0.53 (each person vs the others' median 0.61–0.76) |
| weighted κ judge vs human median | 0.54 [0.42, 0.65] |
| **Spearman ρ, judge E vs mean human grade** | **0.64 [0.54, 0.72]** |

Worked α by hand: D_o = 6,043, D_e = 19,590 → α = 1 − D_o / D_e = 0.692. Mean human grade by judge
grade 0 / 1 / 2: 0.60 / 1.19 / 1.74; for E in [0.7, 1.3] mean E 0.98 vs human 1.19 (judge stricter in
the middle). Moving-average check (pairs sorted by E): human curve rises from 0.46 to 1.93, while
shuffled human means stay within 0.78–1.56. Alternative annotator test (Calderon et al. 2025, authors'
code; neg_rmse and accuracy; ε 0.10 / 0.15 / 0.20): winning rate 0 in every setting, advantage
probability ≈ 0.70; per person P(judge ≥ human) 65–73% vs P(human ≥ judge) 87–93%; p-values at ε = 0.2
0.71 / 0.29 / 0.18 / 0.42 / 0.84. Thesis use: Spearman ρ (the judge orders results like people do);
α and the alt-test as supporting material.

---

## 10. Second catalog, automatic configuration (RQ4) (`09_new_catalog`)

The system run unchanged on a catalog of another domain, configured only from the catalog.

### 10.1 Catalog and automatic build (`new-catalog-build`)

Amazon Reviews 2023 `Grocery_and_Gourmet_Food`, 2,500 products drawn at random with the rules of
`dataset_v2` plus a non-empty category path; 150 test products drawn before the background and
excluded from it. Configuration `configs/grocery.yaml`: default settings; catalog-specific only the
background prompts (store type, photo context, examples) and `category_skip_levels: 1`. Index 15,750
records (6.3 per product). Background: 250 text queries, 248 photo + text pairs (target 250).

Channel coverage: image, title, category 1.00; desc 0.916; feat 0.917; det 0.997 (none dropped, minimum
0.5). Backward elimination, MRR on the text background (250 queries), margin 1 point, bootstrap 10,000
(`selection/ablation.csv`):

| round | set (MRR) | channel removed → ΔMRR [95% CI] |
|---|---|---|
| 1 | all 6 (65.41) | image −9.57 [−12.93, −6.40]; title −1.88 [−3.95, 0.16]; category +0.71 [−0.02, 1.63] (removable); desc −0.58 [−2.14, 0.97]; feat −0.68 [−2.28, 0.96]; **det +1.93 [0.46, 3.47] (removed)** |
| 2 | without det (67.34) | image −8.73 [−11.90, −5.81]; title −2.43 [−4.90, −0.01]; category +0.01 [−1.13, 1.12]; desc −0.96 [−2.76, 0.71]; feat −0.62 [−2.41, 1.17] → none removable, stop |

**Selected: image, title, category, desc, feat** (fashion: image, title, desc). The MRR of the selection
is measured on the background used to choose, so it is optimistic; the test values are in §10.2.

Calibration (μ / σ of the cosine, `calibration.json`):

| channel | text queries | photo + text queries | fashion, text queries (§4.3) |
|---|---|---|---|
| image | 0.1765 / 0.0863 | 0.1831 / 0.0935 | 0.1695 / 0.0988 |
| title | 0.3348 / 0.0770 | 0.2272 / 0.0781 | 0.3001 / 0.0839 |
| category | 0.3519 / 0.0803 | 0.2182 / 0.0756 | — |
| desc | 0.3288 / 0.0810 | 0.2116 / 0.0790 | 0.3024 / 0.0839 |
| feat | 0.3323 / 0.0808 | 0.2198 / 0.0795 | — |
| det (not selected) | 0.3085 / 0.0599 | — | — |

The text–image gap of the mean cosine (≈ 0.15–0.18) is the same order as in fashion (≈ 0.13).

### 10.2 Test queries and evaluation (`new-catalog-eval`)

150 known-item test queries on the 150 test products, Gemma 3 12B with prompts different from the
background (`prompts/evaluation/grocery_test/`) and another seed. S0 = all 6 index channels, raw
cosine, max; S3 = the 5 selected channels, calibration from the generated background, LSE τ = 1; S4 =
S3 + reranker on the top **20**.

| system | R@1 | R@10 | R@50 | nDCG@5 | MRR |
|---|---|---|---|---|---|
| S0 | 42.7 | 74.0 | — | 54.2 | 52.8 |
| S3 | 51.3 | 78.7 | 92.7 | 61.6 | 60.0 |
| S4 (K = 20) | 61.3 | 84.7 | 92.7 | 72.1 | 70.1 |

Paired differences (points; bootstrap 95%, permutation p; Holm over the two MRR comparisons):

| comparison | R@1 | R@10 | nDCG@5 | MRR (won / tied / lost) | p Holm (MRR) |
|---|---|---|---|---|---|
| **S3 − S0** | +8.7 [3.3, 14.7] | +4.7 [0.0, 9.3] (p 0.092) | +7.4 [3.6, 11.1] | **+7.2 [3.4, 11.0]** (60 / 74 / 16) | 0.0005 |
| **S4 − S3** | +10.0 [3.3, 16.7] | +6.0 [2.7, 10.0] | +10.5 [5.8, 15.6] | **+10.1 [5.4, 15.1]** (43 / 96 / 11) | 0.0004 |
| S4 − S0 | +18.7 [12.0, 26.0] | +10.7 [5.3, 16.7] | +17.9 [12.5, 23.6] | +17.3 [12.1, 22.8] (63 / 72 / 15) | — |

MRR by query profile (S0 / S3 / S4): need · description 26.1 / 44.2 / 63.1; need · keywords 38.7 / 43.4
/ 50.9; need · sentence 21.4 / 27.0 / 40.4; recall · description 74.1 / 76.1 / 82.7; recall · keywords
82.9 / 84.4 / 90.4; recall · sentence 71.8 / 81.5 / 89.9.

VLM judge on the top-10 of S0, S3, S4 (150 queries; nDCG pool of the three systems):

| system | mean score@10 | mean score@5 | P@10 ≥ 1 | P@10 = 2 | nDCG@10 |
|---|---|---|---|---|---|
| S0 | 0.873 | 1.015 | 0.545 | 0.335 | 0.758 |
| S3 | 0.994 | 1.144 | 0.620 | 0.391 | 0.849 |
| S4 | 1.060 | 1.221 | 0.667 | 0.437 | 0.900 |

S3 − S0: mean score@10 +0.121 [0.094, 0.150] (119 / 1 / 30), nDCG@10 +0.091 [0.074, 0.108] (131 / 0 /
19); S4 − S3: mean score@10 +0.066 [0.046, 0.087] (103 / 1 / 46), nDCG@10 +0.051 [0.036, 0.067] (106 / 0
/ 44); all p = 0.0001.

Comparison with fashion (set C known-item, §5.5): S3 − S0 MRR +6.0 (grocery +7.2); R20 − S3 MRR +10.5
(grocery +10.1); judge S3 − S0 mean score +0.159 (grocery +0.121). Caveat: test and background queries
come from the same generator (different prompts, examples and seed), not from people.

## 11. Repository reproduction checks (`checks/`, `docs/DEVLOG.md`)

Each step of the repository was checked on Kaggle against the notebooks: steps 1–11 passed (step 8 (b)
with a documented deviation of the re-run judge: same grade on 58 / 60 pairs, expected score within
±0.07, mean −0.0035, sd 0.0242; step 10 exhaustive search identical, IVF table check failed only on NaN
comparisons). End-to-end CLI (step 11): set C S3 R@1 40.5, R@10 83.5, nDCG@5 54.07; S4 (K = 50) R@1
52.5, MRR 65.54 reproduced within 0.5 points.

---

## Index by thesis chapter and research question

| Thesis | Results |
|---|---|
| Ch. 3 Methodology — data | §0.1 catalog, §0.2 query sets, §5.4 set C, §6.1 / §6.3 test V and test M |
| Ch. 3 — judge and its validation | §2, §5.2 / §5.5 circularity checks, §9 human validation |
| RQ1 unified space vs parallel channels | §1.2–§1.6, §5.3 |
| RQ2 channels, calibration, fusion | §4.1–§4.6, §5.1, §5.5 (S0 → S1 → S3), §6.2, §6.4, §6.5 |
| RQ3 reranker (K = 20) | §5.2, §5.5 (R20 rows), §6.2 / §6.4 (K = 20 to add) |
| RQ4 automatic configuration and scale | §10 (second catalog), §7 (scale), §11 |
| RQ5 generation | §8 |
| Lexical baseline | §5.6 |
| Discarded paths | §3 filters; §4.2 per-query calibration and RRF; §4.4 mean fusion |
