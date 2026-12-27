# Development log

Read this file at the start of every step; update it before closing a step.

## Working rules

1. **Fidelity to the notebooks.** Every module is written by copying the logic of its reference
   notebook(s) (see `docs/NOTEBOOK_MAP.md`). Each function names its source in the docstring
   (`Source: <notebook>, cell N`). Allowed changes: Kaggle paths become arguments, constants move
   to the YAML, names and comments become English. Any change to the logic is listed under
   "Deviations" and applied only after approval.
2. **Tests.** Unit and equivalence tests run on a synthetic catalog (`tests/fixtures/`): the
   notebook code, extracted as it is, and the module must give the same output. Real-data checks
   are notebooks in `checks/` that the author runs on Kaggle; their output is recorded here.
   A step is closed only when its check passes.
3. **No data in git.** Catalog, images, vectors and query files stay out (`.gitignore`);
   `data/README.md` lists the expected files with their sha256.
4. **Prompts.** One-line strings in the YAML; multi-line templates in `prompts/` referenced by
   path; every prompt is hashed and the hash is saved with the artifacts.
5. **Language.** Code, comments, docs: English. The notebooks in `experiments/` stay as they were.
6. **Git.** One branch per step (`step-NN-<name>`), merged by the author after review.

## Status

| Step | Content | Status |
|---|---|---|
| 0 | Inventory, notebook map, skeleton, this log | done, branch `step-00-skeleton` |
| 1 | `config`, `catalog`, `channels`, `records` | done, check passed (branch `step-01-records`) |
| 2 | `encoders`, `index` | done, check passed (query encoding verified in the step 3 check) |
| 3 | `scoring`, `calibration`, `retriever` (S3) | done, check passed |
| 4 | `reranker` (S4, text queries) | done, check passed |
| 5 | photo queries: M-joint, M-RR, photo-only | done, check passed, merged |
| 6 | `background` (text set, photo + text set) | done, check passed, merged |
| 7 | `selection` | done, check passed, merged |
| 8 | `evaluation` (retrieval) | done, check passed with a documented deviation in (b) |
| 9 | `generation` + generation judge and metrics | done, check PASSED, merged |
| 10 | scalability: IVF per channel (selective search), search / calibration / index by blocks | done, check PASSED, merged |
| 11 | `pipeline`, `cli`, final YAML, end-to-end checks, README draft | 11a-11e done, check PASSED; README (11f) to write with the author (branch `step-11-pipeline`) |

## Decisions (from the design discussion)

- Query instruction in the YAML: generic default; the thesis value
  `"Retrieve fashion products relevant to the query."` to reproduce the results.
- Channel selection on text queries only; the selected channels are used for every query kind.
- Photo-only queries are encoded as photo + text with the fixed text `"products like this one"`.
- Background generator configurable in the YAML; default Gemma 3 12B, 4-bit, on two GPUs.
- Text channels longer than 100 words are split into 100-word blocks (`chunk_words: 100`).
- Images at 448 px, as in the catalog encoding.
- Two background sets: text only; photo + text built as in test M (same category path, title
  TF-IDF, main photos not near-identical) with the **main** photo of A
  (validated in `tesi-sfondo-foto-principali`: test M with M-joint unchanged, ΔMRR +0.03 [−0.63, +0.67]).
- Audience enters pair building and prompts only if the field is configured.
- Channel selection: sample ~10% of products (min 150, max 400, stratified), generated queries
  with the source product as pseudo-gold, coverage threshold 0.5, backward elimination with
  paired bootstrap on MRR.
- Prompts: one line in the YAML, multi-line in files (rule 4).
- Baselines (B0–B3), filters and the efficiency measures stay as notebooks, not modules. Selective
  search: decided again at step 10 — it is part of the results and the repo must run on large
  catalogs, so the best strategy (IVF per channel) is a module; the comparison with the other
  strategies stays in `selective-search-0`.

## Step 0 — inventory and skeleton (done)

- `experiments/`: 47 notebooks in 9 topic folders (44 from `all_notebooks.zip`, plus
  `dataset_v2`, `tesi-generazione`, `tesi-sfondo-foto-principali`) and `gen_lib.py`.
  Duplicates checked: `generation-eval` = tesi-valutazione-generazione,
  `generation-0` = tesi-generazione-pilota, `baseline-b1-b2-b3` = tesi-baseline-B1-B2-B3,
  `test-esempi-query-miste` = tesi-esempio-query-miste,
  `analisi-dello-spazio-query-miste` = tesi-spazio-query-miste (executed versions kept).
- Figures with catalog photos removed: 167 outputs (124 judge thumbnails of at most 180 px and
  43 photo grids, classified by eye); 25 plots kept. Each removed output is replaced by a one-line note.
  Size: 59 MB → 9 MB. Script: `tools/build_experiments.py` kept outside the repo.
- No API keys found in the notebooks.
- `docs/NOTEBOOK_MAP.md`: notebook → content → role → module.
- Skeleton: `pyproject.toml` (package `ragmm`, extras `models`, `api`, `dev`), module stubs with
  their planned step and source notebooks, `configs/default.yaml` (empty sections),
  `prompts/README.md`, `data/README.md` (expected files and sha256), `checks/README.md`,
  `.gitignore`. `pip install -e .` and `pytest` pass.
- `LICENSE`: CC BY 4.0 (the author chose a Creative Commons license; the BY variant was
  proposed by Claude). It does not cover the catalog data.
- Publishing: git push from the session is not authorized yet; the small files go through the
  GitHub connector, the notebooks of `experiments/` are uploaded by the author.

## Step 1 — `config`, `catalog`, `channels`, `records`

Reference: `baselne-sistemi-test-c.ipynb` cells 8–9. The record code is the same (hash of the
logic) in every v3 notebook: the 04/05 folders, `selective-search-0`, the `*-new-dataset` filters,
and, without comments, the 06 folder. The older `620eb6bd` variant (01 and 03 folders) predates v3.

Files:
- `channels.py`: `as_text` (`_s`), `chunk_words`, `clean_text`, `details_text` copied verbatim;
  `whitespace_text` (title) and `path_text` (category) wrap the two inline expressions of cell 9;
  `CLEANERS` maps the YAML names `whitespace`, `path`, `text`, `key_value` to them.
- `catalog.py`: `load_catalog(path, images_dir, fields, sha256)` (file order, as cell 8),
  `Catalog.get(p, name)` through the field mapping, `Catalog.image_path` (images dir / basename,
  as `img_path`), `sha256_file`, `check_sha256`, `catalog_from_config`.
- `records.py`: channel specification (`DEFAULT_CHANNELS` = cell 9), `build_records` → `Records`
  (`records` list of `(product, channel, text|None)`, `prod`, `type`, `texts`, `counts()`),
  `records_from_config`.
- `config.py`: `load_config(path, overrides)`, `Config.section/resolve/prompt/prompt_hashes`,
  `Prompt(name, path, text, sha256)`, `validate` (channel spec, prompt files exist).
  Relative paths are resolved against `root` (default `..` from the YAML file).
- `configs/default.yaml`: `root`, `prompts: {}`, `catalog` (path, images dir, sha256, field
  mapping with `audience: null`, `group: null`), `channels` (`chunk_words: 100`, the six channels).
- Tests: `tests/fixtures/make_catalog.py` → `catalog.jsonl` (13 invented products, one per
  rule: HTML and duplicates, description under 5 words, empty channels, 350-word features,
  250-word description, empty detail values, empty title, root-only category, title spaces,
  string description, exactly 100 words, non-string detail values); `tests/notebook_code.py`
  runs cell 9 (with `_s` from cell 8) read from the notebook file;
  `tests/test_records.py`: equivalence with the notebook, YAML spec = default, the cases one by
  one, channel functions, sha check, field mapping on a catalog with other field names.
  `pytest`: 7 passed.
- Local sanity run on the author's copy of the real catalog (not committed): 16220 records,
  `{image 2483, title 2483, category 2483, desc 3223, feat 3065, det 2483}` — the counts printed
  by the set C notebook — and records identical to the notebook code.
- `checks/step_01.ipynb` (CPU, Internet on): clones this branch, builds the records with the
  YAML, compares with `rec_prod_v3.npy`/`rec_type_v3.npy` and with the notebook code, checks the
  catalog sha256. Dry-run on a simulated Kaggle input: PASSED.

Deviations (no effect on the thesis catalog):
- `path_text` accepts a missing category list (`None` → no category record); the notebook would
  raise. All 2483 products have categories.
- Clarification of the 100-word rule: blocks apply to the channels with `max_blocks` (description,
  features, details), as in the notebook; title and category stay one record.

Real-data check (`checks/step_01.ipynb`, run by the author on Kaggle, 2026-12-11): PASSED.

```
2483 products, 16220 records {'image': 2483, 'title': 2483, 'category': 2483, 'desc': 3223, 'feat': 3065, 'det': 2483}
PASS - catalog sha256 as in data/README.md
PASS - same number of records as emb_v3
PASS - rec_prod equal to rec_prod_v3
PASS - rec_type equal to rec_type_v3
PASS - texts equal to the notebook code
```

## Step 2 — `encoders`, `index`

References: ablation-tipi cells 8 (model loading) and 10 (catalog encoding; same code in
exp-1-calibrazione, exp-3-fusione and the other v3 notebooks), baselne-sistemi-test-c cell 13
(text queries), query-con-immagini cell 13 (photos, `ENC_SIDE = 448`).

Files:
- `encoders.py`: `load_image(path, side)` (RGB, `thumbnail((side, side))`); `STEncoder` with
  `encode_texts` (batches of 32, no prompt), `encode_images` (batches of 16, no prompt),
  `encode_queries` (one call, `prompt=query_instruction`, `batch_size=32`), all
  `normalize_embeddings=True`, float32; the model is loaded on first use as in cell 8
  (`SentenceTransformer(name, device, model_kwargs={"torch_dtype": float16})`); a model object
  can be injected (`st_model=`) for tests. Documents are encoded without passing a prompt, as in
  the notebooks: whatever default prompt the model applies, it applies in both.
- `index.py`: `build_index` (text records first, then images, each at its record row, as
  `put`), `save_index` / `load_index` (`emb.npy`, `rec_prod.npy`, `rec_type.npy`, `meta.json`;
  `load_index` repeats the notebook asserts), `import_index` (store the thesis `emb_v3.npy` as an
  index after checking it against the records), `index_meta`, `index_dir`
  (`<artifacts>/<catalog name>/index`).
- `config.py`: `extends: <file>` with recursive merge (`deep_merge`, `read_yaml`).
- `configs/default.yaml`: `artifacts`, `catalog.name: fashion_v3`, `encoder` section with the
  generic instruction `"Retrieve products relevant to the query."`.
- `configs/thesis.yaml`: `extends: default.yaml`, thesis instruction
  `"Retrieve fashion products relevant to the query."`.
- Tests: `tests/fake_model.py` (deterministic vectors from the input and the prompt);
  `notebook_code.notebook_index` runs ablation-tipi cell 10 (encoding branch) with the fake
  model; `tests/test_index.py`: index identical to the notebook, batch sizes and prompts,
  thesis instruction from `thesis.yaml`, image resizing, save/load/import round trip and a
  mismatch caught. `pytest`: 12 passed.
- `checks/step_02.ipynb` (GPU): same batches as the notebook (64 texts, 16 images, cos > 0.999),
  a random sample (60 texts, 20 images, cos > 0.995), the text queries of the first saved pair found
  (`qemb_testC.npy`, else `qemb_v2.npy`, else `qemb_gen.npy`; cos > 0.999). Dry-run with the fake model on a simulated input: PASSED (paths and code only).

Deviations: none in the logic. Moved to step 5: the joint photo + text encoder
(`Qwen3VLEmbedder`), together with the photo-only queries.

Real-data check (`checks/step_02.ipynb`, run by the author on Kaggle GPU, 2026-12-11): PASSED.

```
no saved query vectors found: the query check is skipped
PASS - texts, same batches: n=64  min cos=0.99951  mean=1.00009  (threshold 0.999)
PASS - images, same batch: n=16  min cos=0.99953  mean=1.00014  (threshold 0.999)
PASS - texts, random sample: n=60  min cos=0.99954  mean=1.00008  (threshold 0.995)
PASS - images, random sample: n=20  min cos=0.99960  mean=1.00016  (threshold 0.995)
```

Notes: not bit-identical even with the same batches (min cos 0.9995): fp16 and newer library
versions on Kaggle; the saved vectors are fp16-normalized, hence a mean slightly above 1.
The author has no saved query vectors (`qemb_*.npy`): the query encoding is verified in the
step 3 check, by reproducing the set C metrics with queries encoded by the package.
The check notebook now removes any older clone and stale `ragmm` imports before running
(an old clone from the step 1 check caused an ImportError on the first run).

## Step 3 — `scoring`, `calibration`, `retriever` (S3)

References: baselne-sistemi-test-c cell 15 (`product_scores`, `systems`: S0, S1, S3), cells 17
and 19 (control on `queries_v2` with the generic background; set C with the 533-query
background), cell 23 (stable argsort); exp-3-fusione cell 16 (`fuse_lse` with τ).

Files:
- `scoring.py`: `product_scores` copied (max per product with `np.maximum.reduceat`, float32,
  `-inf` where the product has no record of the channels), `check_grouped`.
- `calibration.py`: `channel_stats` (mean and std of the finite background product scores per
  channel, float32 operations as in the notebook, stored as Python floats and cast back to
  float32 when applied, so the z-scores are bit-identical); `Calibration` (`kinds` → channel →
  (μ, σ), `meta`, `save`/`load` of `calibration.json`); `fit_text_calibration` (encode the
  background queries, then `channel_stats`); `read_background(cfg, kind)` (files of
  `calibration.background.<kind>`, in order).
- `retriever.py`: `calibrated_channels` (z per channel, float64, NaN for missing channels),
  `lse_fuse(X, tau)` (copied from `fuse_lse` of exp-3-fusione; with τ = 1 identical to cell 15),
  `max_fuse` (S1), `raw_max_scores` (S0), `rank` (stable argsort), `Retriever` (S3 over an
  index: `scores`, `search`, `from_config`).
- `configs/default.yaml`: `calibration` (`background.text: null` → generated set in step 6,
  `query_column`), `fusion` (`channels: [image, title, desc]`, `method: lse`, `tau: 1.0`).
  `configs/thesis.yaml`: background = `queries_v2.csv` + `queries_generiche.csv`.
- Tests (`tests/test_retriever.py`): S0, S1, S3 bit-identical to `systems` of cell 15 (executed
  from the notebook) on random vectors over the synthetic catalog; `Retriever.scores` identical;
  missing description → NaN and LSE over the present channels; τ → 0 tends to the max; LSE ≤ max;
  ties in catalog order; calibration save/load exact; config sections and background reading.
  `pytest`: 18 passed.
- `checks/step_03.ipynb` (GPU): encodes the 233 + 300 + 400 queries with the package and saves
  `qemb_v2.npy`, `qemb_gen.npy`, `qemb_testC.npy` (to keep for later checks); package = notebook
  code (bit-identical) on the control set and on set C; control on `queries_v2` (S0 38.6/66.5,
  S1 44.2/70.4, S3 46.4/73.0 for R@1/R@10); set C known-item (S0 39.0/68.0/48.11, S1
  43.5/79.0/54.88, S3 40.5/83.5/54.07 for R@1/R@10/MRR); tolerance 0.5 points; saves
  `calibration_text.json`. Dry-run with the fake model on a simulated input: runs end to end
  (the published numbers obviously do not match fake data).

Deviations: none. The seed-rank metrics used by the check come from the notebook code (cell 15);
they become package code in step 8.

Real-data check (`checks/step_03.ipynb`, run by the author on Kaggle with a GPU, 2026-12-11): PASSED,
every published number reproduced exactly (this also verifies the query encoder of step 2).
The query vectors encoded by the package (`qemb_v2.npy`, `qemb_gen.npy`, `qemb_testC.npy`) are
kept by the author for the next checks.

```
calibration (mu, sigma): {'image': (0.1695, 0.0988), 'title': (0.3001, 0.0839), 'desc': (0.3024, 0.0839)}
PASS - package = notebook code, control set
PASS - queries_v2 S0: R@1 38.6 (ref 38.6) | R@10 66.5 (ref 66.5)
PASS - queries_v2 S1: R@1 44.2 (ref 44.2) | R@10 70.4 (ref 70.4)
PASS - queries_v2 S3: R@1 46.4 (ref 46.4) | R@10 73.0 (ref 73.0)
PASS - package = notebook code, set C
PASS - Retriever.scores = S3
PASS - set C S0: R@1 39.0 (ref 39.0) | R@10 68.0 (ref 68.0) | MRR 48.11 (ref 48.11)
PASS - set C S1: R@1 43.5 (ref 43.5) | R@10 79.0 (ref 79.0) | MRR 54.88 (ref 54.88)
PASS - set C S3: R@1 40.5 (ref 40.5) | R@10 83.5 (ref 83.5) | MRR 54.07 (ref 54.07)
```

## Step 4 — `reranker` (S4)

References: baselne-sistemi-test-c cells 2 (settings), 25 (model loading, tokenize patch,
`doc_of`, `rerank_logit`, check against `process()`), 31 (reordering, seed rank rule); the same
settings in exp-4-reranker, query-con-immagini and query-miste-testing (checked).

Files:
- `reranker.py`: `document_text` (copied from `doc_of`: "Title: …" + "\nDescription: first 300
  words of the cleaned description" if not empty); `rerank_order(candidates, logits, k)` (copied
  from cell 31: first k by decreasing logit with Python's stable sort, then the S3 list);
  `Reranker` (official `Qwen3VLReranker` imported from `reranker.repo_dir`/src/models, fp16,
  `max_pixels`, tensor patch of `tokenize`, one pair at a time, logit = `score_linear` of the
  last hidden state; `document(i)` cached with the RGB main photo; `logit(i, query_text,
  query_image)`; `rerank(candidates, …, k)`; a `logit_fn` can replace the model for tests).
  The repository path is checked before torch is imported, with a clear error.
- `configs/default.yaml`: `reranker` section (model, `repo_dir: Qwen3-VL-Embedding`, fp16,
  `max_pixels: 401408` = 512·28·28, `top_k: 50`, `doc_desc_words: 300`, generic instruction);
  `configs/thesis.yaml`: thesis instruction "Retrieve fashion products relevant to the query.".
- Tests (`tests/test_reranker.py`): document text identical to `doc_of` executed from the
  notebook on every synthetic product; reordering identical to the cell 31 expression for
  k = 1, 5, 10, 13 with ties; ties keep the S3 order; settings from `thesis.yaml`; fake model
  (calls, top-k cut, order); missing repository. `pytest`: 26 passed.
- `checks/step_04.ipynb` (GPU, ~5 min of reranker): (1) every pair of the package's S3 top 50 on
  set C is in `rerank_scores_testC.csv`; (2) with the saved logits and `rerank_order`, S3, R10,
  R20, S4 seed MRR and R@1 on the known-item queries (54.07/40.5, 64.07/52.0, 64.59/52.0,
  65.54/52.5), tolerance 0.5; (3) the package reranker recomputes 10 queries × 50 candidates
  (the notebook's latency set): `process()` = sigmoid(logit), max |logit diff| < 0.05, same order
  in at least 9/10 queries. Dry-run with a fake reranker on simulated data: runs end to end.

Deviations: none. The mixed-query instruction is added in step 5 with the photo queries.
Note: the step 3 check saved the query vectors in `/kaggle/working` without a download link, so
they were lost with the session; the step 4 check encodes them again when they are not in the
input and offers `qemb.zip` for download. Later checks offer their outputs the same way.
Note: the QwenLM repository is cloned without a pinned commit, as in the notebooks; the check
prints the commit it used.

Real-data check (`checks/step_04.ipynb`, run by the author on Kaggle with a GPU, 2026-12-11): PASSED,
every published number reproduced exactly and the recomputed logits identical to the saved ones.

```
PASS - S3 top-50 candidates = pairs reranked by the notebook (missing pairs: 0)
PASS - set C S3: seed MRR 54.07 (ref 54.07) | R@1 40.5 (ref 40.5)
PASS - set C R10: seed MRR 64.07 (ref 64.07) | R@1 52.0 (ref 52.0)
PASS - set C R20: seed MRR 64.59 (ref 64.59) | R@1 52.0 (ref 52.0)
PASS - set C S4: seed MRR 65.54 (ref 65.54) | R@1 52.5 (ref 52.5)
PASS - process() 0.7300 = sigmoid(logit) 0.7301
PASS - logits vs saved: 500 pairs, max |diff| 0.0000, mean 0.0000 (threshold 0.05)
PASS - same reranked order as with the saved logits: 10/10 queries
```

## Step 5 — photo queries (M-joint, M-RR, photo-only)

Decisions taken with the author at the start of the step:
- photo-only queries are reranked like the mixed ones: photo + "products like this one" with
  the mixed-query instruction (one path for every query with a photo);
- no descriptive run of the photo-only path on test V.

References: query-miste-testing cells 2 (settings), 5 (official code), 7 (`ranks_of`), 9 (`qimg`,
background and test files), 11 (`enc_official`, `joint`, coherence check), 13 (`calib(Q, own)`),
15 (M-joint, `metrics_from_ranks`), 17 (`rerank_logit` with `query_image`), 19 (`reranked_ranks`).

Files:
- `encoders.py`: `JointEncoder` (official `Qwen3VLEmbedder` from `encoder.repo_dir`, fp16;
  `encode_items` = `enc_official`, batches of 8 under `no_grad`; `encode(photos, texts)` = `joint`
  with the photo resized to 448 px and the query instruction; `encode_photo_only` with
  `photo_only_text`; `encode_texts_official` for the coherence check). New `encoder` settings:
  `repo_dir`, `batch_joint: 8`, `photo_only_text: "products like this one"`.
- `calibration.py`: `channel_stats(..., exclude)` (the photo's product set to −inf before the
  statistics, as `calib(Q, own)`); `read_photo_background(cfg, catalog)` (photos, texts, own
  product from the columns in `calibration.photo_text`); `fit_photo_text_calibration`. Query
  kind `photo_text`, used by `Retriever.scores(Q, kind="photo_text")` (no change needed there).
- `reranker.py`: `instruction_mixed` and `photo_only_text` settings; `rerank_photo(candidates,
  photo, text=None, k)` (photo resized to 448 px as `qimg`, mixed instruction, fixed text if no
  text). The M-RR order (`reranked_ranks`: all 50 candidates by logit) is `rerank_order` with k = 50.
- `configs/default.yaml`: the new encoder and reranker settings; `calibration.background.photo_text:
  null` (the generated set, step 6) and `calibration.photo_text` columns. `configs/thesis.yaml`:
  `bgM_query.csv`, `ref_images`, columns `ref_file`, `testo`, `ref_id`.
- Tests (`tests/test_photo_queries.py`, fake embedder): joint vectors identical to `enc_official`
  + `joint` executed from the notebook (batches 8 + 3); photo-only = photo + fixed text;
  calibration with exclusion identical to `calib`; `Retriever` with the `photo_text` kind; mixed
  reranking (instruction, fixed text, 448-px photo, order = `reranked_ranks`); background reading.
  `pytest`: 31 passed.
- `checks/step_05.ipynb` (GPU, ~10 min): background = the author's `bgM_query.csv` without the 4
  rows sharing products with test M (495, as in the notebook, whose file had sha `f2687b5a…`);
  coherence official class vs sentence-transformers; calibration = notebook `calib` and within
  0.002 of `risultati_testM.json`; M-joint and M-RR (MRR, R@1, R@10, R@50, R at the first place)
  within 0.5 points; candidates all in `rerank_scores_testM.csv`; 5 queries × 50 logits
  recomputed; offers `step05_outputs.zip` (joint vectors, calibration). Dry-run with fake models:
  runs end to end.

Deviations: none in the logic. Finding: the copy of `bgM_query.csv` sent in the chat (499 rows,
sha `c2e2fbd7…`) is the file before the removal of the 4 rows that share products with test M;
the copy in the author's Kaggle dataset has 495 rows, the one read by the notebook. The check
removes the shared rows anyway, so it works with both.

Real-data check (`checks/step_05.ipynb`, run by the author on Kaggle with a GPU, 2026-12-11): PASSED,
calibration identical to the published one and every published number reproduced.

```
PASS - background rows: 495 in the file, 495 after removing those sharing products with test M (notebook: 495)
PASS - official class = sentence-transformers on text: min cos 0.9995
PASS - calibration = notebook code (calib with own product left out)
PASS - calibration vs risultati_testM.json: max |diff| 0.00000 (threshold 0.002)
PASS - M-joint: MRR 44.98 (ref 44.98) | R@1 31.0 (ref 30.97) | R@10 72.6 (ref 72.57) | R@50 91.2 (ref 91.15) | R first 30.1 (ref 30.09)
PASS - M-joint top-50 candidates = pairs reranked by the notebook (missing: 0)
PASS - M-RR: MRR 55.80 (ref 55.8) | R@1 41.2 (ref 41.15) | R@10 85.4 (ref 85.4) | R@50 91.2 (ref 91.15) | R first 33.2 (ref 33.19)
PASS - process() 0.3213 = sigmoid(logit) 0.3212
PASS - logits vs saved: 250 pairs, max |diff| 0.0000, mean 0.0000 (threshold 0.05)
PASS - same reranked order as with the saved logits: 5/5 queries
```

## Step 6 — `background` (automatic background queries)

Decisions taken with the author at the start of the step: text set in the known-item style of set
C only (half recall, half need; no exploratory queries); both sets of the same size (10% of the
catalog, min 150, max 400: 248 on our catalog); the thesis prompts as defaults, replaced by other
files for another domain; photo + text pairs built **only from main photos** (the query photo is
the main photo of A; secondary photos are not used anywhere); verification in three parts (below).

References: test-c cells 7 (`quota`, known-item profiles, implicit cues), 9 (Gemma 4-bit, fp32
compute, `generate`), 11 (prompts, forms, `audience_txt`), 13 (`check`, `clean_line`,
`content_of`, `gen_one`), 17 (checkpointed `run_phase`); query-sfondo-img-txt cells 2 (settings),
9 (`phash`), 11 (candidate pairs), 13 (ordered extraction), 15 (placeholders, `TARGET`), 17
(`brand_words`, `clean_completion`, `check`, `content_of`, generation loop and seeds), 19, 21.

Files:
- `prompts/background/`: `text_recall.txt`, `text_need.txt`, `style_examples.txt` (verbatim from
  test-c), `photo_text_pair.txt` (verbatim from query-sfondo-img-txt, with `(for {aud_r})` turned into
  an optional field `{for_aud_r}` that gives exactly the original text when the audience is set).
  Listed under `prompts` in `configs/default.yaml`.
- `background.py`: settings (`DEFAULTS`, merged with `background` in the YAML); `quota`;
  `stratum` (group field, or first category level); `excluded_ids`; `sample_size`;
  `stratified_sample` (proportional, largest remainder, ids sorted, `rng.choice` per stratum);
  text set: `text_profiles`, `audience_txt`, `clean_line`, `check_text`, `text_content`,
  `gen_one_text`, `generate_text_set` (checkpoint `text_checkpoint.jsonl`, output `text.csv`);
  photo + text set: `phash`, `main_hashes`, `candidate_pairs`, `order_pairs`,
  `placeholder_products`, `group_targets`, `brand_words`, `clean_completion`, `check_completion`,
  `pair_content` (main photo of A, main photo of B, prompt), `generate_photo_text_set` (checkpoint
  `photo_text_checkpoint.csv`, output `photo_text.csv` with columns query_id, group, ref_id, image
  = main photo file of A, seed_id, text, sim, audience_diff); `GemmaGenerator`; `build_background`
  (both sets + `background_log.json` with settings and prompt hashes) in
  `artifacts/<catalog>/background/`.
- `calibration.py`: when `calibration.background.<kind>` is null, the generated files are read
  (photos from the catalog images folder).
- `configs/default.yaml`: `prompts`, `background` (sample, exclude, generator, pair parameters).
  `configs/thesis.yaml`: `audience` and `group` fields mapped; exclusion of the products of set C
  and test M; the two placeholder ids of the thesis.
- `pyproject.toml`: `scipy` (perceptual hash).
- Tests (`tests/test_background.py`): prompts verbatim (and form texts, lengths, audience
  sentences); `quota`, `check` (test C), `clean_line`, `clean_completion`, `brand_words`, `check`
  (pairs), candidate and ordered pairs (with every product allowed as A), `TARGET`: all identical
  to the notebook code executed from the notebooks; sample; full run with a fake generator (modes,
  retries, main photo of A, calibration reading the generated files, resume without new calls);
  prompts without audience. `pytest`: 40 passed.
- `checks/step_06.ipynb` (two T4, `HF_TOKEN`, ~1–1.5 h): (1) every pair of `bgM_query.csv` among
  the package's candidate pairs; (2) generation of both sets with a quality report and
  `background.zip` for download (and resume); (3) calibration with the generated sets, μ/σ next to
  the thesis ones, S3 on set C and M-joint on test M next to the published values (sanity threshold
  |Δ MRR| ≤ 3 points, chosen by Claude). Dry-run with fake models: runs end to end.

Deviations (changes required by the new design, not by the notebook logic):
- no secondary photos: the condition "A has a valid secondary photo" is dropped and the query photo
  is the main photo of A; for the same reason a placeholder photo is excluded also as A (the
  notebook excluded it only as B);
- the text set is drawn from a proportional stratified sample instead of 50 products per group;
- without a configured audience, no audience sentence ("Do not say who it is for.") and no
  gender-word checks; placeholder ids not in the catalog are ignored.

Real-data check (`checks/step_06.ipynb`, run by the author on Kaggle with two T4, 2026-12-11): PASSED.
The generation stopped once at 245/248 text queries (a hang of the session, not of the code); after
Stop, the generation cell restarted from the checkpoint and finished. The generated sets and the
calibration are in the author's `background.zip` (kept for step 7).

```
photo + text calibration, generated vs thesis: {'image': ((0.1875, 0.1202), (0.1897, 0.1217)), 'title': ((0.2227, 0.089), (0.22, 0.0899)), 'desc': ((0.2154, 0.0866), (0.2131, 0.0877))}
PASS - bgM pairs among the candidate pairs: 495/495 (candidates: 4444)
PASS - text set generated: 248 queries (expected 248), flagged 8
PASS - photo + text set generated: 248 queries (target 248)
PASS - set C S3, generated background: MRR 52.35 (thesis 54.07) | R@1 40.0 (40.5) | R@10 80.0 (83.5)
PASS - test M M-joint, generated background: MRR 44.97 (thesis 44.98) | R@1 31.0 (30.97) | R@10 72.6 (72.57)
```

Reading: with the generated photo + text set (main photos, 248 pairs) the calibration and M-joint
are practically those of the thesis. With the generated text set, S3 on set C loses 1.7 points of
MRR and 3.5 of R@10: the thesis text background had 533 queries, 300 of them generic queries
without a product, while the generated one has 248 known-item queries only. The text calibration
line was not pasted; to compare μ/σ with the thesis ones, read `calibration_generated.json` in
`background.zip`. Decision (author, start of step 7): the text background stays as it is; a larger text set or a
share of exploratory queries goes to the future work (see "Future work" below).

## Step 7 — `selection` (automatic channel selection)

Decisions taken with the author at the start of the step: the selection scores with S3 (the
system's scoring, not the raw max of ablation-tipi); removal rule = non-inferiority with margin
1 MRR point (a channel is removed if the lower bound of the 95% interval of ΔMRR is ≥ −1);
the text background of step 6 stays as it is (future work).
Pipeline order: build the index with all candidate channels → generate the background →
calibrate every candidate channel → select (the per-channel statistics do not depend on the set,
so they are not recomputed) → search with the selected channels.

References: ablation-tipi cells 16 and 18 (one channel removed at a time; one matrix of bootstrap
resamples for every variant, `rng(0)`, 10 000 × n; 2.5/97.5 percentiles), test-analisi-di-non-
inferiorita cell 5 (non-inferiority margins on paired bootstrap differences), baselne-sistemi-test-c
cell 15 (`seed_ranks`, `metrics_from_ranks`). Thesis evidence for the fixed choice: ablation-tipi
(raw max, queries_v2: without image −10.8, title −3.1, desc −5.3, category +0.6, feat +1.5, det 0.0
MRR; image+title+desc +2.8) and exp-1-calibrazione (global calibration, max of calibrated
channels: 3 channels 52.7 vs 6 channels 51.2 MRR).

Files:
- `evaluation/metrics.py`: `seed_ranks`, `metrics_from_ranks` copied from cell 15 (step 8 adds the rest).
- `selection.py`: `coverage`; `per_query_metric`; `backward_elimination(Z, gold, channels, margin,
  B, seed, level, metric, tau)` (S3 on the calibrated channel scores, rounds as described, the
  removed channel is the removable one with the best ΔMRR); `select_channels` (coverage filter,
  statistics from the queries themselves, report); `save_selection` (`selection.json`,
  `ablation.csv`); `selection_dir`; `selected_channels(cfg)` (`fusion.channels` list, or `auto` →
  `selection.json`); `run_selection` (generated `text.csv`, source product as gold).
- `retriever.py`: `Retriever.from_config` takes the channels from `selected_channels`.
- `configs/default.yaml`: `fusion.channels: auto`; `selection` (coverage_min 0.5, margin 1.0,
  bootstrap 10000, seed 0, level 0.95, metric MRR). `configs/thesis.yaml`: `fusion.channels:
  [image, title, desc]`.
- Tests (`tests/test_selection.py`): `seed_ranks` and `metrics_from_ranks` identical to cell 15
  (ties, −inf); coverage; elimination on synthetic channels (useful kept, noise and harmful
  removed, harmful first; huge and negative margins); coverage filter, `auto` with and without
  `selection.json`, thesis list; `run_selection` end to end with a fake encoder. `pytest`: 45 passed.
- `checks/step_07.ipynb` (GPU, a few minutes): selection on the generated text set with the
  generic configuration (`fusion.channels: auto`, thesis query instruction); set C S3 with the
  generated calibration: chosen vs thesis channels, PASS if the same or non-inferior (lower bound
  ≥ −1); descriptive table of one channel removed from all six on the generated queries and on
  set C; `selection.zip` for download. Dry-run with a fake encoder: runs end to end.

Deviations: none (new component). Note: a product without any record of the selected channels
gets a NaN score and is never retrieved (not the case with image or title, present for every product).

Real-data check (`checks/step_07.ipynb`, run by the author on Kaggle with a GPU, 2026-12-11): PASSED.
The automatic selection on the 248 generated queries chooses **image, title, desc**, the thesis
channels. The per-round output was not pasted (it is in `ablation.csv` of the author's
`selection.zip`).

```
set C S3 MRR: selected ['image', 'title', 'desc'] 52.35 | thesis ['image', 'title', 'desc'] 52.35 | Δ +0.00 [+0.00, +0.00]

all six channels: MRR generated 50.76 | set C 46.58
 without          generated ΔMRR              set C ΔMRR
   image -25.11 [-29.58, -20.78] -23.46 [-28.43, -18.79]
   title    +0.32 [-1.32, +2.01]    +0.82 [-1.09, +2.65]
category    -0.47 [-1.06, -0.00]    -0.41 [-1.60, +0.76]
    desc    -0.53 [-2.91, +1.70]    +0.48 [-1.63, +2.56]
    feat    +1.90 [-0.10, +3.91]    +2.53 [+0.69, +4.50]
     det    +1.73 [+0.66, +3.01]    +2.29 [+0.62, +4.03]
PASS - same choice as the thesis | selected ['image', 'title', 'desc']
```

Reading: the generated queries "vote" like the real ones of set C in every row (same direction and
similar size): the image is indispensable; features and details make S3 worse (removing them
gains about 2 points on both); category, title and description are close to zero when all six
are present (they overlap).

Rounds of the elimination (`ablation.csv`, sent by the author; ΔMRR in points, 95% interval):

| Round | Set (MRR) | Removed | Why |
|---|---|---|---|
| 1 | all six (50.76) | feat: +1.90 [−0.10, +3.91] | removable, best Δ (det +1.73 [+0.66, +3.01] also removable) |
| 2 | without feat (52.67) | det: +2.36 [+0.61, +4.25] | the only removable one |
| 3 | without feat, det (55.03) | category: −0.13 [−0.96, +0.66] | lower bound −0.96 ≥ −1, by 0.04 points |
| 4 | image, title, desc (54.89) | none | title −0.48 [−3.02, +1.92], desc +0.25 [−2.59, +3.03], image −29.35 |

Reading, with the author: in the last round title and description do not show a measurable
contribution on their own (means about zero); they are kept because their intervals (±2.5–3
points with 248 queries) do not exclude a cost larger than 1 point. The procedure is conservative:
it keeps what it cannot show to be negligible. With more generated queries the intervals would
narrow and one of the two could be removed if its contribution is really null (they overlap, so
removing one at a time the other compensates). The removal of category is borderline (−0.96 vs
the −1 margin).

## Step 8 — `evaluation` (retrieval)

Decisions taken with the author at the start of the step: step 8 covers the retrieval evaluation
only; the generation judge, its metrics and the κ of the human check move to step 9 with the
generation (same data formats as `gen_lib`); the check includes the GPU re-judging of 30 pairs.
The descriptive analyses of the thesis (profiles, K curve, in/out balance, reranker–judge
circularity, human-validation export) and the pre-registered P1–P5 stay in the notebooks; the
package gives their building blocks.

References: baselne-sistemi-test-c cells 2 (B = 10 000, α = 0.05, seed 20261109), 23 (top-10 and
candidates), 31 (R10, R20, S4 and seed ranks), 33 (pool, checkpoint, judge name/version), 35
(`RUBRIC`, `judge_fields`, judge model and `judge_pair`), 37 (`dcg`, `pool`, `per_query`), 39
(`make_rs`, `paired`, `holm`, outcome), 43 (`boot_ci`); query-miste-testing cells 7 (`ranks_of`)
and 15 (`metrics_from_ranks` with R@50).

Files:
- `prompts/evaluation/judge_retrieval_vlm.txt`: the rubric, verbatim; listed under `prompts`.
- `evaluation/metrics.py`: `ranks_of` (= `seed_ranks`), `rank_metrics` (mixed-query version with
  R@50), `dcg`, `judge_pool_ideal`, `judge_metrics` (mean score, mean score@5, P@10 grade ≥ 1,
  P@10 grade = 2, nDCG@10 with the pool ideal), `JUDGE_METRICS`.
- `evaluation/stats.py`: `make_resamples`, `paired` (difference, 95% bootstrap interval,
  permutation p, wins/ties/losses), `holm`, `outcome`, `boot_ci`.
- `evaluation/judges.py`: `judge_fields`, `judge_text`, `judgment_row`, `VLMJudge` (Qwen2.5-VL-7B
  4-bit, digit-token probabilities; a `prob_fn` can replace the model), `judgment_pool`,
  `judge_pairs` (resumes from the judgments file, same judge name and version, saves every 50).
- `configs/default.yaml`: `evaluation` (stats B, α, seed; top_k 10; judge model, name, version,
  pixels, title characters, save_every).
- Tests (`tests/test_evaluation.py`): resamples, `paired`, `holm`, `boot_ci` identical to cells 39
  and 43; judge metrics identical to cell 37 (including an empty list); mixed-query ranks and
  metrics identical to query-miste-testing; `judge_fields` identical to cell 35 and rubric file
  verbatim; judge loop with a fake model (pool, text, checkpoint and resume, grade and expected
  score, ties). `pytest`: 50 passed.
- `checks/step_08.ipynb`: (a) CPU, from the saved set C files with package functions only: R10,
  R20, S4 top-10 from candidates and logits, seed ranks, per-query judge metrics (= perquery file),
  means (= `risultati_testC.json`), P1–P5 (= published table); `perquery_testC.csv` is optional
  (the author does not have it): without it the seed ranks of S0, S1, S3 are recomputed with the
  package from the vectors (step 3 code) and their top-10 checked against `run_testC_top10.csv`;
  `risultati_testC.json` is optional too (the author does not have it): without it the reference
  is the tables printed by the notebook (cells 37 and 39), compared within their rounding
  (means ±0.0005, P1–P5 ±0.00005, counts and outcome exact);
  (b) GPU, the package judge re-judges
  30 random pairs (same grade ≥ 28/30, max |Δ expected score| < 0.05). Dry-run of (a) on synthetic
  files built with the notebook code: all PASS.

Deviations: none in the logic. Names in English: metrics ("mean score", "P@10 (grade>=1)", …),
outcome labels ("confirmed", "contrary", "not confirmed"), result keys ("diff", "ci_lo", …).

Real-data check (`checks/step_08.ipynb`, run by the author on Kaggle, 2026-12-11), without
`perquery_testC.csv` and `risultati_testC.json` (not available: the check recomputes S0, S1, S3
with the package and compares with the tables printed by the notebook):

```
PASS - top-10 of S0 recomputed = run_testC_top10.csv
PASS - top-10 of S1 recomputed = run_testC_top10.csv
PASS - top-10 of S3 recomputed = run_testC_top10.csv
PASS - every pair of the six top-10 has a judgment (missing: 0)
PASS - means of the six systems = published (max |diff| 0.0005, published values rounded)
PASS - P1 = published (diff +0.1591, p Holm 0.0005, confirmed)
PASS - P2 = published (diff +0.1075, p Holm 0.0005, confirmed)
PASS - P3 = published (diff +0.0516, p Holm 0.0005, confirmed)
PASS - P4 = published (diff +0.0885, p Holm 0.0005, confirmed)
PASS - P5 = published (diff +0.1147, p Holm 0.0005, confirmed)
FAIL - package judge vs saved judgments: same grade 30/30, max |Δ expected score| 0.0662
```

Part (a), the one behind the published results, passed. Part (b) failed on the criterion fixed in
advance by Claude (max |Δ expected score| < 0.05). Diagnosis on 60 other random pairs:

```
same grade: 58 / 60
Δ expected score: mean -0.0035, std 0.0242, min -0.0716, 25% -0.0108, median 0.0000, 75% 0.0040, max 0.0693
|Δ exp| > 0.05: 4
```

Reading: noise without a direction (mean and median about 0), grades equal in 97% of the pairs;
the likely cause is the library versions (the check installs the latest `transformers` and
`bitsandbytes`, the thesis judgments were made with earlier ones; 4-bit model, image
preprocessing). Prompt and product fields are identical (tests). Decision (author): the step is
closed as passed with this deviation; the published results rest on the saved judgments,
reproduced exactly in (a). The criterion of (b) in the notebook is now on the distribution (same
grade ≥ 90%, |mean Δ| and |median Δ| < 0.01), set after this run. Exact reproduction of the
judge scores would need the library versions of the thesis (unknown: the notebooks installed the
latest ones) — future work.

## Step 9 — `generation`, generation judge and metrics

Decisions taken with the author at the start of the step: the generator is configurable in the
YAML (base: Gemma 3 12B 4-bit on 2 GPUs; GPT through the Responses API, model to be set); the
check covers (a) the pilot recomputed on CPU from the saved answers and judge caches and (b) a GPU
re-generation of 5 pilot answers; no API re-run of the judge. The judge caches turned out not to
be available (see the limit of the check below).

References: `gen_lib.py` (imported as is by the tests), tesi-generazione cells 2 (generators), 8
(`GemmaHF`, `OpenAIGen`), 10 (loop and columns), generation-eval cells 6 (reading the
generations), 8 (parsing), 10 (decision), 12 (cache, sync and batch), 14 (extraction), 16
(verification), 18 (metrics, comparisons, Holm).

Files:
- Prompts, verbatim from gen_lib, listed under `prompts`: `prompts/generation/gen-v3.txt`
  (sha12 `707902ce20c6` = `PROMPT_SHA`), `prompts/evaluation/judge_gen_extract.txt` (`bb95ff645961`),
  `prompts/evaluation/judge_gen_verify.txt` (`6f236b3fd3c8`).
- `generation/prompt.py`: constants (K 5, card words 150/60/40 as the gen-v3 pilot, image side 896,
  120 words, labels); `product_card` and `build_content` take the card limits (`words`);
  `first_words`, `sha12`, `product_of`, `product_card`, `load_img`, `build_content` (instructions
  passed in, not a global), `to_jpeg_b64`.
- `generation/parse.py`: `RX_OUT`, `RX_CIT`, `parse`, `FORMAT_CHECKS` (keys in English).
- `generation/context.py`: `contexts_from_files` (= `load_contexts`), `grades_from_files`,
  `expected_outcomes` (= `load_expected`, optional review file), `subset_of`.
- `generation/generators.py`: `GemmaGenerator`, `OpenAIGenerator` (client injectable), `GENERATORS`,
  `COLUMNS`, `run_generation` (one row per answer, saved at once, resumes, refuses a file made with
  another prompt), `read_generations` (accepts the thesis files: Italian columns, pilot without
  `generatore`).
- `evaluation/generation_judge.py`: versions, schemas, `extract_key`/`verify_key` (extraction keys
  identical to gen_lib; verification version `judge-verify-v2`, see the card decision below), `extract_params`, `verify_params`, `tool_input`,
  `usage_of`, `clean_verdicts`, `JudgeRunner` (cache, sync or batch, injectable client, caches
  found in other folders copied to the work folder; with no client a missing request stops),
  `extract_claims` (cell 14), `verify_claims` (cell 16).
- `evaluation/generation_metrics.py`: `f1_macro`, `per_answer_faithfulness`, `METRICS`,
  `metric_value`, `bootstrap_ci`, `paired_compare`, `cohen_kappa`, `holm` from `stats.py`
  (identical to gen_lib's, tested); `decision_frame` (cell 10), `metrics_table` and
  `comparisons_table` (cell 18).
- `configs/default.yaml`: `generation` (prompt version, context size, `card_words` 150/60/40,
  generators (Gemma `max_memory_per_gpu: null`), judge model
  `claude-sonnet-5-5`, mode, extra, stats B 10 000, seed 20261208).
- `pyproject.toml` unchanged (`api` extra already lists `anthropic`, `openai`).
- Tests (`tests/test_generation.py`, gen_lib imported from `experiments/08_generation/`): prompt
  files and constants = gen_lib; cards, message, JPEG = gen_lib; `parse` = gen_lib on 14 answers
  (formats, CITED on its own line, out of range, >120 words, invalid); contexts, grades, expected
  outcome and review = gen_lib; judge keys, params, `tool_input`, `usage_of`, `clean_verdicts` =
  gen_lib; metrics, intervals, paired comparisons, Holm, κ = gen_lib; metric table = loop of cell
  18; extraction and verification with a fake client = cells 14 and 16 run with gen_lib on the
  same cache, second run fully cached, cache reused from another folder; generation loop with a
  fake generator (resume, columns, prompt check); OpenAI input; config. `pytest`: 62 passed.
- `checks/step_09.ipynb` with the launcher pattern: the notebook clones the branch and runs
  `checks/step_09/part_a.py` and `part_b.py` from the repository (`%run -i`), so a fix needs only a
  re-run. (a) CPU, no API: prompt sha, pilot contexts = contexts rebuilt from candidates + logits
  and the OOC file, format checks, expected outcome, decision F1 macro = published pilot (0.729 /
  C 0.778 / OOC 0.400). (b) GPU: Gemma re-answers 5 pilot queries (3 C, 2 OOC): input tokens = the
  pilot's on 5/5; same outcome and same cited products in ≥ 4/5, identical texts reported only (criterion set by Claude before the
  run). Dry run of (a) on fake files (`RAGMM_CHECK_ROOT`, catalog sha off): runs end to end.
- Limit of the check: the judge caches (`cache_estrazione.jsonl`, `cache_verifica.jsonl`) and the
  generation-eval outputs (`affermazioni.csv`, `fedelta_per_risposta.csv`, …) are not available
  to the author, so faithfulness, contradiction rate, clean answers and the claim counts of the
  pilot are not re-checked on real data. Their code (keys, requests, parsing of the answers,
  extraction and verification loops, metrics) is tested against gen_lib and the cells of
  generation-eval on synthetic data. An API re-run of the judge (not deterministic, approximate
  comparison only) was excluded by the author; it can be done with the final generation run.

Real-data check, first runs (2026-12-11/12):
- (a): PASS — prompt sha12 707902ce20c6; pilot contexts = rebuilt contexts 20/20; decision F1 macro
  0.729 / C 0.778 / out of catalog 0.400 = published.
- (b), first run: CUDA out of memory on 2×T4 (6.42 GiB asked, GPU 0 full) with the 13GiB-per-GPU
  cap of tesi-generazione. Now the layers are balanced over the GPUs (`device_map="auto"`, no cap;
  `max_memory_per_gpu` can set one): 44 layers on GPU 0, 10 on GPU 1, 8.7 + 0.9 GB. The pilot
  notebook used the cap (peak 12.8 GB) with other library versions.
- (b), second run: FAIL — same outcome 5/5, same cited products 3/5, identical text 0/5; input
  tokens always above the pilot's (+46, +46, +127, +116, +286): the message was not the same.
- Cause: the `generation-0` in the repo was an older version (gen-v1). The version that made the
  gen-v3 pilot (given by the author, now in `experiments/08_generation/generation-0.ipynb`, 11
  photo grids removed) cuts the card fields at 150 / 60 / 40 words (description / features /
  details); `gen_lib.py` (identical to the author's copy) still has the gen-v1 limits 300 / 100 / 60,
  despite its comment "identico al pilota". In the pilot evaluation the judge therefore saw longer
  cards than the generator.
- Decision with the author: cards of 150 / 60 / 40 words (`generation.card_words`) for the generator
  AND for the judge, so faithfulness is measured against what the generator was shown (the reason
  for the cuts: shorter, less noisy context). Judge version `judge-verify-v2` (same prompt, these
  cards), so the verification keys differ from gen_lib's v1. The tests set gen_lib to these values.
- (b), third run (cards 150/60/40): PASS — 2 GPUs, 44 + 10 layers, 8.7 + 0.9 GB; input tokens =
  the pilot's 5/5 (3607, 3161, 3764, 2993, 3738); same outcome 5/5, same cited products 5/5,
  identical text 5/5 (C_335, C_392, C_160, OOC_06, OOC_41). The package reproduces the pilot
  answers token for token, also with the balanced device map and current library versions.
- For the thesis: `gen_lib.py` (W_DESC/W_FEAT/W_DET) and so `tesi-generazione` and
  `generation-eval` must be set to 150 / 60 / 40 before the final generation run, and the judge
  version raised; the published pilot faithfulness numbers were computed with 300/100/60 cards.

Deviations in the logic: none otherwise. Names in English (parse keys, columns, metric names: `decision_f1_macro`,
`faithfulness`, `contradiction_rate`, `clean_answers`; subsets "all", "C", "out of catalog";
"invalid format"). The cache file names stay the thesis ones (`cache_estrazione.jsonl`,
`cache_verifica.jsonl`) so that existing caches are found. Not ported (stay in the notebooks):
the human-check sample export and the cost table (cells 22, 24); the package gives `cohen_kappa`
and `usage_of` for them.

## Step 10 — scalability: IVF per channel and block-wise processing

Decisions taken with the author: the selective search enters the repo because it is part of the
results, and the repo must run above all on large catalogs; only the best strategy, the IVF per
channel, goes into the package (the selective search by product with the centroid and ReDDE
selectors stays in the notebook as the comparison behind the choice); `retrieval.preselect.kind:
auto` (exhaustive below a number of products, IVF above); k-means as in the notebook (sklearn),
trained on a sample of vectors for large catalogs; the pipeline moves to step 11. The author does
not have the notebook's saved outputs (`selective_search_curve.csv`, `selective_search_risultati.json`):
the reference is the table printed in the notebook (cell 25, read from the notebook itself).

References: selective-search-0 (07_efficiency), cells 6 (exhaustive reference, `seed_rank`), 8
(`evaluate`, `summary`), 10 (`unit`), 20 (`run_ivf`, `nprobe_grid`), 25 (budget table).

Files:
- `ivf.py`: `unit`, `auto_params` (nlist = 4·√products, nprobe = nlist/16, both overridable),
  `IVFIndex` (unit centroids and cluster of each vector per channel; `members`, `probe_order`,
  `candidates`, `cost`, `save`/`load` as `.npz`), `train_ivf` (`KMeans(nlist, n_init, random_state)`
  on all the channel's vectors, as the notebook, when they are at most `min(train_per_cluster ×
  nlist, max_train)`; otherwise fit on a random sample and `predict` by blocks). The cost is
  `channels × nlist + vectors of the candidates`, equal to the notebook's `3 * nlist + scanned +
  completion` (the scanned vectors belong to the candidates).
- `retriever.py`: new fields `preselect`, `ivf`, `block_products`; `search` dispatches to the IVF
  (`ivf`, or `auto` from `auto_min_products`), to the search by blocks (above `block_products`
  products) or to the old exhaustive code (unchanged); `subset_scores` (S3 of a sorted subset of
  products from their records), `search_blocks` (top k kept across blocks; ties by catalog order as
  `rank`), `search_candidates` (S3 on each query's candidates; -1 / -inf padding); `from_config`
  reads `retrieval` and takes an optional IVF.
- `calibration.py`: `channel_stats_blocks` (count, sum, sum of squares per channel in float64 over
  blocks of products; also with the own-product exclusion of `photo_text`); the two `fit_*`
  functions take `block_products` and use it only above that many products (otherwise the
  notebook code, unchanged).
- `index.py`: `save_index(dtype=)` (float16), `load_index(mmap=)`, `build_index_blocks`
  (`build_index` on blocks of products, each block saved in `parts/` and reused on a re-run,
  assembled in `emb.npy` with a memory-mapped write, parts removed).
- `evaluation/efficiency.py`: `reference` (exhaustive top 50 by blocks), `evaluate` (overlap@50/@10,
  seed rank among the candidates, cost; per query, no query × product matrix), `summary`,
  `ivf_curve` (nlist 16/32/64 × the notebook's nprobe grid), `budget_table` (best overlap@50
  under 10/20/30/50% of the cost, per query set).
- `configs/default.yaml`: `index` (dtype float32, mmap false, block_products 20000) and `retrieval`
  (`preselect`: kind auto, auto_min_products 50000, nlist/nprobe null, kmeans seed 20261111,
  n_init 10, train_per_cluster 256, max_train 200000; block_products 20000). The thesis catalog
  (2483 products) stays below both thresholds: exhaustive search, notebook code paths.
- Tests (`tests/test_scalability.py`, 7): the IVF curve and the budget choice equal to cells 6, 8,
  10, 20 of the notebook run as they are on 300 synthetic products (all metrics, per-query seed
  ranks, costs, candidates); IVF with sampling, save/load, all clusters probed = all products,
  `auto_params`; search by blocks / on all candidates / IVF with every cluster = exhaustive
  ranking, IVF results = exhaustive ranking restricted to the candidates, `auto` threshold;
  calibration by blocks = full (within 1e-7, with and without exclusion; unchanged below the
  threshold); index by blocks = `build_index` with one block, resume from an existing part,
  float16 and memory map; config. `pytest`: 69 passed.
- `checks/step_10.ipynb` (launcher, CPU) with `checks/step_10/part_a.py`: exhaustive S3 on the 933
  queries (seed R@1/10/50 = 59.4 / 84.1 / 92.4), IVF curve and budget table against the 16 IVF rows
  of the notebook's table. Criterion set before the run: identical to 3 decimals; or, if the
  sklearn version changes the clusters, the same configurations within ±0.01 overlap and ±1 R
  point (reported as such). Query vectors missing from the input (the author lacks `qemb_gen.npy`
  and `qemb_testA.npy`) are encoded with the package on GPU and offered as `qemb_step10.zip`; then
  the exhaustive R@k may differ by up to 0.5 points and the table follows the ±0.01 / ±1 rule.
  Dry run on fake files: runs end to end.

Real-data check (2026-12-12, CPU + GPU to encode `qemb_testA.npy`, sklearn of the Kaggle image):
- exhaustive S3 on the 933 queries: seed R@1/10/50 59.4 / 84.1 / 92.4 = notebook (433 seeded queries);
- IVF curve: 30 configurations in 694 s; budget table: the same 16 rows as the notebook (same
  configurations: nlist=32·nprobe=1 at 10%, nlist=64·nprobe=4 at 20%, 64·8 at 30%, 64·16 at 50%),
  every value identical to the table's 3 decimals (re-checked from the printed output: max |Δ| 0.0,
  no NaN mismatch), also with the re-encoded set A query vectors.
- The script printed FAIL for the table because of two faults of the check, not of the package:
  the R columns of the generic queries are NaN on both sides and `NaN <= tol` is False, and the
  "identical" verdict was disabled whenever vectors were re-encoded. Fixed (both-NaN = equal;
  identical is judged on the values). Result: PASS.

Deviations: none in the logic. Not in the package: selective search by product (centroid and
ReDDE selectors), the t-SNE maps and plots (notebook). Remaining full matrices for large catalogs,
to handle in step 11: channel selection (`selection.py`) and the evaluation of the test sets work
on query × product matrices; fine for a few hundred queries on catalogs of up to some 100 000
products.

## Step 11 — pipeline, command line, final YAML, end-to-end checks

Decisions taken with the author: sub-steps 11a-11f; a build stage is skipped when its outputs
exist and were made with the same configuration (`--force` redoes it); background files given in
the YAML are used, otherwise the sets are generated; `import-index` for existing vectors; both
evaluations from the command line (retrieval with the optional VLM judge; generation with the
Claude judge); the end-to-end check regenerates the 5 pilot answers of step 9.

**11a — the remaining full matrices of step 10.**
- `selection.py`: `channel_blocks`, `ranks_by_blocks` (pass 1: the gold products' calibrated
  channel scores; pass 2 per elimination round: every variant of the round fused per block, products
  above the gold counted, ties by catalog order), `select_channels(block_products=)`;
  `backward_elimination` takes an optional `values` function (all the variants of a round at once);
  with the default the computation is the old one. `run_selection` passes `retrieval.block_products`.
- `retriever.py`: `seed_ranks` (exhaustive full matrix as before, or two passes by blocks).
- Tests: ranks by blocks = `seed_ranks` of the full fused scores on 4 channel sets; the selection by
  blocks = the full one (same channels, same rounds, deltas and intervals); retriever seed ranks by
  blocks = full.

**11b-11c — `pipeline.py`, `evaluation/runs.py`, `cli.py`.**
- `Builder`: stages `index` (`build_index_blocks`), `background` (only the kinds without files,
  plus the text set with `fusion.channels: auto`), `selection` (only with `auto`), `calibration`
  (`calibration.kinds`, default text and photo_text; text encoder freed before the joint one), `ivf`
  (only when `retrieval.preselect` uses it); `import_index` (checks rec_prod / rec_type against the
  records of the configuration). `manifest.json` records per stage a hash of its configuration
  sections, of the catalog file and of the earlier stages; an up-to-date stage is skipped.
- `RetrievalPipeline.from_config`: index (memory map with `index.mmap`), calibration, IVF; `encode`,
  `candidates` (S3), `rerank` (S4; photo queries with the mixed instruction), `search` (text, photo,
  or both: rank, product, title, S3 score, logit), `answer` (S4 context of `generation.context_size`
  products, generator from `generation.generators`, `generation.default_generator`); models loaded
  on first use, `release()`.
- `evaluation/runs.py`: `evaluate_retrieval` (S3 and S4 seed metrics from the rank in the first 100,
  which gives the same R@k and MRR@100 as the full ranking with no full matrix; S4 resumable
  through `s4_orders.jsonl`; "reference first %" with a reference column; S4 − S3 paired
  comparisons with Holm; VLM judge on the union of the top 10 and the judge metrics),
  `generate_answers` (S4 contexts, then the encoders and the reranker are freed and the generator
  runs with `run_generation`, resumable), `evaluate_generation` (format, expected outcome from
  judgment files or from the VLM judge on the context products, Claude judge, metric table,
  comparisons between generators).
- `cli.py` (`ragmm`): `build`, `build-index`, `import-index`, `background`, `select`, `calibrate`,
  `build-ivf`, `search`, `answer`, `generate`, `evaluate-retrieval`, `evaluate-generation`;
  `--config`, `--set section.key=value`; models injectable in `main` (tests).

**11d — final YAML and the end-to-end test.**
- `configs/default.yaml` made generic: catalog `my_catalog`, `data/catalog.jsonl`, `data/images`,
  no sha256 (the thesis catalog, its path and sha256 moved to `thesis.yaml`); `calibration.kinds`;
  `generation.default_generator: gemma-12b`; the unused `queries: {}` removed; header updated.
- `tests/test_pipeline.py` (stand-in models: encoder, joint encoder, background generator,
  reranker, generator, VLM judge, Claude client) through `cli.main`: build of every stage on the
  synthetic catalog with the default configuration (generated background, automatic selection,
  calibration of both kinds, index by blocks of 4 products, search by blocks of 5), second build
  all skipped, a selection setting change redoes selection and calibration only; search (text,
  photo, photo + text, without reranking), answer; batch answers (resumed), retrieval evaluation
  with the judge (first-100 ranks = exact ranks; S4 resumed without reranker calls), generation
  evaluation with the judge of the contexts; import of an index in another artifacts folder,
  background and selection not needed, IVF built and used. `pytest`: 73 passed.

**11e — `checks/step_11.ipynb` (GPU T4 x2, ~2-3 h, resumable).** The thesis catalog with
`thesis.yaml` through `ragmm` commands: `import-index` (emb_v3), `build` (calibration on the 533
text and 495 photo + text background queries), `evaluate-retrieval` on the test C known-item queries
and on test M, `generate` of the 5 pilot answers. Criteria set before the run: published values
within 0.5 points (set C S3 R@1 40.5, R@10 83.5, MRR 54.07; S4 R@1 52.5, MRR 65.54; test M M-joint
and M-RR R@1/R@10/R@50/MRR and reference first, from `risultati_testM.json`); photo + text
calibration within 0.002 of `risultati_testM.json`; pilot answers: same contexts 5/5, same outcome
and cited products in at least 4/5 (identical text reported).

Real-data check (2026-12-12/13):
- Full run (2026-12-12, "Save version", about 2-3 h): `compare.py` stopped at the import of
  `ragmm` (the editable install is not seen by the running kernel; fixed with a `sys.path` entry)
  before the pilot-answer comparison and before printing its lines; the cell then printed "STEP 11
  CHECK: PASSED" on the checks already recorded, all true: manifest (index imported, calibration
  built), calibration (image, title, desc; 533 text and 495 photo + text background queries; photo
  + text statistics within 0.002), set C S3 and S4, test M M-joint and M-RR within 0.5 points of the
  published values. The metric values themselves were not printed. Fixed: the verdict is now
  printed by `compare.py` itself, only after all 7 checks (none if the script stops).
- Generation mini-run (2026-12-13, cells given in the chat, not in the repo): `import-index`,
  `build` with `calibration.kinds=[text]` (533 background queries, channels image, title, desc),
  `generate` of the 5 pilot queries: PASS — same S4 context 5/5, same outcome 5/5, same cited
  products 5/5, identical text 5/5, input tokens equal (3607, 3161, 3764, 2993, 3738).
- Result: the system run through `ragmm` on the thesis catalog reproduces calibration, S3, S4,
  M-joint, M-RR and the pilot answers.

## Future work (decided with the author)

- Text background: with the generated set (248 known-item queries) S3 on set C loses 1.7 MRR
  points and 3.5 R@10 points against the thesis background (533 queries, 300 of them generic
  queries without a product). Possible improvements: a larger text set, or a share of
  exploratory queries as in set C.

- Pinned library versions (a requirements file for reproduction): re-running the VLM judge with
  newer `transformers`/`bitsandbytes` gives the same grades but expected scores within about ±0.07.

## Open questions

- `bgM_query.csv`: resolved — `data/README.md` lists the 495-row file of the author's Kaggle
  dataset (sha `f2687b5a…`, confirmed by the author), the one behind the published results; the
  499-row copy (`c2e2fbd7…`) is the version before the removal of the rows shared with test M.
- `test-set-query-img` prints a sha256 `341252ab…` for 227 queries; the frozen file has 226
  queries (`9cefc493…`): one query removed after the manual check, to confirm.
- Thesis documents (pre-registrations, generation task definition) not included for now.
- Early prototypes not in the zip (`tesi-prima-prova`, `step1_colpali_setup`, …): left out.

## Next step: finish step 11

- 11f: README draft, written with the author (what the system does, install, data, the commands
  of a run on a new catalog, reproducing the thesis, large catalogs, results and their notebooks,
  license).

## Experiment: second catalog (RQ4), branch `exp-new-catalog`

Decided with the author (2026-12-27): the system is run, as it is, on a catalog of another domain
to test that it configures itself without labels.
- Catalog: Amazon Reviews 2023, Grocery_and_Gourmet_Food; 2,500 products drawn at random with the
  rules of `dataset_v2` (title, description, main category, main photo, English title, titles
  deduplicated) plus a non-empty category path. 150 test products drawn before the background and
  excluded from it (`test_products.csv`).
- `configs/grocery.yaml`: default configuration (generic instructions, channels `auto`); the only
  catalog-specific settings are the background prompts (`prompts/background/grocery/`: store type,
  photo context, difference examples and style examples changed, nothing else) and
  `category_skip_levels: 1` (no audience level in the category path).
- Part 1 (`experiments/09_new_catalog/new-catalog-build.ipynb`): catalog, then `ragmm build`.
- Part 2 (`new-catalog-eval.ipynb`): test queries on the 150 test products, same generator and checks
  as the background but other prompts (`prompts/evaluation/grocery_test/`: other wording, other style
  examples) and another seed; S0 (all index channels, raw cosine, max) vs S3 (automatic) vs S4 (K =
  20) with `evaluate-retrieval`; seed metrics, paired bootstrap and permutation, Holm over S3 − S0 and
  S4 − S3 (MRR); optional VLM judge on the top-10 of the three systems. Fake-data check of the test
  prompts and of the generation with a fake generator.
- Fake-data check: config read, exclusions respected by the background sample, grocery prompts
  filled, photo + text candidate pairs built.

## Results registry and K = 20, branch `results-registry`

Decided with the author (2026-12-27):
- `docs/RESULTS.md`: every number of every experiment notebook in `experiments/`, in run order, with
  notebook and cell, plus the human validation of the judge and the repository checks; index by
  thesis chapter and research question at the end. Numbers taken from the saved notebook outputs.
- Reranker K = 20 (the thesis value): `configs/default.yaml` `reranker.top_k: 50 → 20`; nothing else
  changed. Sets A and C already have K = 20 (`R20` in `exp-4-reranker` and `baselne-sistemi-test-c`,
  seed and judge); for test V and test M it is derived from the saved reranker scores (first 20
  candidates of each query reordered), after checking that K = 50 reproduces the published values.
- Note: the S4 values with K = 50 in the step 11 criteria stay as they were (they check the K = 50
  runs); a run with this configuration gives the R20 values.
