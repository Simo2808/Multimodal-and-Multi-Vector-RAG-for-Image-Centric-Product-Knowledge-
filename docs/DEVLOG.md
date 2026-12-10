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
| 1 | `config`, `catalog`, `channels`, `records` | next |
| 2 | `encoders`, `index` | todo |
| 3 | `scoring`, `calibration`, `retriever` (S3) | todo |
| 4 | `reranker` (S4, text and mixed instructions) | todo |
| 5 | photo queries: M-joint, photo-only | todo |
| 6 | `background` (text set, photo + text set) | todo |
| 7 | `selection` | todo |
| 8 | `evaluation` | todo |
| 9 | `generation` | todo |
| 10 | `pipeline`, `cli`, final YAML, end-to-end checks, README draft | todo |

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
- Baselines (B0–B3), filters, efficiency and selective search stay as notebooks, not modules.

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

## Open questions

- `bgM_query.csv`: the reference is the author's copy (sha256 `c2e2fbd7…`, 499 queries); the
  notebooks of test M checked `f2687b5a…`. The step 6 check runs on the author's copy.
- `test-set-query-img` prints a sha256 `341252ab…` for 227 queries; the frozen file has 226
  queries (`9cefc493…`): one query removed after the manual check, to confirm.
- Thesis documents (pre-registrations, generation task definition) not included for now.
- Early prototypes not in the zip (`tesi-prima-prova`, `step1_colpali_setup`, …): left out.

## Next step: step 1 — `config`, `catalog`, `channels`, `records`

Reference: `baselne-sistemi-test-c.ipynb` cell 9 (identical in test-set-query-img cell 7,
query-con-immagini, query-miste-testing); field names from `dataset_v2.ipynb`.

1. `channels.py`: copy `clean_text`, `details_text`, `chunk_words(text, n=100, max_chunks=3)`.
2. `catalog.py`: read JSONL; `_s` helper; image path = images dir / basename(`image_path`);
   field mapping from the YAML (title, categories, description, features, details, image,
   optional audience and group).
3. `records.py`: same order as the notebook — image; title; category (`" > ".join(categories[1:])`,
   if not empty); description blocks (only if ≥ 5 words, max 3); features blocks (max 3);
   details (max 1 block). Returns `rec_prod`, `rec_type`, texts.
   Channel rules (source field, cleaner, min words, max blocks) in the YAML.
4. `config.py`: load YAML, resolve prompt files, sha256 of each prompt, basic validation.
5. `tests/fixtures/`: synthetic catalog (~10 products, same schema, edge cases: description
   under 5 words, missing features/details, text over 300 words, HTML tags, duplicates).
6. Equivalence test: execute the notebook's cell 9 source (read from the .ipynb) on the fixture
   and compare with `records.build_records`.
7. `checks/step_01.ipynb` (CPU): on the real catalog, compare `rec_prod`/`rec_type` with
   `rec_prod_v3.npy`/`rec_type_v3.npy` and the texts with the notebook code.
