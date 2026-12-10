# Experiments

The notebooks of the thesis, as they were run on Kaggle, grouped by topic. They are kept in
their original language (Italian) and with their text outputs, which document the results.
Figures that showed catalog product photos were removed (the catalog images are not
redistributed); plots are kept.

`docs/NOTEBOOK_MAP.md` gives, for each notebook, the question it answers, its outcome and the
package module that reproduces its logic.

| Folder | Topic |
|---|---|
| `00_dataset` | catalog construction |
| `01_early_baselines` | first pipelines (ColPali + MUVERA, parallel channels, single model), efficiency |
| `02_query_sets_and_judge` | generated query set (queries_v2) and VLM judge |
| `03_filters` | metadata filters (rules, GLiNER, LLM) |
| `04_channels_calibration_fusion` | channel ablation, calibration, fusion (S1, S3) |
| `05_confirmation_and_reranker` | confirmation sets A and C, reranker (S4), baselines B0–B3 |
| `06_image_and_mixed_queries` | photo queries (test V), photo + text queries (test M), background |
| `07_efficiency` | selective search |
| `08_generation` | answer generation and its evaluation |
