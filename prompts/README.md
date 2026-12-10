# Prompts

Multi-line prompt templates, referenced by path from `configs/default.yaml`. One-line strings
(instructions, fixed query texts) stay in the YAML. Every prompt is copied verbatim from the
notebook that used it; its sha256 is recorded in the artifacts of each run.

Planned files (added in the step that needs them):

| File | Used by | Source notebook |
|---|---|---|
| `background/text_query.txt` | text background queries | test-c |
| `background/mixed_query.txt` | photo + text background pairs | test-set-query-img |
| `generation/gen-v3.txt` | answer generation | gen_lib.py |
| `evaluation/judge_retrieval_vlm.txt` | VLM relevance judge (0/1/2) | baselne-sistemi-test-c |
| `evaluation/judge_gen_extract.txt` | generation judge, claim extraction | generation-eval |
| `evaluation/judge_gen_verify.txt` | generation judge, claim verification | generation-eval |
| `evaluation/photo_filter.txt` | photo or document filter | query-con-immagini |

Evaluation prompts are part of the thesis protocol: changing them makes results not comparable
with the published ones.
