# Step 9 check, part (a), CPU: the pilot of the thesis recomputed with the package, from the saved
# answers and the saved judge caches (no API call). Run from checks/step_09.ipynb (`%run -i`).
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

import os
KAGGLE = Path(os.environ.get("RAGMM_CHECK_ROOT", "/kaggle"))     # another root only for a dry run on fake data
REPO, WORK, INPUT = KAGGLE / "working/ragmm_repo", KAGGLE / "working", KAGGLE / "input"
sys.path.insert(0, str(REPO / "src"))
for m in [m for m in sys.modules if m in ("ragmm", "notebook_code", "fake_model") or m.startswith("ragmm.")]: del sys.modules[m]
from ragmm.config import load_config
from ragmm.catalog import catalog_from_config
from ragmm.generation.prompt import sha12
from ragmm.generation.parse import parse, FORMAT_CHECKS
from ragmm.generation.context import contexts_from_files, grades_from_files, expected_outcomes, subset_of
from ragmm.generation.generators import read_generations
from ragmm.evaluation.generation_judge import JudgeRunner, extract_claims, verify_claims
from ragmm.evaluation.generation_metrics import METRICS, decision_frame, per_answer_faithfulness, metrics_table

find = lambda name, required=True: next(INPUT.rglob(name), None) if not required else next(INPUT.rglob(name))
cfg = load_config(REPO / "configs/thesis.yaml", overrides={"catalog": {
    "path": str(find("*dataset_fashion_v3.jsonl")), "images_dir": str(find("images_v3"))}})
GEN = cfg.section("generation"); JM = GEN["judge"]["model"]
gen_instr, ex_instr, ve_instr = (cfg.prompt(n).text for n in ("generation", "judge_gen_extract", "judge_gen_verify"))
res = []

# prompt and saved answers
G = read_generations(find("generazioni_pilota_gen-v3.csv")).drop_duplicates(["generator", "query_id"])
res.append((f"prompt sha12 {sha12(gen_instr)} = the pilot's {sorted(G['prompt_sha'].unique())} = 707902ce20c6",
            sha12(gen_instr) == "707902ce20c6" and set(G["prompt_sha"]) == {"707902ce20c6"}))
print("answers:", len(G), "| generators:", sorted(G["generator"].unique()))

# contexts: the pilot's contexts must be the first 5 of S4 rebuilt from the files
ctx = contexts_from_files(find("candidati_testC_top50.csv"), find("rerank_scores_testC.csv"), find("contesto_ooc_top5.csv"))
same_ctx = sum(ctx.get(q) == c.split() for q, c in zip(G["query_id"], G["context"]))
res.append((f"pilot contexts = contexts rebuilt from candidates + logits / OOC file: {same_ctx}/{len(G)}", same_ctx == len(G)))
CTX = dict(zip(G["query_id"], G["context"].str.split()))

# queries (thesis files)
test_c = pd.read_csv(find("testC_query.csv"), dtype=str, keep_default_na=False)
ooc = pd.read_csv(find("query_fuori_catalogo.csv"), dtype={"query_id": str})
qtext = {**dict(zip(test_c["query_id"], test_c["query"])), **dict(zip(ooc["query_id"], ooc["query"]))}

# format checks and decision
R = pd.concat([G[["generator", "query_id"]].reset_index(drop=True), pd.DataFrame([parse(a) for a in G["answer"]])], axis=1)
print("\nformat checks (answers passing):"); print(R[FORMAT_CHECKS].sum().astype(int).to_dict())
jfiles = [find("judgments_testC.csv")] + ([f] if (f := find("judgments_ooc.csv", False)) else [])
exp, src = expected_outcomes(CTX, grades_from_files(jfiles), find("revisione_esito_ooc.csv", False))
print("expected outcome source:", pd.Series(src).value_counts().to_dict(), "| queries without:", sorted(set(G["query_id"]) - set(exp)))
D = decision_frame(R, exp)

# judge from the caches only (client=None: a request missing from the cache stops the check)
cat = catalog_from_config(cfg)
runner = JudgeRunner(None, WORK)
A = extract_claims(R, qtext, CTX, ex_instr, JM, runner, extra_dirs=[INPUT])
A = verify_claims(A, ve_instr, JM, cat, runner, extra_dirs=[INPUT])
AP = A[A["product"] != "general"]
FA = per_answer_faithfulness(AP.dropna(subset=["label"]))
B, SEED = GEN["judge"]["stats"]["B"], GEN["judge"]["stats"]["seed"]
T = metrics_table(D, FA, B=B, seed=SEED)
P = T.pivot_table(index=["generator", "subset"], columns="metric", values="value")[METRICS]
print(); print(P.round(3).to_string())

# published pilot results (generation-eval, gemma-3-12b)
PUB = {("all", "decision_f1_macro"): 0.729, ("C", "decision_f1_macro"): 0.778, ("out of catalog", "decision_f1_macro"): 0.400,
       ("all", "faithfulness"): 0.888, ("C", "faithfulness"): 0.893, ("out of catalog", "faithfulness"): 0.867,
       ("all", "contradiction_rate"): 0.038, ("C", "contradiction_rate"): 0.031, ("out of catalog", "contradiction_rate"): 0.067,
       ("all", "clean_answers"): 0.667}
g0 = "gemma-3-12b"
bad = {k: round(float(P.loc[(g0, k[0]), k[1]]), 3) for k, v in PUB.items() if round(float(P.loc[(g0, k[0]), k[1]]), 3) != v}
res.append((f"metrics = published pilot table (10 values, 3 decimals){'; differ: ' + str(bad) if bad else ''}", not bad))
n_lab = int(AP["label"].notna().sum()); nei = float((AP.dropna(subset=["label"])["label"] == "NOT_ENOUGH_INFO").mean())
n_gen = int((A["product"] == "general").sum()); n_ans = len(FA)
res.append((f"claims with a verdict {n_lab} (161), NOT_ENOUGH_INFO share {nei:.6f} (0.074534), general claims {n_gen} (18), "
            f"answers with claims {n_ans} (15), claims without verdict {int(AP['label'].isna().sum())} (0)",
            (n_lab, round(nei, 6), n_gen, n_ans, int(AP["label"].isna().sum())) == (161, 0.074534, 18, 15, 0)))
T.to_csv(WORK / "step09_metrics.csv", index=False); A.to_csv(WORK / "step09_claims.csv", index=False)
print()
for name, ok in res: print("PASS" if ok else "FAIL", "-", name)
