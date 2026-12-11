# Step 9 check, part (a), CPU: the pilot of the thesis recomputed with the package from the saved
# answers: prompt, contexts, format checks, expected outcome, decision F1 macro. The judge caches and
# the claim tables of the thesis are not available, so the faithfulness metrics are not re-checked
# here (their code is tested against gen_lib in tests/test_generation.py).
# Run from checks/step_09.ipynb (`%run -i`).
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
from ragmm.evaluation.generation_metrics import decision_frame, metric_value

def find(name, required=True):
    f = next(INPUT.rglob(name), None)
    if f is None and required:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return f

NEEDED = ["generazioni_pilota_gen-v3.csv", "testC_query.csv", "candidati_testC_top50.csv",
          "rerank_scores_testC.csv", "judgments_testC.csv", "*dataset_fashion_v3.jsonl", "images_v3"]
OPTIONAL = ["query_fuori_catalogo.csv", "contesto_ooc_top5.csv", "judgments_ooc.csv", "revisione_esito_ooc.csv"]
print("missing (needed):", [n for n in NEEDED if find(n, False) is None] or "none")
print("missing (optional):", [n for n in OPTIONAL if find(n, False) is None] or "none")
cfg = load_config(REPO / "configs/thesis.yaml", overrides={"catalog": {
    "path": str(find("*dataset_fashion_v3.jsonl")), "images_dir": str(find("images_v3"))}})
GEN = cfg.section("generation")
gen_instr = cfg.prompt("generation").text
res = []

# prompt and saved answers
G = read_generations(find("generazioni_pilota_gen-v3.csv")).drop_duplicates(["generator", "query_id"])
res.append((f"prompt sha12 {sha12(gen_instr)} = the pilot's {sorted(G['prompt_sha'].unique())} = 707902ce20c6",
            sha12(gen_instr) == "707902ce20c6" and set(G["prompt_sha"]) == {"707902ce20c6"}))
print("answers:", len(G), "| generators:", sorted(G["generator"].unique()))

# contexts: the pilot's contexts must be the first 5 of S4 rebuilt from the files
# (without contesto_ooc_top5.csv only the set C contexts are rebuilt; the OOC ones are taken from the pilot file)
ctx = contexts_from_files(find("candidati_testC_top50.csv"), find("rerank_scores_testC.csv"), find("contesto_ooc_top5.csv", False))
chk = G if find("contesto_ooc_top5.csv", False) else G[G["query_id"].map(subset_of) == "C"]
same_ctx = sum(ctx.get(q) == c.split() for q, c in zip(chk["query_id"], chk["context"]))
res.append((f"pilot contexts = contexts rebuilt from candidates + logits"
            f"{' / OOC file' if len(chk) == len(G) else ' (set C only: no OOC file)'}: {same_ctx}/{len(chk)}", same_ctx == len(chk)))
CTX = dict(zip(G["query_id"], G["context"].str.split()))

# queries (thesis files)
test_c = pd.read_csv(find("testC_query.csv"), dtype=str, keep_default_na=False)
qtext = dict(zip(test_c["query_id"], test_c["query"]))
if (f := find("query_fuori_catalogo.csv", False)) is not None:   # only part (b) needs the query texts
    ooc = pd.read_csv(f, dtype={"query_id": str}); qtext |= dict(zip(ooc["query_id"], ooc["query"]))

# format checks and decision
R = pd.concat([G[["generator", "query_id"]].reset_index(drop=True), pd.DataFrame([parse(a) for a in G["answer"]])], axis=1)
print("\nformat checks (answers passing):"); print(R[FORMAT_CHECKS].sum().astype(int).to_dict())
jfiles = [find("judgments_testC.csv")] + ([f] if (f := find("judgments_ooc.csv", False)) else [])
exp, src = expected_outcomes(CTX, grades_from_files(jfiles), find("revisione_esito_ooc.csv", False))
print("expected outcome source:", pd.Series(src).value_counts().to_dict(), "| queries without:", sorted(set(G["query_id"]) - set(exp)))
D = decision_frame(R, exp)

print("\nconfusion (expected × predicted):"); print(pd.crosstab(D["expected"], D["predicted"]).to_string())
F1 = {sub: metric_value("decision_f1_macro", D[(D["subset"] == sub) | (sub == "all")], None) for sub in ("all", "C", "out of catalog")}
PUB = {"all": 0.729, "C": 0.778, "out of catalog": 0.400}      # published pilot, gemma-3-12b
print("decision F1 macro:", {k: round(v, 3) for k, v in F1.items()})
res.append((f"decision F1 macro = published pilot (all {F1['all']:.3f}/0.729, C {F1['C']:.3f}/0.778, "
            f"out of catalog {F1['out of catalog']:.3f}/0.400)", all(round(F1[k], 3) == v for k, v in PUB.items())))
D.to_csv(WORK / "step09_decision.csv", index=False)
print()
for name, ok in res: print("PASS" if ok else "FAIL", "-", name)
