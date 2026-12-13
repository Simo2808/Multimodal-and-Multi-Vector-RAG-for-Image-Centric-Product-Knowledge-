# Step 11 check, preparation: the configuration and the query files for the command line.
# The system is then run as a user would, with `ragmm` commands (checks/step_11.ipynb), on the
# thesis catalog with configs/thesis.yaml: existing vectors imported, calibration built, test C
# (text, S3 and S4), test M (photo + text, M-joint and M-RR), 5 pilot answers (Gemma).
import os, sys
from pathlib import Path
import pandas as pd, yaml

KAGGLE = Path(os.environ.get("RAGMM_CHECK_ROOT", "/kaggle"))
REPO, WORK, INPUT = KAGGLE / "working/ragmm_repo", KAGGLE / "working", KAGGLE / "input"

def find(name, required=True):
    f = next(INPUT.rglob(name), None)
    if f is None and required:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return f

NEEDED = ["*dataset_fashion_v3.jsonl", "images_v3", "emb_v3.npy", "rec_prod_v3.npy", "rec_type_v3.npy", "queries_v2.csv",
          "queries_generiche.csv", "testC_query.csv", "testM_query.csv", "bgM_query.csv", "risultati_testM.json",
          "generazioni_pilota_gen-v3.csv", "query_fuori_catalogo.csv"]
print("missing:", [n for n in NEEDED if find(n, False) is None] or "none")

# test M and its background without the products shared with test M (495 rows, as in step 5)
TEST_M = pd.read_csv(find("testM_query.csv"), dtype=str, keep_default_na=False)
BG_ALL = pd.read_csv(find("bgM_query.csv"), dtype=str, keep_default_na=False)
shared = set(TEST_M["ref_id"]) | set(TEST_M["seed_id"])
BG = BG_ALL[~(BG_ALL["ref_id"].isin(shared) | BG_ALL["seed_id"].isin(shared))]
BG.to_csv(WORK / "bgM_used.csv", index=False)
names = set(TEST_M["ref_file"]) | set(BG["ref_file"])
REF_IN = next((f.parent for f in INPUT.rglob("*.jpg") if f.name in names), None)
assert REF_IN is not None, "photos of the test M queries not found: add ref_images (folder or zip)"
TEST_M.to_csv(WORK / "testM.csv", index=False)

# test C: the known-item queries (with a seed product), as the published S3 / S4 seed metrics
TEST_C = pd.read_csv(find("testC_query.csv"), dtype=str, keep_default_na=False)
TEST_C[TEST_C["seed_id"] != ""].to_csv(WORK / "testC_known.csv", index=False)

# the 5 pilot queries regenerated in step 9
OOC = pd.read_csv(find("query_fuori_catalogo.csv"), dtype=str, keep_default_na=False)
qtext = {**dict(zip(TEST_C["query_id"], TEST_C["query"])), **dict(zip(OOC["query_id"], OOC["query"]))}
PILOT = ["C_335", "C_392", "C_160", "OOC_06", "OOC_41"]
pd.DataFrame({"query_id": PILOT, "query": [qtext[q] for q in PILOT]}).to_csv(WORK / "pilot5.csv", index=False)

QWEN = WORK / "Qwen3-VL-Embedding"
conf = {"extends": str(REPO / "configs/thesis.yaml"), "root": str(REPO), "artifacts": str(WORK / "artifacts"),
        "catalog": {"path": str(find("*dataset_fashion_v3.jsonl")), "images_dir": str(find("images_v3"))},
        "encoder": {"repo_dir": str(QWEN)}, "reranker": {"repo_dir": str(QWEN)},
        "calibration": {"background": {"text": [str(find("queries_v2.csv")), str(find("queries_generiche.csv"))],
                                       "photo_text": [str(WORK / "bgM_used.csv")]},
                        "photo_text": {"images_dir": str(REF_IN)}}}
CONF = WORK / "step11.yaml"
CONF.write_text(yaml.safe_dump(conf), encoding="utf-8")
EMB, RP, RT = find("emb_v3.npy"), find("rec_prod_v3.npy"), find("rec_type_v3.npy")
print(f"test C known-item: {(TEST_C['seed_id'] != '').sum()} | test M: {len(TEST_M)} | photo + text background: {len(BG)} (495)")
print("configuration:", CONF)
