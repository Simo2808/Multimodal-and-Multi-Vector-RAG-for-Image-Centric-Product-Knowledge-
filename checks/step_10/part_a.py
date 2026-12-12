# Step 10 check (CPU): the IVF per channel of the package against the results of selective-search-0
# (07_efficiency), on the same 933 queries (233 queries_v2, 300 generic, 400 of set A), the same
# calibration (533 background queries) and the same catalog vectors (emb_v3).
# 1. exhaustive S3 reference: R@1/10/50 of the seed as printed in the notebook (59.4 / 84.1 / 92.4);
# 2. IVF curve (nlist 16, 32, 64; nprobe grid of the notebook) and the budget table (10/20/30/50%):
#    every IVF row of the notebook's table (cell 25), per query set.
# Criterion set before the run: identical to the table's 3 decimals (|Δ| ≤ 0.0005, 0.05 for the R
# columns) = PASS; if the k-means clusters change with the sklearn version, PASS within ±0.01 of
# overlap and ±1 point of R@10/R@50 (and the same chosen configuration), reported as such.
# Query vectors missing from the input (qemb_*.npy) are encoded with the package (GPU; encoder
# verified in the step 2-3 checks, cos ≥ 0.9995) and offered as qemb_step10.zip; then the
# exhaustive R@k may differ by up to 0.5 points and the table is judged with the ±0.01 / ±1 rule.
# Run from checks/step_10.ipynb (`%run -i`).
import io, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd

KAGGLE = Path(os.environ.get("RAGMM_CHECK_ROOT", "/kaggle"))
REPO, WORK, INPUT = KAGGLE / "working/ragmm_repo", KAGGLE / "working", KAGGLE / "input"
sys.path.insert(0, str(REPO / "src"))
for m in [m for m in sys.modules if m in ("ragmm", "notebook_code", "fake_model") or m.startswith("ragmm.")]: del sys.modules[m]
import sklearn
from ragmm.config import load_config
from ragmm.catalog import catalog_from_config
from ragmm.records import records_from_config
from ragmm.calibration import Calibration, channel_stats
from ragmm.retriever import Retriever
from ragmm.evaluation import efficiency as ef

def find(name, required=True):
    f = next(INPUT.rglob(name), None)
    if f is None and required:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return f

NEEDED = ["*dataset_fashion_v3.jsonl", "emb_v3.npy", "rec_prod_v3.npy", "rec_type_v3.npy", "queries_v2.csv",
          "queries_generiche.csv", "testA_articolo_noto.csv", "testA_esplorative.csv"]
OPTIONAL = ["qemb_v2.npy", "qemb_gen.npy", "qemb_testA.npy"]   # encoded on GPU when missing
print("missing:", [n for n in NEEDED if find(n, False) is None] or "none", "| to encode:",
      [n for n in OPTIONAL if find(n, False) is None] or "none", "| sklearn", sklearn.__version__)
cfg = load_config(REPO / "configs/thesis.yaml", overrides={"catalog": {"path": str(find("*dataset_fashion_v3.jsonl"))}})
cat = catalog_from_config(cfg); rec = records_from_config(cfg, cat); n = len(cat)
emb = np.load(find("emb_v3.npy"))
assert (np.load(find("rec_prod_v3.npy")) == rec.prod).all() and (np.load(find("rec_type_v3.npy")) == rec.type).all()
res = []

# queries as in cell 4
queries = pd.read_csv(find("queries_v2.csv"), dtype=str); q_gen = pd.read_csv(find("queries_generiche.csv"), dtype=str)
tA_n = pd.read_csv(find("testA_articolo_noto.csv"), dtype=str); tA_e = pd.read_csv(find("testA_esplorative.csv"), dtype=str)
QFILES = {"qemb_v2.npy": list(queries["query"]), "qemb_gen.npy": list(q_gen["query"]),
          "qemb_testA.npy": list(tA_n["query"]) + list(tA_e["query"])}     # set A: articolo noto, then esplorative (cell 4)
REENCODED = [f for f in QFILES if find(f, False) is None]
if REENCODED:
    import shutil
    from IPython.display import FileLink, display
    from ragmm.encoders import STEncoder
    enc = STEncoder.from_config(cfg)
    QDIR = WORK / "qemb_step10"; QDIR.mkdir(exist_ok=True)
    for f in REENCODED:
        np.save(QDIR / f, enc.encode_queries(QFILES[f]))
    shutil.make_archive(str(WORK / "qemb_step10"), "zip", QDIR); display(FileLink("qemb_step10.zip"))
    del enc; import gc, torch; gc.collect(); torch.cuda.empty_cache()
    print("encoded with the package:", REENCODED, "-> download qemb_step10.zip and add the files to your Kaggle dataset")
load_q = lambda f: np.load(WORK / "qemb_step10" / f) if f in REENCODED else np.load(find(f))
qemb_v2, qemb_gen, qemb_A = load_q("qemb_v2.npy"), load_q("qemb_gen.npy"), load_q("qemb_testA.npy")
assert len(qemb_v2) == len(queries) and len(qemb_gen) == len(q_gen) and len(qemb_A) == len(tA_n) + len(tA_e)
SETS = pd.Series(["queries_v2"] * len(queries) + ["generiche"] * len(q_gen) + ["set A"] * (len(tA_n) + len(tA_e)))
seed_ids = list(queries["seed_id"].fillna("")) + [""] * len(q_gen) + list(tA_n["seed_id"]) + [""] * len(tA_e)
pid_idx = {p: i for i, p in enumerate(cat.ids)}
seed_ix = np.array([pid_idx.get(s, -1) if s else -1 for s in seed_ids])
QE = np.vstack([qemb_v2, qemb_gen, qemb_A]).astype(np.float32)
print(len(QE), "queries:", SETS.value_counts().to_dict(), "| with seed:", int((seed_ix >= 0).sum()))

# calibration with the 533 background queries (cell 6) and the retriever on image, title, desc
CH = ["image", "title", "desc"]
stats = channel_stats(np.vstack([qemb_v2, qemb_gen]) @ emb.T, rec.prod, rec.type, CH, n)
r = Retriever(emb, rec.prod, rec.type, n, Calibration({"text": stats}), tuple(CH))
t0 = time.time()
ref = ef.reference(r, QE)
full = ef.evaluate(r, QE, [np.arange(n)] * len(QE), np.full(len(QE), ef.n_vectors(r)), ref, seed_ix)
has = seed_ix >= 0
Rk = {k: round(100 * (full["seed_rank"][has] <= k).mean(), 1) for k in (1, 10, 50)}
tol = 0.5 if REENCODED else 0.0
res.append((f"exhaustive S3: seed R@1/10/50 {Rk[1]} / {Rk[10]} / {Rk[50]} (notebook 59.4 / 84.1 / 92.4), {int(has.sum())} queries (433)"
            + (f" — re-encoded {REENCODED}: ±0.5 allowed" if REENCODED else ""),
            int(has.sum()) == 433 and all(abs(a - b) <= tol + 1e-9 for a, b in zip((Rk[1], Rk[10], Rk[50]), (59.4, 84.1, 92.4)))))

curve, perq = ef.ivf_curve(r, QE, seed_ix, ref=ref)
T = ef.budget_table(curve, perq, has, SETS)
print(f"IVF curve: {len(curve)} configurations in {time.time() - t0:.0f} s\n")
print(curve.round(3).to_string(index=False)); print()
print(T.round(3).to_string(index=False))

# the IVF rows of the notebook's table (cell 25)
nb = json.loads((REPO / "experiments/07_efficiency/selective-search-0.ipynb").read_text(encoding="utf-8"))
P = pd.read_html(io.StringIO("".join(nb["cells"][25]["outputs"][0]["data"]["text/html"])))[0]
P.columns = ["budget %", "strategy", "queries", "configuration", "cost %", "products evaluated", "overlap@50", "overlap@10", "R@10 seed", "R@50 seed"]
P = P[P["strategy"] == "IVF per canale"].copy()
P["queries"] = P["queries"].replace({"tutte": "all"})
P["configuration"] = P["configuration"].str.replace("IVF per canale ", "", regex=False)
M = P.merge(T, on=["budget %", "queries"], suffixes=("_nb", ""))
COLS = ["cost %", "products evaluated", "overlap@50", "overlap@10", "R@10 seed", "R@50 seed"]
same_cfg = bool((M["configuration_nb"] == M["configuration"]).all()) and len(M) == len(P) == 16
# both NaN (R of the generic queries, which have no seed) counts as equal; one NaN only, as different
D = pd.DataFrame({c: np.where(M[c].isna() & M[f"{c}_nb"].isna(), 0.0, (M[c] - M[f"{c}_nb"]).abs().fillna(np.inf)) for c in COLS})
print("\nlargest |difference| with the notebook's IVF rows:", D.max().round(4).to_dict())
exact = same_cfg and all((D[c] <= (0.05 if c.startswith("R@") or c.startswith("cost") or c.startswith("products") else 0.0005) + 1e-9).all() for c in COLS)
close = same_cfg and (D[["overlap@50", "overlap@10"]] <= 0.01).all().all() and (D[["R@10 seed", "R@50 seed"]] <= 1).all().all()
res.append((f"IVF rows of the budget table = notebook (16 rows, same configurations: {same_cfg}): "
            + ("identical to 3 decimals" + (f" (with re-encoded {REENCODED})" if REENCODED else "") if exact else "within ±0.01 overlap / ±1 R point" if close else "DIFFERENT"), exact or close))
curve.to_csv(WORK / "step10_ivf_curve.csv", index=False); T.to_csv(WORK / "step10_ivf_budget.csv", index=False)
print()
for name, ok in res: print("PASS" if ok else "FAIL", "-", name)
