# Step 11 check, comparison with the published results (tolerance 0.5 points, as steps 3-5).
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

KAGGLE = Path(os.environ.get("RAGMM_CHECK_ROOT", "/kaggle"))
WORK, INPUT = KAGGLE / "working", KAGGLE / "input"
sys.path.insert(0, str(WORK / "ragmm_repo/src"))     # the editable install is not seen by the running kernel
find = lambda name: next(INPUT.rglob(name))
TOL = 0.5
res = []
art = WORK / "artifacts" / "fashion_v3"
man = json.loads((art / "manifest.json").read_text())
res.append((f"build stages recorded: {sorted(man)} (index imported, calibration built)",
            "imported_from" in man.get("index", {}) and "calibration" in man))
cal = json.loads((art / "calibration.json").read_text())
PUB_M = json.loads(find("risultati_testM.json").read_text())
CH = cal["meta"]["channels"]
d = max(abs(cal["kinds"]["photo_text"][t][j] - PUB_M["calibrazione"]["foto+testo"][t][j]) for t in CH for j in (0, 1))
res.append((f"calibration: channels {CH}, {cal['meta']['n_background_text']} text (533) and "
            f"{cal['meta']['n_background_photo_text']} photo + text (495) background queries; photo + text vs "
            f"risultati_testM.json max |diff| {d:.5f} (0.002)",
            CH == ["image", "title", "desc"] and cal["meta"]["n_background_text"] == 533
            and cal["meta"]["n_background_photo_text"] == 495 and d < 0.002))

def check(name, got, ref):
    bad = {k: (got[k], v) for k, v in ref.items() if abs(got[k] - v) > TOL}
    res.append((f"{name}: " + " | ".join(f"{k} {got[k]:.2f} (ref {v})" for k, v in ref.items()), not bad))

C = json.loads((WORK / "ev_C" / "summary.json").read_text())
print("test C:", C["with_seed"], "known-item queries")
check("set C S3", C["seed"]["S3"], {"R@1": 40.5, "R@10": 83.5, "MRR": 54.07})
check("set C S4", C["seed"]["S4"], {"R@1": 52.5, "MRR": 65.54})
M = json.loads((WORK / "ev_M" / "summary.json").read_text())
for sys_, name in (("S3", "M-joint"), ("S4", "M-RR")):
    ref = {k: PUB_M["seed"][name][k] for k in ("R@1", "R@10", "R@50", "MRR")}
    ref["reference first %"] = PUB_M["R_al_primo_posto"][name]
    check(f"test M {name}", M["seed"][sys_], ref)

# 5 pilot answers: same contexts (S4 of the pipeline) and the same answers as the pilot
from ragmm.generation.generators import read_generations
from ragmm.generation.parse import parse
P = read_generations(find("generazioni_pilota_gen-v3.csv")).drop_duplicates("query_id").set_index("query_id")
N = read_generations(WORK / "gen5.csv").set_index("query_id")
same_ctx = sum(N.loc[q, "context"] == P.loc[q, "context"] for q in N.index)
same_out = sum(parse(N.loc[q, "answer"])["outcome"] == parse(P.loc[q, "answer"])["outcome"] for q in N.index)
same_cit = sum(parse(N.loc[q, "answer"])["cited_line"] == parse(P.loc[q, "answer"])["cited_line"] for q in N.index)
same_txt = sum(str(N.loc[q, "answer"]).strip() == str(P.loc[q, "answer"]).strip() for q in N.index)
res.append((f"pilot answers through the pipeline: same context {same_ctx}/5, same outcome {same_out}/5, same cited "
            f"{same_cit}/5, identical text {same_txt}/5", same_ctx == 5 and same_out >= 4 and same_cit >= 4))
for name, ok in res: print("PASS" if ok else "FAIL", "-", name)
# the verdict is printed here, so a run stopped by an error prints none (with `%run`, the next lines of a cell still run)
print("\nSTEP 11 CHECK:", "PASSED" if len(res) == 7 and all(ok for _, ok in res) else "FAILED")
