# Step 9 check, part (b), GPU: the package's Gemma generator re-answers 5 pilot queries (3 of set C,
# 2 out of catalog) with the same prompt, contexts and cards (150/60/40 words, as generation-0); the
# input tokens must equal the pilot's; outcome and cited products are compared with the saved answers. Run after part_a.py, from checks/step_09.ipynb (`%run -i`).
from ragmm.generation.generators import GemmaGenerator
from ragmm.generation.prompt import build_content
from ragmm.catalog import catalog_from_config

cat = catalog_from_config(cfg)

# 3 of set C and 2 out of catalog; without the OOC query texts, 5 of set C
has_q = G["query_id"].isin(qtext)
oo = list(G.loc[has_q & (G["query_id"].map(subset_of) == "out of catalog"), "query_id"][:2])
pick = list(G.loc[has_q & (G["query_id"].map(subset_of) == "C"), "query_id"][:5 - len(oo)]) + oo
gen = GemmaGenerator(GEN["generators"]["gemma-12b"])
import torch
print("GPUs:", torch.cuda.device_count(), "| layers per device:",
      pd.Series(getattr(gen.model, "hf_device_map", {"all": 0})).value_counts().to_dict(),
      "| memory GB:", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())])
saved = dict(zip(G["query_id"], G["answer"]))
G_tok = dict(zip(G["query_id"], G["tokens_in"])) if "tokens_in" in G.columns else {}
WORDS = GEN["card_words"]
same_out = same_cit = same_txt = same_tok = 0
for q in pick:
    text, info = gen.generate(build_content(gen_instr, cat, CTX[q], qtext[q], words=WORDS))
    a, b = parse(text), parse(saved[q])
    same_out += a["outcome"] == b["outcome"]; same_cit += a["cited_line"] == b["cited_line"]; same_txt += text.strip() == str(saved[q]).strip()
    same_tok += info["tokens_in"] == G_tok.get(q)
    w1, w2 = text.split(), str(saved[q]).split()
    pre = next((i for i, (x, y) in enumerate(zip(w1, w2)) if x != y), min(len(w1), len(w2)))
    print(f"{q}: outcome {a['outcome']} (saved {b['outcome']}) | cited {a['cited_line'] or '-'} (saved {b['cited_line'] or '-'}) | "
          f"same text {text.strip() == str(saved[q]).strip()} | tokens in {info['tokens_in']} (saved {G_tok.get(q)}) | "
          f"same first {pre} words of {len(w2)}")
    print("   new  :", " ".join(text.split()))
    print("   saved:", " ".join(str(saved[q]).split()))
res.append((f"input tokens = the pilot's on {same_tok}/{len(pick)} queries (same message as generation-0)", same_tok == len(pick)))
# criterion set before the run: greedy decoding, but 4-bit kernels and library versions can change a token
res.append((f"Gemma re-generation on {len(pick)} pilot queries: same outcome {same_out}/{len(pick)}, same cited products "
            f"{same_cit}/{len(pick)}, identical text {same_txt}/{len(pick)} (reported only)",
            len(pick) == 5 and same_out >= 4 and same_cit >= 4))
