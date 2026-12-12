# Step 9, diagnosis of part (b) (CPU, no model): the regenerated answers have more input tokens than
# the pilot (+46 to +286). Counts the input tokens of the 20 pilot queries with the package's
# message and with variants of the product card, and compares them with the pilot's `tokens_in`.
# Run after part_a.py, from checks/step_09.ipynb (`%run -i`); needs HF_TOKEN (Gemma's processor is gated).
import hashlib
import transformers
from transformers import AutoProcessor
from ragmm.catalog import catalog_from_config
from ragmm.generation import prompt as gpr

cat = catalog_from_config(cfg)
proc = AutoProcessor.from_pretrained(GEN["generators"]["gemma-12b"]["model"])
tmpl = proc.chat_template if isinstance(proc.chat_template, str) else json.dumps(proc.chat_template)
print("transformers", transformers.__version__, "| chat template sha12", hashlib.sha256(tmpl.encode()).hexdigest()[:12])
n_tok = lambda content: proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                                  tokenize=True, return_dict=True, return_tensors="pt")["input_ids"].shape[-1]
t_len = lambda s: len(proc.tokenizer(s, add_special_tokens=False)["input_ids"])
saved_in = dict(zip(G["query_id"], G["tokens_in"]))

# one query: the rendered text around the first product and the tokens of each part
q0 = G["query_id"].iloc[0]
c0 = gpr.build_content(gen_instr, cat, CTX[q0], qtext[q0])
txt = proc.apply_chat_template([{"role": "user", "content": c0}], add_generation_prompt=True, tokenize=False)
i = txt.find("[P1]")
print(f"\n{q0}: rendered text around [P1] (repr):\n", repr(txt[max(0, i - 40): i + 700]))
print("rendered end (repr):", repr(txt[-160:]))
p0 = gpr.product_of(cat, CTX[q0][0])
print("tokens of the card of P1 by field:", {l.split(":")[0]: t_len(l) for l in gpr.product_card(cat, p0).split("\n")})
n_img = n_tok([{"type": "image", "image": gpr.load_img(cat, p0)}]) - n_tok([{"type": "text", "text": ""}])
print("tokens of one image (with its markers):", n_img)

# card variants: which one gives the pilot's counts?
def card_variant(drop=(), w_desc=gpr.W_DESC, w_feat=gpr.W_FEAT, w_det=gpr.W_DET):
    from ragmm.channels import as_text, clean_text, details_text
    def card(catalog, p):
        fields = [("Title", " ".join(as_text(catalog.get(p, "title")).split())),
                  ("Category", " > ".join((catalog.get(p, "categories") or [])[1:])),
                  ("Description", gpr.first_words(clean_text(catalog.get(p, "description")), w_desc)),
                  ("Features", gpr.first_words(clean_text(catalog.get(p, "features")), w_feat)),
                  ("Details", gpr.first_words(details_text(catalog.get(p, "details")), w_det))]
        return "\n".join(f"{k}: {v}" for k, v in fields if v.strip() and k not in drop)
    return card

VARIANTS = {"package (gen_lib)": {}, "no Details": dict(drop=("Details",)), "no Features": dict(drop=("Features",)),
            "no Category": dict(drop=("Category",)), "desc 200 words": dict(w_desc=200), "desc 150 words": dict(w_desc=150),
            "desc 100 words": dict(w_desc=100), "features 50 words": dict(w_feat=50), "details 30 words": dict(w_det=30)}
orig_card = gpr.product_card
rows = []
try:
    for name, kw in VARIANTS.items():
        gpr.product_card = card_variant(**kw)
        for q in G["query_id"]:
            rows.append({"variant": name, "query_id": q, "diff": n_tok(gpr.build_content(gen_instr, cat, CTX[q], qtext[q])) - saved_in[q]})
finally:
    gpr.product_card = orig_card
V = pd.DataFrame(rows)
print("\ninput tokens minus the pilot's, 20 queries:")
print(V.groupby("variant", sort=False)["diff"].agg(equal=lambda d: int((d == 0).sum()), mean="mean", min="min", max="max").to_string())
print("\npackage, per query:", dict(zip(V[V.variant == "package (gen_lib)"]["query_id"], V[V.variant == "package (gen_lib)"]["diff"])))
