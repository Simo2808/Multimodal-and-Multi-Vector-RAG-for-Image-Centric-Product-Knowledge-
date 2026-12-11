"""Write the synthetic catalog used by the tests (same schema as dataset_fashion_v3.jsonl).

Run from the repository root: python tests/fixtures/make_catalog.py
Every product is invented; each one covers a case of the record rules.
"""
import json
import random
from pathlib import Path

rng = random.Random(0)
WORDS = ("soft cotton blend fabric with a relaxed fit ribbed cuffs and a classic crew neck "
         "machine washable lightweight breathable stretch durable everyday casual").split()


def words(n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def product(i, **kw):
    p = {
        "parent_asin": f"SYN{i:04d}",
        "title": f"Synthetic product {i}",
        "description": [words(30)],
        "features": [words(8), words(6)],
        "details": {"Material": "Cotton", "Brand": "Acme"},
        "main_category": "AMAZON FASHION",
        "categories": ["Clothing, Shoes & Jewelry", "Women", "Clothing", "Tops"],
        "price": 19.99,
        "images": [f"https://example.invalid/SYN{i:04d}_MAIN.jpg"],
        "group": "top_maglieria",
        "audience": "women",
        "image_path": f"images_v3/SYN{i:04d}.jpg",
    }
    p.update(kw)
    return p


CASES = [
    product(0),                                                         # ordinary product
    product(1, description=["<p>Soft <b>cotton</b> top</p>", "<p>Soft <b>cotton</b> top</p>",
                            "Machine   washable\nand light"]),          # HTML, exact duplicate, spaces
    product(2, description=["Nice shirt"]),                             # description under 5 words
    product(3, description=[], features=[], details={}),                # empty text channels
    product(4, features=[words(350)]),                                  # features over 300 words: 3 blocks kept
    product(5, description=[words(250)]),                               # description in 3 blocks
    product(6, details={"Size": "", "Color": "Navy", "Care": words(140)}),  # empty value, details over 100 words
    product(7, title=""),                                               # empty title: kept as a record
    product(8, categories=["Clothing, Shoes & Jewelry"]),               # root only: no category record
    product(9, title="  Two \n spaced   words  "),                      # title whitespace
    product(10, description="A plain string description with enough words"),  # string instead of list
    product(11, features=[words(100)], description=[words(100)]),      # exactly 100 words: one block
    product(12, details={"Weight": 0.5, "Pack": 2}),                   # non-string values
]

if __name__ == "__main__":
    out = Path(__file__).with_name("catalog.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for p in CASES:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(len(CASES), "products ->", out)
