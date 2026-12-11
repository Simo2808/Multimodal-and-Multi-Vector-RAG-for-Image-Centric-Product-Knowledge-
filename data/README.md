# Data

No data is committed to this repository: the catalog comes from a third-party dataset
(Amazon Reviews 2023, *Clothing, Shoes and Jewelry* metadata), and its images are not
redistributed. Place the files below in `data/` (or point the configuration to them).
The code checks each file against its sha256 before using it.

## Catalog

| File | Content | sha256 |
|---|---|---|
| `dataset_fashion_v3.jsonl` | 2483 products (built by `experiments/00_dataset/dataset_v2.ipynb`) | `f7a9a900cad76ae22ce1a36de31a5bdbf0122b467288c33a3551c8297ed08446` |
| `images_v3/` | main photo of each product, named as `image_path` | – |

## Query sets

| File | Content | sha256 |
|---|---|---|
| `queries_v2.csv` | 233 generated queries with seed product | `3e006d1df47bbd515c4ef3e6e64fd616b3d754ecc1fc75c949176766346dfcf5` |
| `queries_generiche.csv` | 300 generic queries, no labels | `941ec5ff7e341fc70bff3646108e0a49b9c5c9cd293199887db6eb8d8a2eac26` |
| `testA_articolo_noto.csv` | set A, known-item queries | `f5f1bf7fecc81e6d41724d0220d836a54c8dc63e34e5605f31425fbbd8d0b820` |
| `testA_esplorative.csv` | set A, exploratory queries | `a6ee80a3a0a1037238fff090d85d208e8cf17aca43783a696c32e46314eb4e63` |
| `testC_query.csv` | set C, 400 queries | `e82f010201a05b09d3b728448c00bbeffce57fdf73043baf610497ec0a163fed` |
| `testV_query.csv` | test V, 400 photo-only queries | `cb5f642258c8fbfb4488e763ea05c0c919333677cd9815aec1ee18b309b51d46` |
| `testM_query.csv` | test M, 226 photo + text queries | `9cefc4935750504cc40757b5e9e0bc58c1e983637dc9a8d82c5fdcbdf5c349b2` |
| `bgM_query.csv` | 495 photo + text background queries (test M background) | `f2687b5a447145996a8feb4b6715232c534849c4f457a0bac6919f191f977d2b` |
| `query_fuori_catalogo.csv` | 50 out-of-catalog queries | `bed482674bcc12149007094760c286547411f518edced3ee0e5ebc2dbf85db65` |
