"""Pack everything the neural runs need into one small directory (default data/gpu_bundle) to copy to the GPU machine:
abstract texts (id,text), the mirrors for training/dev pairs, both assignment files. Same relative paths as the repo."""
import json, shutil, sys
from pathlib import Path
sys.path.insert(0, ".")
import pandas as pd
from era_cutoff.texts import fetch_texts

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/gpu_bundle")
a = pd.read_parquet("data/splits/assignments.parquet"); y = pd.read_parquet("data/splits_years20k/assignments.parquet")
a = a[a.role.isin(["train_A", "train_B", "dev_A", "dev_B", "calib", "old_test"])]
both = pd.concat([a[["id", "year"]], y[["id", "year"]]]).drop_duplicates("id")
texts = fetch_texts("data/raw", both.set_index("id")["year"])
(out / "data/splits").mkdir(parents=True, exist_ok=True); (out / "data/splits_years20k").mkdir(parents=True, exist_ok=True)
(out / "data/mirrors").mkdir(parents=True, exist_ok=True)
pd.DataFrame({"id": list(texts), "text": list(texts.values())}).to_parquet(out / "data/texts_bundle.parquet")
a.to_parquet(out / "data/splits/assignments.parquet"); y.to_parquet(out / "data/splits_years20k/assignments.parquet")
need = set(a[a.role.str.startswith(("train", "dev"))].id)
n = 0
with open(out / "data/mirrors/fresh.jsonl", "w") as f:
    for l in open("data/mirrors/fresh.jsonl"):
        r = json.loads(l)
        if r["source_id"] in need: f.write(json.dumps({"source_id": r["source_id"], "text": r["text"]}) + "\n"); n += 1
print(f"texts: {len(texts)}  mirrors: {n}")
