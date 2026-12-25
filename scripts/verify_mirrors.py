"""Step 2: how many existing upstream mirrors cover arXiv abstracts 2010-2021, and do they match our arXiv rows?"""
import glob, hashlib, json
import pandas as pd, pyarrow.parquet as pq

W = "data/wb/"
hum = []
for s in ["train", "dev", "golden", "mining"]:
    d = pq.read_table(f"{W}splits_v2/{s}.parquet", columns=["id", "domain", "text_sha256_16", "meta_json"],
                      filters=[("domain", "=", "scientific")]).to_pandas()
    d["split"] = s
    hum.append(d)
hum = pd.concat(hum, ignore_index=True)
hum["year"] = hum.meta_json.map(lambda s: json.loads(s).get("year"))
hum["field"] = hum.meta_json.map(lambda s: json.loads(s).get("field"))
print("scientific humans:", len(hum), "| duplicate ids:", hum.id.duplicated().sum())

mir = pd.concat([pq.read_table(f, columns=["source_id", "domain", "mode", "model", "soft_label"]).to_pandas()
                 for f in sorted(glob.glob(W + "mirrors_v2/*.parquet"))], ignore_index=True)
mir = mir[mir.domain == "scientific"].merge(hum[["id", "year", "split"]], left_on="source_id", right_on="id", how="left")
print("scientific mirrors:", len(mir), "| unmatched to a human doc:", mir.year.isna().sum())
print("\nhuman docs by year (2010-2021) and split:")
print(hum[hum.year.between(2010, 2021)].pivot_table(index="year", columns="split", values="id", aggfunc="count", fill_value=0).to_string())
m = mir[mir.year.between(2010, 2021)]
print("\nmirrors by year x mode (2010-2021):")
print(m.pivot_table(index="year", columns="mode", values="source_id", aggfunc="count", fill_value=0).assign(total=lambda x: x.sum(axis=1)).to_string())
print("\nunique source docs with >=1 mirror, by year:", m.groupby("year").source_id.nunique().to_dict())
print("generator models:", m.model.value_counts().to_dict())

# Do upstream human abstracts exist in our arXiv pull? Hash = upstream dedup_hash (lowercase, whitespace-normalised, sha256[:16]).
def h(t): return hashlib.sha256(" ".join(t.lower().split()).encode()).hexdigest()[:16]
ours = {}
for f in sorted(glob.glob("data/raw/data/20*/*.parquet")):
    y = int(f.split("/")[-2])
    if y < 2010: continue
    for a in pq.read_table(f, columns=["abstract"]).column("abstract").to_pylist():
        ours[h(a or "")] = y
sub = hum[hum.year.between(2010, 2021)]
hit = sub.text_sha256_16.isin(ours)
print(f"\nupstream 2010-2021 human abstracts whose hash is found in our arXiv pull: {hit.mean():.3f} ({hit.sum()}/{len(sub)})")
agree = (sub[hit].text_sha256_16.map(ours) == sub[hit].year).mean()
print(f"  of those, upstream year == our shard year: {agree:.3f}")
