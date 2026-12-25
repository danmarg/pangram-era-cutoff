"""Peak memory / time at full training size (8,000 + 8,000 docs). Labels are meaningless filler: SIZE ONLY."""
import sys, time
sys.path.insert(0, ".")
import pandas as pd
from era_cutoff.detector import fit, peak_rss_gb
from era_cutoff.texts import fetch_texts
a = pd.read_parquet("data/splits/assignments.parquet")
ids = a[(a.replicate == 1) & (a.role == "train_A")].drop_duplicates("id")
fill = a[(a.replicate == 1) & (a.role == "train_B") & ~a.id.isin(ids.id)].drop_duplicates("id").head(8000)
dev = a[(a.replicate == 1) & (a.role == "dev_A")].drop_duplicates("id")
dev2 = a[(a.replicate == 1) & (a.role == "dev_B") & ~a.id.isin(dev.id)].drop_duplicates("id").head(len(dev))
allr = pd.concat([ids, fill, dev, dev2]).drop_duplicates("id").set_index("id")["year"]
txt = fetch_texts("data/raw", allr); print("texts", len(txt), f"rss {peak_rss_gb():.2f} GB")
cap = int(sys.argv[1])
t = time.time()
det = fit([txt[i] for i in ids.id], [txt[i] for i in fill.id], [txt[i] for i in dev.id], [txt[i] for i in dev2.id],
          mask_digits=True, C_grid=(1.0, 10.0), max_word_features=cap, max_char_features=cap)
print(f"caps={cap}: fit {time.time()-t:.0f}s, peak RSS {peak_rss_gb():.2f} GB, X dims {det.clf.coef_.shape[1]}")
