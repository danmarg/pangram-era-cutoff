"""Train one neural detector (E = human text 2010-17, L = 2014-21; pilot's A and B document sets) and score the test sets.
    python scripts/train_neural.py --arm E --rep 1 --mask on --out runs/E1_on [--backbone ...] [--tiny] [--max-pairs N]
Resumable: rerun the same command and it continues from runs/<name>/ckpt.pt. Scores (raw logits) go to <out>/scores.parquet."""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel
from era_cutoff.detector import normalize
from era_cutoff.neural import TrainConfig, build_model, score, train
from era_cutoff.texts import fetch_texts

ap = argparse.ArgumentParser()
ap.add_argument("--arm", choices=["E", "L"], required=True); ap.add_argument("--rep", type=int, choices=[1, 2, 3], required=True)
ap.add_argument("--mask", choices=["on", "off"], required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--backbone", default="answerdotai/ModernBERT-base"); ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--max-pairs", type=int, default=None, help="smoke tests only"); ap.add_argument("--max-test", type=int, default=None, help="smoke tests only")
ap.add_argument("--tiny", action="store_true", help="tiny random encoder (CPU smoke test; uses the real tokenizer)")
ap.add_argument("--splits-years", default="data/splits_years20k/assignments.parquet"); ap.add_argument("--device", default="auto")
ap.add_argument("--texts-file", default="data/texts_bundle.parquet", help="id,text parquet from export_gpu_bundle.py; used if it exists, else data/raw")
args = ap.parse_args()
seed = args.seed if args.seed is not None else 100 * args.rep + (0 if args.arm == "E" else 1)     # recorded in run.json
cfg = TrainConfig(backbone=args.backbone, seed=seed, epochs=args.epochs, batch_size=args.batch_size, device=args.device)
MASK = args.mask == "on"

a = pd.read_parquet("data/splits/assignments.parquet"); y = pd.read_parquet(args.splits_years)
mirrors = {}
for l in open("data/mirrors/fresh.jsonl"):
    r = json.loads(l); mirrors[r["source_id"]] = r["text"]
if Path(args.texts_file).exists():
    tb = pd.read_parquet(args.texts_file); texts = dict(zip(tb["id"], tb["text"]))
else:
    texts = fetch_texts("data/raw", pd.concat([a[["id", "year"]], y[["id", "year"]]]).drop_duplicates("id").set_index("id")["year"])
role = "A" if args.arm == "E" else "B"
ids = lambda r, rep: a[(a.role == r) & (a.replicate == rep)].sort_values("id").id.tolist()


def pairs(r, rep, cap=None):
    k = [i for i in ids(r, rep) if i in mirrors][:cap]
    return normalize([texts[i] for i in k] + [mirrors[i] for i in k], MASK), [0] * len(k) + [1] * len(k)


tr_x, tr_y = pairs(f"train_{role}", args.rep, args.max_pairs)
dv_x, dv_y = pairs(f"dev_{role}", args.rep, args.max_pairs)
tok = AutoTokenizer.from_pretrained(args.backbone)
enc = None
if args.tiny:
    import torch; torch.manual_seed(0)
    enc = ModernBertModel(ModernBertConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                                           intermediate_size=128, pad_token_id=tok.pad_token_id))
model = build_model(cfg, enc)
args.out.mkdir(parents=True, exist_ok=True)
json.dump({**vars(args), "out": str(args.out), "seed": seed, "train_pairs": len(tr_y) // 2}, open(args.out / "run.json", "w"), indent=1, default=str)
t0 = time.time()
train(model, tok, tr_x, tr_y, cfg, args.out)
print(f"trained in {time.time()-t0:.0f}s", flush=True)

SETS = {"calib": ids("calib", 0), "old_test": ids("old_test", 0), **{str(v): y[y.year == v].sort_values("id").id.tolist() for v in sorted(y.year.unique())}}
rows = []
dev_s = score(model, tok, dv_x, cfg)
print(f"dev AUC {roc_auc_score(dv_y, dev_s):.4f}", flush=True)
for k, v in SETS.items():
    v = v[:args.max_test]
    s = score(model, tok, normalize([texts[i] for i in v], MASK), cfg)
    rows.append(pd.DataFrame({"model": f"{args.arm}{args.rep}", "set": k, "id": v, "score": s}))
    print(f"scored {k}: n={len(v)} mean logit {s.mean():+.3f} ({time.time()-t0:.0f}s)", flush=True)
pd.concat(rows).to_parquet(args.out / "scores.parquet")
(args.out / "DONE").write_text("ok")
