"""Generate `fresh` AI mirrors of arXiv abstracts through OpenRouter (upstream's prompts and cleaning).

The model sees ONLY the paper's title, field and a target length, never the human abstract.
Reads OPENROUTER_KEY from .env (never printed). Hard budget guard on billed cost. Resumable.

  python scripts/generate_mirrors_or.py --trial 43 --budget 1.0      # 43 docs per model (301 total)
  python scripts/generate_mirrors_or.py --all --budget 12            # everything still missing
"""
import argparse, importlib.util, json, re, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, ".")
import httpx, numpy as np, pandas as pd
from dotenv import dotenv_values
from era_cutoff.texts import fetch_meta
from era_cutoff.pool import english_fraction

spec = importlib.util.spec_from_file_location("wb_gen", "upstream/02_generate_mirrors.py")
wb = importlib.util.module_from_spec(spec); sys.modules["wb_gen"] = wb; spec.loader.exec_module(wb)

# model -> (pinned endpoint tag, $/M in, $/M out, reasoning setting). Prices from the live listing (fallback only;
# the billed cost reported by OpenRouter is used when present).
ROSTER = {
    "qwen/qwen3.8-flash":               ("alibaba",             0.15,  0.47, {"effort": "none"}),
    "nvidia/nemotron-3.5-super-vl":     ("together",            0.15,  0.50, {"effort": "none"}),
    "z-ai/glm-5.3-flash":               ("z-ai/fp8",            0.15,  0.50, {"effort": "low"}),
    "minimax/minimax-m3.1-flash":       ("minimax",             0.075, 0.30, {"effort": "low"}),   # reasoning mandatory here
    "openai/gpt-oss-120b":              ("deepinfra/bf16",      0.037, 0.17, {"effort": "minimal"}),
    "thinkingmachines/inkling-2-small": ("primeintellect/fp4",  0.15,  0.50, {"effort": "low"}),    # reasoning mandatory here
    "deepseek/deepseek-v4.1-flash":     ("deepinfra/fp8",       0.14,  0.42, {"effort": "none"}),
}
MODELS = list(ROSTER)
MANDATORY_REASONING = {"minimax/minimax-m3.1-flash", "thinkingmachines/inkling-2-small"}  # reasoning tokens eat max_tokens
OUT, REJ = Path("data/mirrors/fresh.jsonl"), Path("data/mirrors/rejected.jsonl")


class Budget:
    def __init__(self, cap): self.cap, self.spent, self.lock = cap, 0.0, threading.Lock()
    def add(self, c):
        with self.lock: self.spent += c
    def exhausted(self):
        with self.lock: return self.spent >= self.cap


def needed_docs(splits="data/splits/assignments.parquet"):
    a = pd.read_parquet(splits)
    d = a[~a.role.isin(["calib", "old_test", "new_test"]) | a.recall].drop_duplicates("id")
    d = d.sort_values(["year", "id"]).reset_index(drop=True)
    d["model"] = [MODELS[i % len(MODELS)] for i in range(len(d))]   # round-robin: balanced within year and set
    return d


def call(client, model, prompt, max_tokens):
    tag, pin, pout, reasoning = ROSTER[model]
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.7, "usage": {"include": True}, "reasoning": {**reasoning, "exclude": True},
            "provider": {"order": [tag], "allow_fallbacks": False}}
    for attempt in range(5):
        try:
            r = client.post("/chat/completions", json=body)
        except (httpx.TimeoutException, httpx.TransportError):
            time.sleep(min(2 ** attempt, 30)); continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(2 ** attempt, 30)); continue
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        j = r.json()
        if "error" in j: raise RuntimeError(f"API error: {str(j['error'])[:200]}")
        u = j.get("usage") or {}
        pt, ct = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        cost = u.get("cost")
        cost = float(cost) if cost is not None else (pt * pin + ct * pout) / 1e6   # estimate only if not reported
        ch = j["choices"][0]
        return {"text": (ch["message"].get("content") or "").strip(), "pt": pt, "ct": ct, "cost": cost,
                "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
                "provider": j.get("provider"), "finish": ch.get("finish_reason"), "cost_reported": u.get("cost") is not None}
    raise RuntimeError("failed after retries")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--trial", type=int, help="documents per model")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--splits", default="data/splits/assignments.parquet")
    args = ap.parse_args()

    key = dotenv_values(".env")["OPENROUTER_KEY"].strip()
    docs = needed_docs(args.splits)
    done = set()
    for p in (OUT, REJ):
        if p.exists():
            done |= {r["source_id"] for r in map(json.loads, filter(str.strip, p.open())) if "reason" in r or p == OUT}   # API errors (no "reason") are retried
    docs = docs[~docs.id.isin(done)]
    if args.trial:
        rng = np.random.default_rng(args.seed)
        docs = pd.concat([g.sample(n=min(args.trial, len(g)), random_state=int(rng.integers(1e9))) for _, g in docs.groupby("model")])
    meta = fetch_meta("data/raw", docs.set_index("id")["year"])
    print(f"{len(docs)} mirrors to generate | budget ${args.budget:.2f} | already done/rejected: {len(done)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    budget, lock = Budget(args.budget), threading.Lock()
    stats = defaultdict(lambda: defaultdict(float))
    client = httpx.Client(base_url="https://openrouter.ai/api/v1", timeout=120,
                          headers={"Authorization": f"Bearer {key}", "X-Title": "era-cutoff-research"})

    def work(row):
        if budget.exhausted(): return "skipped"
        m = meta.loc[row.id]
        doc = {"id": row.id, "domain": "scientific", "n_words": int(row.n_words),
               "meta": {"title": re.sub(r"\s+", " ", m.title or "").strip(), "categories": (m.categories or "").strip()}}
        prompt, label = wb.build_mirror_prompt(None, doc, None)
        try:
            cap = 3000 if row.model in MANDATORY_REASONING else max(600, min(3500, int(row.n_words * 3.0)))
            res = call(client, row.model, prompt, cap)
        except Exception as e:
            with lock:
                stats[row.model]["err"] += 1
                with REJ.open("a") as f: f.write(json.dumps({"source_id": row.id, "model": row.model, "error": str(e)[:200]}) + "\n")
            return "err"
        budget.add(res["cost"])
        cleaned = wb.clean_mirror(res["text"])
        rec = {"source_id": row.id, "year": int(row.year), "model": row.model, "provider": res["provider"],
               "prompt_label": label, "human_words": int(row.n_words), "cost_usd": res["cost"],
               "prompt_tokens": res["pt"], "completion_tokens": res["ct"], "reasoning_tokens": res["reasoning_tokens"],
               "finish_reason": res["finish"], "cost_reported": res["cost_reported"]}
        with lock:
            s = stats[row.model]; s["n"] += 1; s["cost"] += res["cost"]; s["ct"] += res["ct"]; s["rt"] += res["reasoning_tokens"]
            if cleaned is not None and english_fraction(cleaned) < 0.08:
                cleaned, why = None, "non_english"
            else:
                why = "too_short"
            if cleaned is None or res["finish"] == "length":
                s["rej"] += 1
                with REJ.open("a") as f: f.write(json.dumps({**rec, "reason": why if cleaned is None else "truncated", "raw": res["text"][:300]}) + "\n")
                return "rej"
            with OUT.open("a") as f: f.write(json.dumps({**rec, "n_words": len(cleaned.split()), "text": cleaned}, ensure_ascii=False) + "\n")
            s["ok"] += 1
            return "ok"

    with ThreadPoolExecutor(args.workers) as ex:
        outcomes = [f.result() for f in as_completed([ex.submit(work, r) for r in docs.itertuples()])]
    print("outcomes:", {k: outcomes.count(k) for k in set(outcomes)}, f"| spent ${budget.spent:.4f}")
    print(f"{'model':36s} {'n':>4s} {'ok':>4s} {'rej':>4s} {'err':>4s} {'$/1k':>7s} {'out tok':>8s} {'reason tok':>10s}")
    for m in MODELS:
        s = stats[m]
        if s["n"] or s["err"]:
            print(f"{m:36s} {s['n']:4.0f} {s['ok']:4.0f} {s['rej']:4.0f} {s['err']:4.0f} {1000*s['cost']/max(s['n'],1):7.3f} {s['ct']/max(s['n'],1):8.0f} {s['rt']/max(s['n'],1):10.0f}")

if __name__ == "__main__":
    main()
