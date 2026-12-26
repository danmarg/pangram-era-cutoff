"""Download the arXiv abstracts (needed to rebuild the pool and splits) and, optionally, upstream's published data.
    python scripts/download_data.py            # open-index/open-arxiv 2000-2021 -> data/raw (about 0.9 GB)
    python scripts/download_data.py --upstream # also brecht18/wizard-boxer-data -> data/wb (about 0.6 GB; only used by
                                               # scripts/verify_mirrors.py and scripts/smoke_test.py, not by the results)"""
import sys
from huggingface_hub import snapshot_download

snapshot_download("open-index/open-arxiv", repo_type="dataset", allow_patterns=[f"data/{y}/*.parquet" for y in range(2000, 2022)],
                  local_dir="data/raw", max_workers=4)
if "--upstream" in sys.argv:
    snapshot_download("brecht18/wizard-boxer-data", repo_type="dataset", allow_patterns=["splits_v2/*", "mirrors_v2/*", "*.md", "manifest.json"],
                      local_dir="data/wb", max_workers=4)
