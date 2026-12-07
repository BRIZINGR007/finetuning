#!/usr/bin/env python3
"""Download Salesforce/xlam-function-calling-60k (gated, ~306 MB) and summarize it.

The HF token is read from the HF_TOKEN environment variable or from .env
in the project root (see .env.example). You must accept the dataset terms
once in your browser before this works:
https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k

Usage:
    python scripts/download_xlam.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from toolselect import config  # noqa: E402

REPO_ID = "Salesforce/xlam-function-calling-60k"
DATASET_FILE = "xlam_function_calling_60k.json"


def main() -> int:
    config.load_env()
    token = config.hf_token()
    if not token:
        print("error: no HF token found.")
        print("  1. Accept the terms at https://huggingface.co/datasets/" + REPO_ID)
        print("  2. Copy .env.example to .env and set HF_TOKEN=<your token>")
        return 1

    try:
        from huggingface_hub import hf_hub_download, whoami
    except ImportError:
        print("error: huggingface_hub is not installed. Run:")
        print("  pip install -r requirements.txt")
        return 1

    try:
        user = whoami(token=token)
        print(f"Authenticated as: {user.get('name', '<unknown>')}")
    except Exception as exc:
        print(f"error: token rejected: {exc}")
        return 1

    target = config.XLAM_DIR
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {REPO_ID} (~306 MB) -> {target}")
    path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=DATASET_FILE,
        local_dir=str(target),
        token=token,
    )
    print(f"Downloaded: {path}")

    print("Building summary ...")
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    n = len(rows)
    candidates = [json.loads(r["tools"]) for r in rows]
    used = [json.loads(r["answers"]) for r in rows]
    n_candidates = sum(len(c) for c in candidates)
    n_used = sum(len(u) for u in used)

    print("\n=== xlam-function-calling-60k summary ===")
    print(f"rows:                    {n:,}")
    print(f"candidate tools/query:   min={min(len(c) for c in candidates)}, "
          f"max={max(len(c) for c in candidates)}, avg={n_candidates / n:.1f}")
    print(f"tools actually used:     min={min(len(u) for u in used)}, "
          f"max={max(len(u) for u in used)}, avg={n_used / n:.1f}")
    print(f"(query, tool) pairs:     {n_candidates:,}  "
          f"positives={n_used:,}  negatives={n_candidates - n_used:,}")

    sample = rows[0]
    print("\n--- sample row ---")
    print(f"id:      {sample['id']}")
    print(f"query:   {sample['query'][:160]}")
    names = [t.get("name", "?") for t in json.loads(sample["tools"])]
    print(f"tools ({len(names)}): {', '.join(names[:6])} ...")
    print(f"answers: {sample['answers'][:160]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
