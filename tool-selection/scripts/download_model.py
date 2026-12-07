#!/usr/bin/env python3
"""Download the decision-model checkpoint into models/ so runs stay offline.

Default: convaiinnovations/laya (~808 MB) into models/laya.
Override the repo or target with --repo / --target.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --repo convaiinnovations/laya-typed-decisions --target laya-td
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from toolselect import config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=str, default=config.LAYA_HUB_ID)
    parser.add_argument("--target", type=str, default=config.LAYA_LOCAL_DIRNAME,
                        help="subdirectory name under models/ (default: %(default)s)")
    args = parser.parse_args()

    config.load_env()
    token = config.hf_token()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("error: huggingface_hub is not installed. Run:")
        print("  pip install -r requirements.txt")
        return 1

    target = config.MODELS_DIR / args.target
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo} -> {target}")
    path = snapshot_download(
        repo_id=args.repo,
        local_dir=str(target),
        token=token,           # None is fine for public repos
    )
    print(f"Downloaded to: {path}")

    # Sanity check: the files the runtime needs must exist.
    required = ["config.json"]
    missing = [f for f in required if not (target / f).exists()]
    if missing:
        print(f"warning: expected files missing: {missing}")
        return 1
    print("OK — runs will now load this checkpoint locally "
          "(see toolselect.config.laya_model_path)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
