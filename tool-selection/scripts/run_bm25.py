#!/usr/bin/env python3
"""Run the BM25 filter on the subset and save its picks.

Usage:
    python scripts/run_bm25.py               # 500 queries, top-5
    python scripts/run_bm25.py --n 200 --k 5 --seed 42
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from toolselect import config  # noqa: E402
from toolselect import bm25  # noqa: E402
from toolselect.data import load_examples, make_subset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=config.SUBSET_SIZE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--min-pool", type=int, default=0,
                        help="only rows with >= N candidate tools (0 = all). "
                             "Note: the dataset max is 8.")
    args = parser.parse_args()

    print("Loading dataset ...")
    subset = make_subset(load_examples(), n=args.n, seed=args.seed,
                         min_pool=args.min_pool)
    print(f"  subset: {len(subset)} queries (seed={args.seed}, min_pool={args.min_pool})")

    picks = bm25.run(subset)
    out = bm25.save(picks, seed=args.seed)
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
