#!/usr/bin/env python3
"""Run the Laya decision-model filter on the subset and save its picks.

The first run downloads the checkpoint (~843 MB) and loads it into memory;
later runs are fully local. Scoring is ~13 ms per (query, tool) pair.

Usage:
    python scripts/run_laya.py               # 500 queries, top-5
    python scripts/run_laya.py --n 20        # quick smoke test
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from toolselect import config  # noqa: E402
from toolselect import laya  # noqa: E402
from toolselect.data import load_examples, make_subset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=config.SUBSET_SIZE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--min-pool", type=int, default=0,
                        help="only rows with >= N candidate tools (0 = all). "
                             "Note: the dataset max is 8.")
    parser.add_argument("--model", type=str, default=None,
                        help="checkpoint path or Hub id (default: models/laya if "
                             "downloaded, else convaiinnovations/laya)")
    args = parser.parse_args()

    print("Loading dataset ...")
    subset = make_subset(load_examples(), n=args.n, seed=args.seed,
                         min_pool=args.min_pool)
    print(f"  subset: {len(subset)} queries (seed={args.seed}, min_pool={args.min_pool})")
    print("Loading decision model (first run downloads ~808 MB if not in models/) ...")

    t0 = time.time()
    picks = laya.run(subset, model_id=args.model)
    out = laya.save(picks, seed=args.seed)
    print(f"scored {len(picks)} queries in {time.time() - t0:.1f}s")
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
