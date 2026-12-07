#!/usr/bin/env python3
"""Run the clef-flash filter (needs llama-server running; see start_clef_server.sh).

Usage:
    python scripts/run_clef.py               # 500 queries
    python scripts/run_clef.py --n 10        # smoke test
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from toolselect import config  # noqa: E402
from toolselect import clef  # noqa: E402
from toolselect.data import load_examples, make_subset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=config.SUBSET_SIZE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--url", type=str, default=config.CLEF_URL)
    args = parser.parse_args()

    subset = make_subset(load_examples(), n=args.n, seed=args.seed)
    print(f"  subset: {len(subset)} queries, 8-tool rows only (seed={args.seed}, url={args.url})")

    t0 = time.time()
    picks = clef.run(subset, url=args.url)
    out = clef.save(picks, seed=args.seed)
    print(f"scored {len(picks)} queries in {time.time() - t0:.1f}s")
    print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
