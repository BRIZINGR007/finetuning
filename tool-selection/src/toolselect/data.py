"""Loading and subsetting the xLAM dataset (shared IO for both filters)."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass
class Example:
    """One xLAM row: a query, its candidate tools, and which were finally used."""

    id: str
    query: str
    tools: list[dict]  # candidate tool schemas (JSON objects)
    used: set[str]  # names of tools finally selected (ground truth)

    @property
    def tool_names(self) -> list[str]:
        return [t.get("name", "?") for t in self.tools]


def tool_text(tool: dict, max_chars: int = 600) -> str:
    """Compact textual form of a tool schema for scoring.

    The decision model has a 512-token context, so we keep name, description
    and parameter names only — not the full JSON schema.
    """
    name = tool.get("name", "")
    desc = tool.get("description", "")
    props = (tool.get("parameters") or {}).get("properties") or {}
    param_names = ", ".join(props.keys()) if props else ""
    text = f"{name}: {desc}"
    if param_names:
        text += f" (parameters: {param_names})"
    return text[:max_chars]


def load_examples(path: Path = config.XLAM_FILE) -> list[Example]:
    """Parse the raw xLAM JSON file into Example objects."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset first:\n"
            "  python scripts/download_xlam.py"
        )
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)

    examples = []
    for row in rows:
        used: set[str] = set()
        try:
            answers = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
            used = {a["name"] for a in answers if isinstance(a, dict) and "name" in a}
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
        examples.append(
            Example(
                id=str(row.get("id", "")),
                query=row["query"],
                tools=json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"],
                used=used,
            )
        )
    return examples


def make_subset(examples: list[Example], n: int = config.SUBSET_SIZE,
                seed: int = config.SEED,
                min_pool: int = config.MIN_POOL) -> list[Example]:
    """Deterministic subset, stratified by how many tools the query finally used.

    Buckets: 1 used tool, 2, 3+. Same seed gives the same subset every run,
    so both filters and any later rerun work on identical queries.

    min_pool (default config.MIN_POOL = 8, hardcoded project-wide): keep only
    rows whose candidate pool has this many tools. 0 keeps all rows.
    """
    if min_pool > 0:
        examples = [ex for ex in examples if len(ex.tools) >= min_pool]
        if len(examples) < n:
            print(f"warning: only {len(examples)} rows have >= {min_pool} candidate "
                  f"tools; evaluating all of them")
    rng = random.Random(seed)
    buckets: dict[str, list[Example]] = {"1": [], "2": [], "3+": []}
    for ex in examples:
        key = "1" if len(ex.used) <= 1 else "2" if len(ex.used) == 2 else "3+"
        buckets[key].append(ex)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    keys = list(buckets)
    subset: list[Example] = []
    i = 0
    while len(subset) < n and any(buckets[k] for k in keys):
        key = keys[i % len(keys)]
        if buckets[key]:
            subset.append(buckets[key].pop())
        i += 1
    return subset
