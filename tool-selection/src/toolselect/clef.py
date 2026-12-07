"""FILTER 3 — clef-flash (Cloudflare 9B, GGUF via llama-server).

One HTTP call per query: all candidate tools go in as one `choice` question,
the server returns a probability per tool. Same contract as laya.py:
ranking + raw probabilities saved to results/clef_kept.json.

Requires a running llama-server exposing POST /v1/systemone:
    scripts/start_clef_server.sh
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config
from .data import Example, tool_text


def _post(url: str, payload: dict, retries: int = 3) -> dict:
    """POST with retries. On HTTP errors, include the server's own message."""
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:200]
            last = RuntimeError(f"HTTP {exc.code}: {body}")
        except Exception as exc:
            last = exc
        if attempt < retries:
            time.sleep(1.0 * attempt)  # brief backoff before retrying
    raise last  # type: ignore[misc]


def _probabilities(answer) -> dict:
    if isinstance(answer, dict):
        for key in ("probabilities", "options", "scores"):
            v = answer.get(key)
            if isinstance(v, dict):
                return {str(k): float(x) for k, x in v.items()
                        if isinstance(x, (int, float))}
    return {}


def picks_for_query(ex: Example, url: str) -> dict:
    payload = {
        "model": "clef-flash",
        "state": ex.query,
        "questions": {
            "tool": {
                "type": "choice",
                "instructions": (
                    "Which single tool, from the listed options, should a "
                    "capable assistant call first to answer the request?"
                ),
                "criteria": {t.get("name", "?"): tool_text(t, 600) for t in ex.tools},
            },
        },
    }
    probs: dict = {}
    try:
        result = _post(url, payload)
        probs = _probabilities((result.get("answers") or {}).get("tool"))
    except Exception as exc:  # never let one bad row kill the run
        print(f"  clef error on id={ex.id}: {exc}", flush=True)

    scores = [{"tool": t.get("name", "?"), "p": probs.get(t.get("name", "?"), 0.0)}
              for t in ex.tools]
    ranking = [s[1]["tool"] for s in
               sorted(enumerate(scores), key=lambda x: (-x[1]["p"], x[0]))]
    return {"id": ex.id, "ranking": ranking, "scores": scores}


def run(subset: list[Example], url: str = config.CLEF_URL) -> list[dict]:
    picks = []
    total = len(subset)
    for i, ex in enumerate(subset, 1):
        picks.append(picks_for_query(ex, url))
        if i % 50 == 0 or i == total:
            print(f"  clef: {i}/{total} queries scored", flush=True)
    return picks


def save(picks: list[dict], seed: int,
         path: Path = config.RESULTS_DIR / "clef_kept.json") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"filter": "clef", "n_queries": len(picks), "seed": seed, "picks": picks}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    from toolselect.data import load_examples, make_subset

    subset = make_subset(load_examples())
    out = save(run(subset), seed=config.SEED)
    print(f"saved -> {out}")
    sys.exit(0)
