import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from laya import Agent

from . import config
from .data import Example, tool_text

os.environ.setdefault("USE_TF", "0")


def _choice_probabilities(answer) -> dict[str, float]:
    """Extract {option: probability} from a choice answer (defensive)."""
    if isinstance(answer, dict):
        probs = answer.get("probabilities")
        if isinstance(probs, dict):
            return {str(k): float(v) for k, v in probs.items() if isinstance(v, (int, float))}
        for key in ("distribution", "scores", "options"):
            if isinstance(answer.get(key), dict):
                return {
                    str(k): float(v) for k, v in answer[key].items() if isinstance(v, (int, float))
                }
        choice = answer.get("choice", answer.get("value"))
        if choice is not None:
            return {str(choice): float(answer.get("confidence", 1.0))}
    return {}


class LayaScorer:
    def __init__(self, model_id: str | None = None) -> None:
        self.model_id = model_id or config.laya_model_path()
        self._agent: Agent = None

    def _load(self) -> Agent:
        if self._agent is None:
            import laya

            self._agent = laya.load(self.model_id)
        return self._agent

    def _question(self, ex: Example) -> dict:
        """One choice question: every candidate tool is a scored option."""
        criteria = {}
        for tool in ex.tools:
            name = tool.get("name", "?")
            criteria[name] = tool_text(tool, max_chars=600)
        return {
            "tool": {
                "type": "choice",
                "instructions": (
                    "The user request is given. Which single tool, from the "
                    "listed options, should a capable assistant call first to "
                    "answer it?"
                ),
                "criteria": criteria,
            },
        }

    def picks_for_query(self, ex: Example) -> dict:
        """One record for one query: full ranking + raw probabilities kept."""
        agent: Agent = self._load()
        state = f"User request:\n{ex.query}"
        questions = self._question(ex)
        try:
            result = agent.predict(state, questions)
            probs = _choice_probabilities(result["answers"]["tool"])
        except Exception as exc:  # never let one bad row kill the run
            print(f"  laya error on id={ex.id}: {exc}", flush=True)
            probs = {}

        # Map back to candidate order; candidates missing from the answer
        # (truncation, schema drift) get probability 0.
        scores = [
            {"tool": t.get("name", "?"), "p": probs.get(t.get("name", "?"), 0.0)} for t in ex.tools
        ]
        ranking = [
            s[1]["tool"] for s in sorted(enumerate(scores), key=lambda x: (-x[1]["p"], x[0]))
        ]
        return {"id": ex.id, "ranking": ranking, "scores": scores}


def run(subset: list[Example], model_id: str | None = None) -> list[dict]:
    """Produce one record per query (ranking + raw probabilities)."""
    scorer = LayaScorer(model_id)
    picks = []
    total = len(subset)
    for i, ex in enumerate(subset, 1):
        picks.append(scorer.picks_for_query(ex))
        if i % 50 == 0 or i == total:
            print(f"  laya: {i}/{total} queries scored", flush=True)
    return picks


def save(picks: list[dict], seed: int, path: Path = config.RESULTS_DIR / "laya_kept.json") -> Path:
    """Write the result file; raw probabilities are kept for tuning later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "filter": "laya",
        "n_queries": len(picks),
        "seed": seed,
        "picks": picks,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    from toolselect.data import load_examples, make_subset

    subset = make_subset(load_examples())
    picks = run(subset)
    out = save(picks, seed=config.SEED)
    print(f"saved {len(picks)} laya ranking records -> {out}")
    sys.exit(0)
