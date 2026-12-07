# tool-selection

Filter MCP/API tools before the tool list reaches the LLM, so the LLM only
sees a small, relevant subset of tool schemas. Fewer tokens, better tool
choice, no cloud round-trip for routing.

## The experiment

Rows are hardcoded project-wide: only queries whose candidate pool has
exactly **8 tools** (the dataset maximum — 1,132 such rows; smaller pools are
excluded everywhere, including the comparison). One seeded subset (default
500 queries, stratified). Two (or three) filters run on the same queries and
save their full ranked candidate list to `results/`.
`compare.py` then derives k per query from the ground truth — the number of
tools finally selected in the dataset (`answers`) — and checks whether the
filter's top-k is exactly the right set (exact set match):

```
subset (n=500, seed=42, 8-tool rows only)
   ├── bm25.py  -> results/bm25_kept.json   (BM25 ranking)
   ├── laya.py  -> results/laya_kept.json   (decision model ranking + raw scores)
   └── compare.py -> dynamic-k exact match per filter, head-to-head
```

There is no fixed top-k in the pipeline. k is always derived from the
ground truth at comparison time.

## Setup

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

> Python 3.14 note: verified working with `laya 0.5.12`. If a dependency
> wheel ever fails on 3.14, recreate the venv with `python3.13`.

## Dataset (gated — one-time)

1. Accept the terms at
   <https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k>
2. `cp .env.example .env` and set `HF_TOKEN=<your read token>` from
   <https://huggingface.co/settings/tokens>
3. `python scripts/download_xlam.py` (~306 MB → `data/xlam-60k/`)

Data facts (verified): 60,000 rows; 4 fields (`id`, `query`, `tools`,
`answers`); candidate pool 1–8 tools (avg 2.8); finally-selected 1–6 unique
tools (avg 1.4); zero rows where a selected tool is missing from the pool.

## Model (local, one-time)

`python scripts/download_model.py` — fetches `convaiinnovations/laya`
(~808 MB) into `models/laya/` (gitignored). Runs then load the checkpoint
from disk; `LAYA_MODEL=<repo-or-path>` overrides, and without a local copy
the Hub id is used. The upstream `laya` 0.5 runtime uses its default vegaml
engine: 73,728-token context, so whole tool pools fit in one call later.

## Run the experiment

```bash
python scripts/run_bm25.py          # fast, ~seconds
python scripts/run_laya.py          # upstream runtime, ~15-20 min for 500 queries
python scripts/compare.py           # dynamic-k exact match + head-to-head
```

Flags: `--n 2000`, `--seed 42`, `--model <path or repo id>`.

## Result file contract

Both filters write the same shape; `compare.py` joins on `id`:

```json
{"filter": "bm25", "n_queries": 500, "seed": 42,
 "picks": [{"id": "0", "ranking": ["tool_a", "tool_b", "..."]}]}
```

`laya_kept.json` additionally stores per-tool raw scores
(`{"tool", "p_true", "relevance"}`) so ranking rules and thresholds can be
tuned without re-running the model.

## Layout

- `src/toolselect/config.py` — paths, env, constants, model resolution
- `src/toolselect/data.py` — parse rows, stratified subset, tool text
- `src/toolselect/bm25.py` — FILTER 1: BM25 scoring + ranking file
- `src/toolselect/laya.py` — FILTER 2: upstream decision model, ONE call per
  query (all tools as a `choice` question, 73k context; probability per tool
  = the ranking)
- `scripts/download_xlam.py` — gated dataset download
- `scripts/download_model.py` — checkpoint download into `models/`
- `scripts/run_bm25.py` / `run_laya.py` — thin CLIs
- `scripts/compare.py` — join on id, dynamic-k exact match, head-to-head

## Known gaps / next steps

- survey of how practitioners use decision-model question types for tool
  filtering: `docs/README-survey.md`

- pools are small here (max 8 candidates); the interesting version of the
  problem is real MCP tool sets (stage 2: MCPAgentBench, 141 servers)
- two-stage filter: BM25 shortlist -> laya rerank
- threshold tuning on the saved raw scores
