# Decision models for tool selection — survey notes

What five practitioner articles actually do when they use a decision model
to filter tools before the LLM call. Sources analyzed: AWS Builder Center
(Fuentes, Oct 2026), kachar.dev (Jev benchmark, Sep 2026), Arize (Decisions
API tracing, Oct 2026), prompt2bot (agent harness, Sep 2026), Baize (Go
runtime, Oct 2026).

## Verdict table

| Article | Primary type | Secondary | What they ask the model |
|---|---|---|---|
| AWS | `choice` | `choice` (model routing) | one pick from the tool list |
| kachar.dev / Jev | `choice` | `noul` per finalist | "which tool", then "does this one fit?" |
| Arize | `choice` only | threshold on confidence (not a question type) | pick + "none" as an option |
| prompt2bot | `noul` | `choice` for enum schema fields | one truth question per skill |
| Baize | `noul` (thresholded) | `choice` ("which backends") | turn-level judgments; tools picked by BM25/vectors |

Split: four of five lead with `choice`, two add `noul` as a gate, and
**nobody uses `score`** — "which tool" has no order to exploit; tools are an
unordered set.

## The two camps

**Choice camp (one question, N options).** AWS, Arize, kachar/Jev. One
`choice` over the whole catalog; ranking = the probability distribution.
Arize adds `none` as an option so the single call can abstain ("none at
0.58"). Two distinctions to keep separate:

- **Confidence is not a fourth type.** Arize: option probability 0.84 vs
  decision confidence 0.81 — the choice output is the distribution;
  confidence is separate metadata. All their thresholds use confidence.
- **A 0.7 gate is not a `noul` call.** It is the harness comparing a
  returned number to a constant. Implementing it as `noul` would spend a
  second model call to decide whether to trust the first.

**Noul camp (N binary judgments).** prompt2bot, Baize. One truth question
per candidate ("does this turn require this capability?"), then a threshold.
Independent bits, no option cap, naturally expresses "none fit". Baize's
honesty clause: local decision-model numbers are *ranking scores, not
business thresholds* — they threshold only, and deliberately do not
escalate on low confidence.

## Three corrections worth internalizing

1. **`choice` is one softmax — not N independent scores.**
   `{search: 0.81, get: 0.11, ...}` sums to 1.0. Tools compete for a fixed
   probability budget; adding a plausible distractor lowers the winner
   without new evidence. This is why kachar's Jev accuracy slides from
   56% (525 tools) to 41% (2,000 tools). An independent per-tool score is
   `noul`, one question per candidate — which is why kachar bolts a `noul`
   stage onto the choice stage.

2. **The distribution is not always guaranteed.** Jev's contract: `choice`
   always, `probabilities` optional (their code falls back to
   `{[choice]: 1}` — which silently makes top-k = 1). Arize's API returns a
   probability per option plus a separate confidence. Check the guarantee
   before designing top-k on top of a choice.

3. **The selector still reads every description.** "Decision model" does
   not mean "does not read the tools": criteria carry the full text
   (kachar builds criteria from the whole catalog). The savings are on the
   agent's side — it reads k descriptions instead of N, and the selector
   bills at decision-model rates with zero output tokens
   (AWS: ~56k -> ~16k chat tokens; kachar: 11.7k -> 3.4k). The selector's
   own input still grows with N, just far more cheaply than the agent's
   prefill.

## The real design axis

"Choose k of N" is not a primitive. Every article fakes it one of two ways:

- **Truncate a choice** — one call, O(1), top-k from the distribution
  (AWS, Arize, kachar stage 1). Cheap and calibrated, but bounded by the
  option cap and mass flattens as the catalog grows.
- **Fan out `noul`** — N calls, no cap, real abstention, threshold per tool
  (prompt2bot, kachar stage 2, Baize). Costs N x latency.

The staged pattern that shows up twice and matches the evidence best:
**shortlist by meaning (embeddings) -> decide by `choice` -> confirm with
`noul` per finalist.** The `noul` stage is what buys abstention that a bare
`choice` can only fake with a `none` option.

## Numbers worth remembering

| Fact | Number |
|---|---|
| AWS: send-all vs decision hook | 10/12 vs 11/12 accuracy; ~56k vs ~16k chat tokens |
| kachar: right tool first | Jev 56% vs BM25 32% (525 real MCP tools) |
| kachar: catalog scaling | Jev 56% -> 41% from 525 to 2,000 tools |
| kachar: hybrid cost | embeddings -> Jev keeps 52% at 1/4 the cost |
| Arize: agent bill with Jev in the loop | ~60% cheaper (accuracy evens out) |
| kachar: abstention | Jev returned nothing on 29% of unanswerable tasks; BM25 returned something 93% of the time |
| Baize: decision backend wall clock | local System One ~10.2 s/req vs fallback LLM ~15.0 s/req |

## Implications for this repo

- Our one-shot `choice` filter (`laya.py`, `clef.py`) is the AWS/Arize/kachar
  stage-1 pattern — validated by their numbers.
- Our removed per-tool `noul` + `score` design was prompt2bot's pattern; the
  survey says `noul` belongs on the *shortlist* (confirm finalists), not as
  the primary selector at full-pool scale.
- Next experiment this survey suggests: embeddings/BM25 shortlist ->
  `choice` -> `noul` per finalist (abstention included), plus checking our
  runtime's guarantee that per-option probabilities are always returned.
- `score` has exactly one natural slot in a tool pipeline: "how much
  routing effort does this turn deserve" — nobody uses it there yet.

## Source links

1. AWS Builder Center — Cut AI agent token costs with decision models for
   tool selection (Oct 2026): https://builder.aws.com/content/3KN6CZDKG0F8eocQpRwwrLVC6YD/cut-ai-agent-token-costs-with-decision-models-for-tool-selection
2. kachar.dev — Picking the right tool for an LLM is a decision. Jev makes
   it. (Sep 2026): https://kachar.dev/blog/jev-picks-the-right-tool-for-an-llm
3. Arize — AI agent tool selection: The tool your agent almost called
   (Oct 2026): https://arize.com/blog/ai-agent-tool-selection-decision-tracing/
4. prompt2bot — Why Your Agent Harness Needs a Decision Model (Sep 2026):
   https://prompt2bot.com/blog/decision-models-in-agent-harnesses
5. Baize (DEV) — Pulling High-Frequency Judgments Out of the Main Model
   (Oct 2026): https://dev.to/rebornace/baizes-decision-layer-pulling-high-frequency-judgments-out-of-the-main-model-ag9
