# agentmemory

Long term agent memory with recall scores: BM25 lexical relevance combined with recency decay and stored importance, JSONL persistence, near-duplicate consolidation and capacity forgetting. Python standard library only, no embeddings, no LLM calls.

## How it works

1. **Store** (`agentmemory/memory.py`) — a memory is a short text fact with `tags`, an `importance` score in [0, 1], a `timestamp` (epoch seconds), a `source` label, an optional `pinned` flag, access counters and free-form `metadata`. The store persists as JSONL (one JSON object per line, oldest first); loading a malformed line raises an error naming the line number instead of silently dropping a memory.
2. **Recall** — Okapi BM25 (k1=1.5, b=0.75, implemented in this repo) over memory text plus tags, with stopword removal and very light suffix stemming (`mornings` matches `morning`, `lives` matches `live`). The final score combines three components, each in [0, 1]:

   ```
   score = w_lex * bm25_norm + w_rec * 0.5 ** (age_days / half_life_days) + w_imp * importance
   ```

   `bm25_norm` is the BM25 score divided by the best BM25 score for that query. Defaults: weights 0.65 / 0.15 / 0.20, half-life 30 days; both are configurable per store and per query. Only memories with lexical overlap (BM25 > 0) are candidates — recency and importance reorder relevant memories, they never surface irrelevant ones. Every result carries its score breakdown (`lexical`, raw `bm25`, `recency`, `importance`, weighted parts), so a ranking can always be explained.
3. **Consolidation** — near-duplicates are found by token-set Jaccard similarity. `consolidate(threshold)` merges each pair into one survivor (pinned wins, else more important): tags unioned, importance and timestamp take the max, the merged-away id is recorded in `metadata["merged_from"]`. The survivor keeps its own text; consolidation never rewrites a fact.
4. **Forgetting** — with a `capacity` cap, adding beyond the cap evicts the lowest-utility memories, where utility = importance × recency factor. Pinned memories are never evicted; if pinned memories alone exceed the cap, the store stays over capacity rather than dropping a pin (and `stats()` says so). `prune(min_utility)` forgets everything non-pinned below a utility floor.
5. **CLI** (`agentmemory/cli.py`) — `add`, `recall`, `list`, `stats`, `benchmark` subcommands over a JSONL store file. `add` creates the store if missing; the read commands fail with a clear message if it does not exist.

## Results

Seeded labelled benchmark (`python3 -m agentmemory.benchmark`, seed 7): 120 memories, 40 queries, one gold memory per query. The data is author-written synthetic data, stated plainly: 40 gold facts (8 categories × 5 people — drink, city, job, hobby, allergy, pet, language, travel), each with two planted distractors — recent low-importance small talk about the same person, and a same-category fact about a sixth person who is never queried. Gold facts are old (10–180 days) and important (0.75–0.95); the chatter is 1–5 days old and unimportant (0.10–0.25). Queries are reworded, not copied from the gold sentence.

| Strategy | Recall@1 | Recall@3 | MRR | Mean latency (ms/query) |
|---|---|---|---|---|
| full | 0.875 | 1.000 | 0.938 | ~1.8 |
| lexical-only | 0.625 | 1.000 | 0.812 | ~1.8 |
| recency-only | 0.000 | 0.000 | 0.013 | ~0.04 |
| substring | 0.000 | 0.000 | 0.013 | ~0.07 |

Quality metrics are deterministic for the seed (a test asserts two runs agree exactly); latency is measured on the machine that runs it and will vary, so it is rounded here. Recall is a full scan over 120 short memories — about 1.8 ms/query on the author's machine, with no index.

Reading the numbers honestly:

- **Full scoring beats lexical-only at rank 1** (0.875 vs 0.625, MRR 0.938 vs 0.812) **and ties at recall@3** (both 1.000). On this dataset the gold fact is almost always in the lexical top 3 already; importance and recency mostly decide whether it is first. If your agent reads the top 3–5 memories into context, the extra scoring buys less than the recall@1 gap suggests.
- **Importance is informative by construction.** Gold facts were assigned high importance and chatter low importance before any query ran, which is the assumption the full scorer relies on. The benchmark proves the wiring uses that signal correctly; it does not prove importance labels in a real deployment are this clean. With noisy or default importance values, expect the full-vs-lexical gap to shrink or reverse.
- **The two baselines are near zero by design of the questions, not by trickery.** Recency-only ignores the query, so it surfaces yesterday's chatter; substring search needs the exact query phrase in the text, and reworded questions almost never match verbatim. They are the baselines a naive memory implementation actually ships with (latest-N context, grep), which is why they are here.
- **5 of 40 queries still miss at rank 1** under full scoring: recent same-person chatter sharing query vocabulary can outscore an old gold fact even with low importance. That is the recency term working as configured, and it is the main tuning knob (weights, half-life) if it bites in your data.

Reproduce: `python3 -m agentmemory.benchmark` (add `--json` via `python3 -m agentmemory benchmark --json`).

## Failure modes

- **Lexical ceiling / paraphrase misses.** No embeddings: a query that shares no stemmed token with the gold memory returns nothing for it, however important it is. "What does Maya drink?" works because `drink` is a tag; "What is Maya's usual order?" shares only `maya` and ranks by name alone. Synonyms (`sofa`/`couch`, `allergic`/`allergy` — the stemmer does not equate those) are invisible.
- **Decay can bury old-but-important memories.** At the default 30-day half-life, a 180-day-old fact keeps a recency factor of about 0.016; a merely relevant recent note can outrank it unless its importance is high or it is pinned. Long-lived facts need pins, high importance, or a longer half-life.
- **Dedup false merges.** Jaccard over token sets cannot tell "Maya is allergic to peanuts" from "Maya is not allergic to peanuts" (one token differs, similarity stays high), and consolidation keeps the survivor's text verbatim, so a false merge silently deletes the other version. The threshold is the operator's responsibility; `find_duplicates` exists so pairs can be reviewed before merging.
- **No semantic consolidation.** Merging is token overlap only. Two memories stating the same fact in different words stay separate; two memories contradicting each other (old city vs new city) both stay, and recall may return the stale one if it scores higher. There is no LLM summarisation, no contradiction detection, no temporal validity intervals.
- **Importance is only as good as whoever sets it.** The store trusts the number it is given. If everything is added at the 0.5 default, the importance term is a constant and full scoring degrades to lexical-plus-recency.
- **Crude stemming conflates words.** The suffix stripper is a handful of rules, not Porter: `morning` stems to `morn`, `watched` and `watch` collide, and unrelated words can merge. It buys plural/tense matching at the cost of occasional false lexical matches.
- **Full scan, no index.** BM25 is recomputed over every memory per query. Fine at hundreds or thousands of short memories (~1.8 ms at 120); it will not scale to a million-memory store without an inverted index.
- **Synthetic benchmark.** Template facts, planted distractors, clean importance labels. Real agent memory has messy text, duplicated facts with drift, and queries that refer to things indirectly; expect lower numbers there.

## Design decisions

- **Score breakdowns, always.** Every recall result exposes its components, because "the agent remembered the wrong thing" is only debuggable if the ranking can be explained after the fact.
- **Lexical gate, then reorder.** Recency and importance never surface a memory with zero lexical overlap. A memory system that returns recent-but-irrelevant facts to fill k slots teaches the agent to ignore its own memory.
- **Normalised components, explicit weights.** BM25 is divided by the query's best BM25 so all three terms live in [0, 1] and the weights mean something comparable across queries. The cost: scores are only comparable within one query, not across queries.
- **Pinned means pinned.** Capacity eviction and pruning skip pinned memories even if that leaves the store over capacity; the alternative — silently dropping the one fact the user marked permanent — is worse than an honest `over_capacity: true` in stats.
- **JSONL persistence.** One object per line: diffable, greppable, append-friendly, and a corrupt line is locatable by number. No database, no migrations.
- **Standard library only.** BM25, stemming, Jaccard and decay by hand; nothing to install. The cost is the lexical ceiling above — that trade is deliberate and named, not hidden.

## How to run

Requires Python 3.10+. No dependencies to install.

```bash
# Seeded benchmark vs baselines
python3 -m agentmemory.benchmark

# Demo: recall breakdowns, dedup, consolidation, stats (fixed clock)
python3 examples/demo.py

# CLI over a JSONL store
python3 -m agentmemory --store memory.jsonl add "Maya prefers a flat white with oat milk" --tags drink,maya --importance 0.9
python3 -m agentmemory --store memory.jsonl recall "What does Maya drink in the morning?"
python3 -m agentmemory --store memory.jsonl list
python3 -m agentmemory --store memory.jsonl stats
python3 -m agentmemory benchmark --json

# Sample store shipped in examples/ (note: recall writes access counts back)
python3 -m agentmemory --store examples/sample.jsonl recall "What does Maya drink in the morning?"

# Tests (75)
python3 -m unittest discover -s tests
```

As a library:

```python
from agentmemory import MemoryStore

store = MemoryStore(capacity=1000, half_life_days=30)
store.add("Maya prefers a flat white with oat milk in the morning",
          tags=["drink", "maya"], importance=0.9, source="chat")
store.add("Omar is allergic to shellfish", tags=["allergy", "omar"],
          importance=0.95, pinned=True)

for result in store.recall("What does Maya drink in the morning?", k=3):
    print(result.score, result.breakdown(), result.memory.text)

store.consolidate(threshold=0.8)   # merge near-duplicates
store.save("memory.jsonl")
store = MemoryStore.load("memory.jsonl")
```

## Limits

Lexical retrieval only (no embeddings, no LLM consolidation or contradiction handling), full-scan BM25 with no index, importance trusted as given, synthetic benchmark with importance informative by construction. It ranks and forgets memories with explainable scores; deciding what is worth remembering, and whether two memories contradict, is still the caller's job.
