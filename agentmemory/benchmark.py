"""Seeded labelled benchmark for agentmemory recall.

The dataset is author-written synthetic data, stated plainly: 40 gold facts
(8 categories x 5 people), each with two planted distractors, for 120
memories and 40 queries with one gold memory id each.

- Gold facts are the kind of thing a user marks important (importance
  0.75-0.95) and are 10-180 days old.
- Distractor A is recent small talk about the same person (1-5 days old,
  importance 0.10-0.25) sharing some query vocabulary.
- Distractor B is the same category for a different person (20-100 days
  old, importance 0.40-0.60).

That construction means importance is informative by design; the benchmark
checks that the scoring wiring uses it correctly against baselines, it does
not prove importance labels in a real deployment are this clean. Queries are
reworded (they rarely repeat the gold sentence), so exact substring search
has to fail and BM25 has to do real work.

Strategies compared on the same store and queries:
- full: BM25 + recency decay + importance (default weights)
- lexical-only: BM25 alone (ablation)
- recency-only: newest memory first, query ignored (baseline)
- substring: exact query phrase in the text, ties by recency (baseline)

Metrics: recall@1, recall@3, MRR (single gold per query), mean latency.
Quality metrics are deterministic for a given seed; latency is measured on
the machine that runs it and will vary.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .memory import MemoryStore, ScoringWeights, SECONDS_PER_DAY

# Fixed reference "now" so ages (and therefore scores) are deterministic.
NOW = 1_767_225_600.0  # 2026-01-01T00:00:00Z

PEOPLE = ["Maya", "Omar", "Lena", "Carlos", "Priya"]

# category -> (gold template, query template, chatter template, values per person)
CATEGORIES: dict[str, tuple[str, str, str, list[str]]] = {
    "drink": (
        "{p} prefers {v} in the morning and asks for it without sugar",
        "What does {p} like to drink in the morning?",
        "{p} said mornings are busy and often skips breakfast before work",
        [
            "a flat white with oat milk",
            "black coffee, very strong",
            "green tea with lemon",
            "espresso with a little honey",
            "masala chai with ginger",
        ],
    ),
    "city": (
        "{p} lives in {v} and moved there for a quieter neighbourhood",
        "Which city does {p} live in now?",
        "{p} mentioned the city traffic was worse than usual this week",
        ["Lisbon", "Toronto", "Berlin", "Austin", "Nairobi"],
    ),
    "job": (
        "{p} works as a {v} and mostly collaborates with remote teams",
        "What is {p}'s job these days?",
        "{p} complained that work meetings ran long again on Tuesday",
        [
            "data engineer",
            "product designer",
            "school teacher",
            "civil engineer",
            "nurse practitioner",
        ],
    ),
    "hobby": (
        "{p} spends weekends {v} and has done it since childhood",
        "What hobby does {p} do on weekends?",
        "{p} said the weekend went by too fast to do anything fun",
        [
            "rock climbing at the indoor wall",
            "painting watercolour landscapes",
            "playing chess in the park",
            "gardening on a small balcony",
            "photographing old railway stations",
        ],
    ),
    "allergy": (
        "{p} is allergic to {v} and carries medication for it",
        "What is {p} allergic to?",
        "{p} tried a new restaurant near the office and liked the soup",
        ["peanuts", "shellfish", "penicillin", "bee stings", "sesame seeds"],
    ),
    "pet": (
        "{p} has a pet called {v} who sleeps by the front door",
        "What is the name of {p}'s pet?",
        "{p} saw a neighbour walking a dog near the front gate",
        ["Biscuit", "Mochi", "Pepper", "Ziggy", "Clover"],
    ),
    "language": (
        "{p} is learning {v} and practises with a tutor every Thursday",
        "Which language is {p} learning?",
        "{p} watched a foreign film with subtitles on Thursday night",
        ["Japanese", "Portuguese", "Korean", "Italian", "Turkish"],
    ),
    "travel": (
        "{p} wants to visit {v} next spring and is saving for the trip",
        "Where does {p} want to travel next spring?",
        "{p} looked at flight prices for a spring break but booked nothing",
        ["Kyoto", "Reykjavik", "Marrakech", "Patagonia", "Hanoi"],
    ),
}


# Same-category statements about a different person, phrased differently from
# the gold template so no memory text is ever duplicated verbatim.
ALT_TEMPLATES = {
    "drink": "{p} usually orders {v} at the cafe near the station",
    "city": "{p} settled in {v} a few years ago and likes the pace there",
    "job": "{p} trained as a {v} and still does that work today",
    "hobby": "{p} is known among friends for {v} whenever there is spare time",
    "allergy": "{p} must avoid {v} because of a bad reaction years ago",
    "pet": "{p} adopted {v} from a shelter and talks about the pet often",
    "language": "{p} signed up for {v} lessons and studies twice a week",
    "travel": "{p} keeps a list of places to see in {v} for a future holiday",
}


@dataclass
class BenchmarkQuery:
    query: str
    gold_id: str
    category: str
    person: str


def build_dataset(seed: int = 7) -> tuple[MemoryStore, list[BenchmarkQuery]]:
    """Build the 120-memory store and 40 labelled queries, deterministically."""
    rng = random.Random(seed)
    store = MemoryStore()
    queries: list[BenchmarkQuery] = []
    for category, (gold_t, query_t, chatter_t, values) in CATEGORIES.items():
        for i, person in enumerate(PEOPLE):
            gold = store.add(
                gold_t.format(p=person, v=values[i]),
                tags=[category, person.lower()],
                importance=round(rng.uniform(0.75, 0.95), 3),
                timestamp=NOW - rng.uniform(10, 180) * SECONDS_PER_DAY,
                source="benchmark-gold",
            )
            # Distractor A: recent chatter, same person, low importance.
            store.add(
                chatter_t.format(p=person),
                tags=[category, person.lower()],
                importance=round(rng.uniform(0.10, 0.25), 3),
                timestamp=NOW - rng.uniform(1, 5) * SECONDS_PER_DAY,
                source="benchmark-chatter",
            )
            # Distractor B: same category, a sixth person who is never
            # queried, mid importance. (Using a queried person here would
            # plant a paraphrase of their gold fact and corrupt the labels.)
            other = "Sam"
            store.add(
                ALT_TEMPLATES[category].format(p=other, v=values[i]),
                tags=[category, other.lower()],
                importance=round(rng.uniform(0.40, 0.60), 3),
                timestamp=NOW - rng.uniform(20, 100) * SECONDS_PER_DAY,
                source="benchmark-other-person",
            )
            queries.append(
                BenchmarkQuery(
                    query=query_t.format(p=person),
                    gold_id=gold.id,
                    category=category,
                    person=person,
                )
            )
    return store, queries


def _rank_full(store: MemoryStore, query: str) -> list[str]:
    return [
        r.memory.id
        for r in store.recall(query, k=len(store), now=NOW, update_access=False)
    ]


def _rank_lexical(store: MemoryStore, query: str) -> list[str]:
    return [
        r.memory.id
        for r in store.recall(
            query,
            k=len(store),
            now=NOW,
            weights=ScoringWeights(lexical=1.0, recency=0.0, importance=0.0),
            update_access=False,
        )
    ]


def _rank_recency(store: MemoryStore, query: str) -> list[str]:
    del query  # baseline ignores the query entirely
    return [m.id for m in sorted(store.all(), key=lambda m: (-m.timestamp, m.id))]


def _rank_substring(store: MemoryStore, query: str) -> list[str]:
    phrase = query.strip().lower().rstrip("?")
    return [
        m.id
        for m in sorted(
            store.all(),
            key=lambda m: (phrase not in m.text.lower(), -m.timestamp, m.id),
        )
    ]


STRATEGIES = {
    "full": _rank_full,
    "lexical-only": _rank_lexical,
    "recency-only": _rank_recency,
    "substring": _rank_substring,
}


def evaluate(seed: int = 7, latency_repeats: int = 20) -> dict:
    """Run every strategy; return quality metrics and mean latency per query."""
    store, queries = build_dataset(seed=seed)
    results: dict[str, dict] = {}
    for name, rank in STRATEGIES.items():
        hits_at_1 = hits_at_3 = 0
        reciprocal_rank_sum = 0.0
        for item in queries:
            ranking = rank(store, item.query)
            if item.gold_id in ranking:
                position = ranking.index(item.gold_id) + 1
                reciprocal_rank_sum += 1.0 / position
                hits_at_1 += position == 1
                hits_at_3 += position <= 3
        start = time.perf_counter()
        for _ in range(latency_repeats):
            for item in queries:
                rank(store, item.query)
        elapsed = time.perf_counter() - start
        results[name] = {
            "recall@1": hits_at_1 / len(queries),
            "recall@3": hits_at_3 / len(queries),
            "mrr": reciprocal_rank_sum / len(queries),
            "mean_latency_ms": elapsed / (latency_repeats * len(queries)) * 1000.0,
        }
    return {
        "seed": seed,
        "memories": len(store),
        "queries": len(queries),
        "strategies": results,
    }


def format_results(report: dict) -> str:
    lines = [
        f"agentmemory benchmark (seed {report['seed']}): "
        f"{report['memories']} memories, {report['queries']} queries, "
        "author-written synthetic data",
        "",
        "| Strategy | Recall@1 | Recall@3 | MRR | Mean latency (ms/query) |",
        "|---|---|---|---|---|",
    ]
    for name, metrics in report["strategies"].items():
        lines.append(
            f"| {name} | {metrics['recall@1']:.3f} | {metrics['recall@3']:.3f} "
            f"| {metrics['mrr']:.3f} | {metrics['mean_latency_ms']:.3f} |"
        )
    return "\n".join(lines)


def main() -> int:
    print(format_results(evaluate()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
