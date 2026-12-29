"""Small demo: add memories, recall with score breakdowns, consolidate, forget.

Run from the repo root:  python3 examples/demo.py
Uses a fixed reference time so the output is the same on every run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentmemory import MemoryStore  # noqa: E402
from agentmemory.memory import SECONDS_PER_DAY  # noqa: E402

NOW = 1_767_225_600.0  # 2026-01-01T00:00:00Z
DAY = SECONDS_PER_DAY


def main() -> int:
    store = MemoryStore(capacity=6)
    store.add(
        "Maya prefers a flat white with oat milk in the morning",
        tags=["drink", "maya"], importance=0.9, timestamp=NOW - 60 * DAY,
        source="chat", now=NOW,
    )
    store.add(
        "Maya said mornings are busy and often skips breakfast",
        tags=["drink", "maya"], importance=0.15, timestamp=NOW - 1 * DAY,
        source="chat", now=NOW,
    )
    store.add(
        "Maya prefers flat white coffee with oat milk every morning",
        tags=["maya"], importance=0.6, timestamp=NOW - 20 * DAY,
        source="chat", now=NOW,
    )
    store.add(
        "Omar is allergic to shellfish and carries medication",
        tags=["allergy", "omar"], importance=0.95, timestamp=NOW - 30 * DAY,
        source="chat", pinned=True, now=NOW,
    )
    store.add(
        "The team standup moved to 9:30 on Tuesdays",
        tags=["work"], importance=0.5, timestamp=NOW - 2 * DAY,
        source="calendar", now=NOW,
    )

    print("Recall: 'What does Maya like to drink in the morning?'")
    for rank, result in enumerate(
        store.recall("What does Maya like to drink in the morning?", k=3, now=NOW),
        start=1,
    ):
        print(
            f"  {rank}. score={result.score:.3f} lexical={result.lexical:.3f} "
            f"recency={result.recency:.3f} importance={result.importance:.3f} "
            f":: {result.memory.text}"
        )

    print("\nNear-duplicates at Jaccard >= 0.6:")
    for pair in store.find_duplicates(threshold=0.6):
        print(f"  {pair.similarity:.2f}  {pair.first.id} ~ {pair.second.id}")
    merges = store.consolidate(threshold=0.6)
    print(f"Consolidated: {merges}; store now holds {len(store)} memories")

    print("\nStats:", store.stats(now=NOW))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
