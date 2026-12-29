"""Command line interface: add, recall, list, stats, benchmark.

The store is a JSONL file (default: memory.jsonl in the working directory).
`add` creates it if missing; the read commands fail with a clear message if
it does not exist instead of silently reporting an empty memory.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .benchmark import evaluate, format_results
from .memory import MemoryStore, ScoringWeights


def _load_or_none(path: str) -> Optional[MemoryStore]:
    if not Path(path).exists():
        return None
    return MemoryStore.load(path)


def _fmt_ts(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentmemory",
        description="Long-term agent memory with recall scores (BM25 + recency + importance).",
    )
    parser.add_argument(
        "--store", default="memory.jsonl", help="JSONL store path (default: memory.jsonl)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    add = sub.add_parser("add", help="add a memory")
    add.add_argument("text")
    add.add_argument("--tags", default="", help="comma-separated tags")
    add.add_argument("--importance", type=float, default=0.5, help="0..1 (default 0.5)")
    add.add_argument("--source", default="cli")
    add.add_argument("--pinned", action="store_true", help="never evict this memory")

    recall = sub.add_parser("recall", help="recall memories for a query, with scores")
    recall.add_argument("query")
    recall.add_argument("-k", type=int, default=5)
    recall.add_argument("--tag", default=None, help="only memories with this tag")
    recall.add_argument(
        "--weights",
        default=None,
        help="lexical,recency,importance e.g. 0.65,0.15,0.20",
    )

    listing = sub.add_parser("list", help="list all memories, oldest first")
    listing.add_argument("--tag", default=None)

    sub.add_parser("stats", help="store statistics as JSON")

    bench = sub.add_parser("benchmark", help="run the seeded labelled benchmark")
    bench.add_argument("--seed", type=int, default=7)
    bench.add_argument("--json", action="store_true", help="print JSON instead of a table")
    return parser


def _parse_weights(raw: Optional[str]) -> Optional[ScoringWeights]:
    if raw is None:
        return None
    parts = [float(p) for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError("--weights needs exactly three numbers: lexical,recency,importance")
    return ScoringWeights(lexical=parts[0], recency=parts[1], importance=parts[2])


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "benchmark":
        report = evaluate(seed=args.seed)
        print(json.dumps(report, indent=2) if args.json else format_results(report))
        return 0

    if args.command == "add":
        store = _load_or_none(args.store) or MemoryStore()
        try:
            memory = store.add(
                args.text,
                tags=[t for t in args.tags.split(",") if t.strip()],
                importance=args.importance,
                source=args.source,
                pinned=args.pinned,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        store.save(args.store)
        print(f"added {memory.id}: {memory.text}")
        return 0

    store = _load_or_none(args.store)
    if store is None:
        print(
            f"error: store not found: {args.store} (add a memory first)",
            file=sys.stderr,
        )
        return 2

    if args.command == "recall":
        try:
            weights = _parse_weights(args.weights)
            results = store.recall(args.query, k=args.k, tag=args.tag, weights=weights)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if not results:
            print("no memories matched (no lexical overlap with the query)")
            return 0
        for rank, result in enumerate(results, start=1):
            m = result.memory
            print(
                f"{rank}. [{m.id}] score={result.score:.3f} "
                f"(lexical={result.lexical:.3f} recency={result.recency:.3f} "
                f"importance={result.importance:.3f}) {_fmt_ts(m.timestamp)} {m.text}"
            )
        # Persist access counts from this recall.
        store.save(args.store)
        return 0

    if args.command == "list":
        memories = store.all()
        if args.tag:
            tag = args.tag.strip().lower()
            memories = [m for m in memories if tag in m.tags]
        if not memories:
            print("no memories")
            return 0
        for m in memories:
            pin = " pinned" if m.pinned else ""
            tags = f" tags={','.join(m.tags)}" if m.tags else ""
            print(
                f"[{m.id}] {_fmt_ts(m.timestamp)} importance={m.importance:.2f}"
                f"{pin}{tags} source={m.source} :: {m.text}"
            )
        return 0

    if args.command == "stats":
        print(json.dumps(store.stats(), indent=2))
        return 0

    return 2  # pragma: no cover - argparse enforces the subcommand set


if __name__ == "__main__":
    raise SystemExit(main())
