"""Long-term agent memory: lexical recall scored by relevance, recency and importance.

Standard library only. A memory is a short text fact with tags, an importance
score in [0, 1], a timestamp, a source label and an optional pin. Recall ranks
memories with BM25 lexical relevance (implemented here, no embeddings),
combined with exponential recency decay and the stored importance:

    score = w_lex * bm25_norm + w_rec * 0.5 ** (age_days / half_life_days)
          + w_imp * importance

where bm25_norm is the BM25 score divided by the best BM25 score for that
query, so all three components live in [0, 1] and the weights are comparable.
Only memories with lexical overlap (BM25 > 0) are candidates: recency and
importance reorder relevant memories, they never surface irrelevant ones.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Union

SECONDS_PER_DAY = 86400.0

STOPWORDS = frozenset(
    """
    a an the and or but if then else of at by for with about into through
    is are was were be been being am do does did done have has had having
    i you he she it we they me him her us them my your his its our their
    this that these those what which who whom when where why how
    to from in on as so than too very can will just should now
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _stem(token: str) -> str:
    """Very light suffix stripping so 'mornings' matches 'morning'.

    Deliberately crude (no Porter stemmer in the stdlib): it only removes
    common English inflections and can conflate unrelated words. That cost
    is named in the README failure modes.
    """
    # Plural first, then verb suffix, so "mornings" and "morning" agree.
    if len(token) > 4 and token.endswith("ies"):
        token = token[:-3] + "y"
    elif len(token) > 4 and token.endswith(("sses", "xes", "zes", "ches", "shes")):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith("ed"):
        token = token[:-2]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords removed, lightly stemmed."""
    return [
        _stem(tok)
        for tok in _TOKEN_RE.findall(text.lower())
        if tok not in STOPWORDS
    ]


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """Token-set Jaccard similarity in [0, 1]. Two empty sets score 0."""
    set_a, set_b = set(a), set(b)
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


@dataclass
class Memory:
    text: str
    tags: list[str] = field(default_factory=list)
    importance: float = 0.5
    timestamp: float = field(default_factory=time.time)  # epoch seconds
    source: str = "manual"
    pinned: bool = False
    id: str = ""
    access_count: int = 0
    last_accessed: Optional[float] = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("memory text must be a non-empty string")
        self.text = self.text.strip()
        if not 0.0 <= float(self.importance) <= 1.0:
            raise ValueError("importance must be between 0 and 1")
        self.importance = float(self.importance)
        self.timestamp = float(self.timestamp)
        # Normalise tags: lowercase, stripped, de-duplicated, order kept.
        seen: list[str] = []
        for tag in self.tags:
            t = str(tag).strip().lower()
            if t and t not in seen:
                seen.append(t)
        self.tags = seen

    def tokens(self) -> list[str]:
        """Searchable tokens: text plus tags (tags count once each)."""
        return tokenize(self.text) + [t for tag in self.tags for t in tokenize(tag)]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "tags": list(self.tags),
            "importance": self.importance,
            "timestamp": self.timestamp,
            "source": self.source,
            "pinned": self.pinned,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Memory":
        if not isinstance(data, dict) or "text" not in data:
            raise ValueError("memory record must be an object with a 'text' field")
        return cls(
            text=data["text"],
            tags=list(data.get("tags", [])),
            importance=data.get("importance", 0.5),
            timestamp=data.get("timestamp", time.time()),
            source=data.get("source", "manual"),
            pinned=bool(data.get("pinned", False)),
            id=str(data.get("id", "")),
            access_count=int(data.get("access_count", 0)),
            last_accessed=data.get("last_accessed"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class ScoringWeights:
    lexical: float = 0.65
    recency: float = 0.15
    importance: float = 0.20

    def __post_init__(self) -> None:
        for name, value in (
            ("lexical", self.lexical),
            ("recency", self.recency),
            ("importance", self.importance),
        ):
            if value < 0:
                raise ValueError(f"weight {name} must be >= 0")
        if self.lexical + self.recency + self.importance <= 0:
            raise ValueError("at least one weight must be positive")

    def normalized(self) -> tuple[float, float, float]:
        total = self.lexical + self.recency + self.importance
        return (self.lexical / total, self.recency / total, self.importance / total)


@dataclass
class RecallResult:
    memory: Memory
    score: float
    lexical: float  # normalised BM25 in [0, 1]
    bm25: float  # raw BM25
    recency: float  # decay factor in [0, 1]
    importance: float  # stored importance in [0, 1]
    weights: ScoringWeights

    def breakdown(self) -> dict:
        w_lex, w_rec, w_imp = self.weights.normalized()
        return {
            "score": self.score,
            "lexical": self.lexical,
            "bm25": self.bm25,
            "recency": self.recency,
            "importance": self.importance,
            "weighted": {
                "lexical": w_lex * self.lexical,
                "recency": w_rec * self.recency,
                "importance": w_imp * self.importance,
            },
        }


@dataclass
class DuplicatePair:
    first: Memory
    second: Memory
    similarity: float


class MemoryStore:
    """In-memory store with JSONL persistence, recall, dedup and forgetting."""

    def __init__(
        self,
        capacity: Optional[int] = None,
        half_life_days: float = 30.0,
        weights: Optional[ScoringWeights] = None,
    ) -> None:
        if capacity is not None and capacity <= 0:
            raise ValueError("capacity must be positive or None")
        if half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        self.capacity = capacity
        self.half_life_days = float(half_life_days)
        self.weights = weights or ScoringWeights()
        self._memories: dict[str, Memory] = {}
        self._counter = 0

    # -- basic operations -------------------------------------------------

    def __len__(self) -> int:
        return len(self._memories)

    def __contains__(self, memory_id: str) -> bool:
        return memory_id in self._memories

    def __iter__(self):
        return iter(self._memories.values())

    def get(self, memory_id: str) -> Optional[Memory]:
        return self._memories.get(memory_id)

    def all(self) -> list[Memory]:
        """All memories, oldest first (insertion order breaks ties)."""
        return sorted(self._memories.values(), key=lambda m: (m.timestamp, m.id))

    def add(
        self,
        text: str,
        tags: Optional[Iterable[str]] = None,
        importance: float = 0.5,
        timestamp: Optional[float] = None,
        source: str = "manual",
        pinned: bool = False,
        memory_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        now: Optional[float] = None,
    ) -> Memory:
        """Add a memory, then enforce the capacity cap if one is set.

        Note: with a capacity cap, the memory just added can itself be the
        one evicted if its utility is the lowest. The returned Memory is the
        object that was added either way; check `memory.id in store`.
        """
        memory = Memory(
            text=text,
            tags=list(tags or []),
            importance=importance,
            timestamp=time.time() if timestamp is None else timestamp,
            source=source,
            pinned=pinned,
            id=memory_id or "",
            metadata=dict(metadata or {}),
        )
        return self._insert(memory, now=now)

    def _insert(self, memory: Memory, now: Optional[float] = None) -> Memory:
        if not memory.id:
            self._counter += 1
            while f"mem-{self._counter:04d}" in self._memories:
                self._counter += 1
            memory.id = f"mem-{self._counter:04d}"
        elif memory.id in self._memories:
            raise ValueError(f"duplicate memory id: {memory.id}")
        else:
            # Keep the auto counter ahead of numeric ids loaded from disk.
            match = re.fullmatch(r"mem-(\d+)", memory.id)
            if match:
                self._counter = max(self._counter, int(match.group(1)))
        self._memories[memory.id] = memory
        self.enforce_capacity(now=now)
        return memory

    def remove(self, memory_id: str) -> bool:
        return self._memories.pop(memory_id, None) is not None

    def pin(self, memory_id: str, pinned: bool = True) -> bool:
        memory = self._memories.get(memory_id)
        if memory is None:
            return False
        memory.pinned = pinned
        return True

    # -- scoring ----------------------------------------------------------

    def recency_factor(self, memory: Memory, now: Optional[float] = None) -> float:
        """Exponential decay: 1.0 now, 0.5 after one half-life. Future = 1."""
        now = time.time() if now is None else now
        age_days = max(0.0, (now - memory.timestamp) / SECONDS_PER_DAY)
        return 0.5 ** (age_days / self.half_life_days)

    def utility(self, memory: Memory, now: Optional[float] = None) -> float:
        """Eviction utility: importance x recency. Pinned is handled by caller."""
        return memory.importance * self.recency_factor(memory, now=now)

    def _bm25_scores(self, query_tokens: list[str]) -> dict[str, float]:
        """Okapi BM25 (k1=1.5, b=0.75) of every memory against the query."""
        docs = {m.id: m.tokens() for m in self._memories.values()}
        n_docs = len(docs)
        if n_docs == 0 or not query_tokens:
            return {}
        avg_len = sum(len(d) for d in docs.values()) / n_docs or 1.0
        doc_freq: Counter = Counter()
        for tokens in docs.values():
            doc_freq.update(set(tokens))
        k1, b = 1.5, 0.75
        scores: dict[str, float] = {}
        for memory_id, tokens in docs.items():
            if not tokens:
                scores[memory_id] = 0.0
                continue
            freq = Counter(tokens)
            score = 0.0
            for term in set(query_tokens):
                df = doc_freq.get(term, 0)
                if df == 0 or freq.get(term, 0) == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                tf = freq[term]
                denom = tf + k1 * (1.0 - b + b * len(tokens) / avg_len)
                score += idf * (tf * (k1 + 1.0)) / denom
            scores[memory_id] = score
        return scores

    def recall(
        self,
        query: str,
        k: int = 5,
        now: Optional[float] = None,
        weights: Optional[ScoringWeights] = None,
        tag: Optional[str] = None,
        update_access: bool = True,
    ) -> list[RecallResult]:
        """Rank memories for a query; only lexical matches are candidates."""
        if k <= 0:
            raise ValueError("k must be positive")
        now = time.time() if now is None else now
        weights = weights or self.weights
        w_lex, w_rec, w_imp = weights.normalized()
        query_tokens = tokenize(query)
        if not query_tokens or not self._memories:
            return []
        bm25 = self._bm25_scores(query_tokens)
        candidates = [
            m
            for m in self._memories.values()
            if bm25.get(m.id, 0.0) > 0.0
            and (tag is None or tag.strip().lower() in m.tags)
        ]
        if not candidates:
            return []
        max_bm25 = max(bm25[m.id] for m in candidates) or 1.0
        results: list[RecallResult] = []
        for memory in candidates:
            lexical = bm25[memory.id] / max_bm25
            recency = self.recency_factor(memory, now=now)
            score = w_lex * lexical + w_rec * recency + w_imp * memory.importance
            results.append(
                RecallResult(
                    memory=memory,
                    score=score,
                    lexical=lexical,
                    bm25=bm25[memory.id],
                    recency=recency,
                    importance=memory.importance,
                    weights=weights,
                )
            )
        # Deterministic order: score desc, then newer first, then id.
        results.sort(key=lambda r: (-r.score, -r.memory.timestamp, r.memory.id))
        top = results[:k]
        if update_access:
            for result in top:
                result.memory.access_count += 1
                result.memory.last_accessed = now
        return top

    # -- consolidation / dedup ---------------------------------------------

    def find_duplicates(self, threshold: float = 0.8) -> list[DuplicatePair]:
        """Pairs whose token-set Jaccard similarity is at least `threshold`."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        memories = self.all()
        token_sets = {m.id: set(m.tokens()) for m in memories}
        pairs: list[DuplicatePair] = []
        for i, first in enumerate(memories):
            for second in memories[i + 1 :]:
                sim = jaccard(token_sets[first.id], token_sets[second.id])
                if sim >= threshold:
                    pairs.append(DuplicatePair(first, second, sim))
        pairs.sort(key=lambda p: (-p.similarity, p.first.id, p.second.id))
        return pairs

    def consolidate(self, threshold: float = 0.8) -> list[tuple[str, str]]:
        """Merge near-duplicates. Returns [(kept_id, merged_away_id), ...].

        The survivor is the pinned one if exactly one is pinned, else the
        more important one (newer breaks ties). Tags are unioned, importance
        and timestamp take the max, pinned is OR-ed, and the merged-away id
        is recorded in the survivor's metadata['merged_from']. The survivor
        keeps its own text: consolidation never rewrites facts.
        """
        merges: list[tuple[str, str]] = []
        while True:
            pairs = self.find_duplicates(threshold)
            if not pairs:
                return merges
            pair = pairs[0]
            first, second = pair.first, pair.second
            if first.pinned != second.pinned:
                keep, drop = (first, second) if first.pinned else (second, first)
            elif (first.importance, first.timestamp) >= (
                second.importance,
                second.timestamp,
            ):
                keep, drop = first, second
            else:
                keep, drop = second, first
            for tag in drop.tags:
                if tag not in keep.tags:
                    keep.tags.append(tag)
            keep.importance = max(keep.importance, drop.importance)
            keep.timestamp = max(keep.timestamp, drop.timestamp)
            keep.pinned = keep.pinned or drop.pinned
            keep.access_count += drop.access_count
            merged_from = list(keep.metadata.get("merged_from", []))
            merged_from.append(drop.id)
            merged_from.extend(drop.metadata.get("merged_from", []))
            keep.metadata["merged_from"] = merged_from
            del self._memories[drop.id]
            merges.append((keep.id, drop.id))

    # -- forgetting ---------------------------------------------------------

    def enforce_capacity(self, now: Optional[float] = None) -> list[Memory]:
        """Evict lowest-utility (importance x recency) non-pinned memories.

        Pinned memories are never evicted, so if pinned alone exceed the
        capacity the store stays over capacity rather than dropping a pin.
        """
        evicted: list[Memory] = []
        if self.capacity is None:
            return evicted
        now = time.time() if now is None else now
        while len(self._memories) > self.capacity:
            evictable = [m for m in self._memories.values() if not m.pinned]
            if not evictable:
                break
            victim = min(
                evictable, key=lambda m: (self.utility(m, now=now), m.timestamp, m.id)
            )
            del self._memories[victim.id]
            evicted.append(victim)
        return evicted

    def prune(self, min_utility: float, now: Optional[float] = None) -> list[Memory]:
        """Forget every non-pinned memory whose utility is below the floor."""
        now = time.time() if now is None else now
        victims = [
            m
            for m in self._memories.values()
            if not m.pinned and self.utility(m, now=now) < min_utility
        ]
        for victim in victims:
            del self._memories[victim.id]
        return victims

    # -- persistence --------------------------------------------------------

    def save(self, path: Union[str, Path]) -> None:
        """Write one JSON object per line (JSONL), oldest first."""
        path = Path(path)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(m.to_dict(), ensure_ascii=False) for m in self.all()]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        capacity: Optional[int] = None,
        half_life_days: float = 30.0,
        weights: Optional[ScoringWeights] = None,
    ) -> "MemoryStore":
        """Load a JSONL file written by `save`. Blank lines are skipped.

        Capacity is not enforced while loading (the file is the record);
        call `enforce_capacity` afterwards if you want the cap applied.
        A malformed line raises ValueError naming the line number.
        """
        store = cls(capacity=None, half_life_days=half_life_days, weights=weights)
        text = Path(path).read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                memory = Memory.from_dict(record)
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: invalid memory record: {exc}") from exc
            # Insert without capacity enforcement; restore cap afterwards.
            store._insert(memory)
        store.capacity = capacity
        return store

    # -- stats ---------------------------------------------------------------

    def stats(self, now: Optional[float] = None) -> dict:
        now = time.time() if now is None else now
        memories = self.all()
        tags: Counter = Counter()
        for memory in memories:
            tags.update(memory.tags)
        return {
            "count": len(memories),
            "pinned": sum(1 for m in memories if m.pinned),
            "capacity": self.capacity,
            "over_capacity": bool(
                self.capacity is not None and len(memories) > self.capacity
            ),
            "mean_importance": (
                sum(m.importance for m in memories) / len(memories) if memories else 0.0
            ),
            "oldest_timestamp": memories[0].timestamp if memories else None,
            "newest_timestamp": memories[-1].timestamp if memories else None,
            "tags": dict(sorted(tags.items())),
            "total_accesses": sum(m.access_count for m in memories),
            "half_life_days": self.half_life_days,
        }
