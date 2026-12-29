"""agentmemory: long-term agent memory with recall scores.

BM25 lexical relevance combined with recency decay and stored importance,
JSONL persistence, near-duplicate consolidation and capacity forgetting.
Python standard library only.
"""

from .memory import (
    DuplicatePair,
    Memory,
    MemoryStore,
    RecallResult,
    ScoringWeights,
    jaccard,
    tokenize,
)

__all__ = [
    "DuplicatePair",
    "Memory",
    "MemoryStore",
    "RecallResult",
    "ScoringWeights",
    "jaccard",
    "tokenize",
]

__version__ = "0.1.0"
