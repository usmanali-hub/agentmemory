"""Tests for agentmemory: store, scoring, decay, dedup, eviction,
persistence, CLI and benchmark determinism."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from agentmemory import Memory, MemoryStore, ScoringWeights, jaccard, tokenize
from agentmemory.benchmark import build_dataset, evaluate
from agentmemory.cli import main as cli_main
from agentmemory.memory import SECONDS_PER_DAY

NOW = 1_767_225_600.0  # 2026-01-01T00:00:00Z, fixed for determinism
DAY = SECONDS_PER_DAY


def make_store(**kwargs):
    store = MemoryStore(**kwargs)
    store.add(
        "Maya prefers a flat white with oat milk in the morning",
        tags=["drink", "maya"],
        importance=0.9,
        timestamp=NOW - 60 * DAY,
        source="chat",
    )
    store.add(
        "Maya said mornings are busy and often skips breakfast",
        tags=["drink", "maya"],
        importance=0.15,
        timestamp=NOW - 1 * DAY,
        source="chat",
    )
    store.add(
        "Omar is allergic to shellfish and carries medication",
        tags=["allergy", "omar"],
        importance=0.95,
        timestamp=NOW - 30 * DAY,
        source="chat",
        pinned=True,
    )
    return store


class TestTokenize(unittest.TestCase):
    def test_lowercase_and_punctuation(self):
        self.assertEqual(tokenize("Hello, WORLD!"), ["hello", "world"])

    def test_stopwords_removed(self):
        self.assertNotIn("the", tokenize("the cat and the dog"))

    def test_light_stemming_plural(self):
        self.assertEqual(tokenize("mornings"), tokenize("morning"))

    def test_stemming_lives_to_live(self):
        self.assertEqual(tokenize("lives"), ["live"])

    def test_stemming_ies_to_y(self):
        self.assertEqual(tokenize("allergies"), ["allergy"])

    def test_numbers_kept(self):
        self.assertIn("2026", tokenize("deadline in 2026"))

    def test_empty_text(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("the and of"), [])


class TestMemoryValidation(unittest.TestCase):
    def test_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            Memory(text="   ")

    def test_importance_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            Memory(text="fact", importance=1.5)
        with self.assertRaises(ValueError):
            Memory(text="fact", importance=-0.1)

    def test_importance_bounds_accepted(self):
        self.assertEqual(Memory(text="a", importance=0).importance, 0.0)
        self.assertEqual(Memory(text="a", importance=1).importance, 1.0)

    def test_tags_normalised_and_deduped(self):
        memory = Memory(text="fact", tags=[" Drink ", "drink", "MAYA", ""])
        self.assertEqual(memory.tags, ["drink", "maya"])

    def test_text_stripped(self):
        self.assertEqual(Memory(text="  fact  ").text, "fact")

    def test_from_dict_requires_text(self):
        with self.assertRaises(ValueError):
            Memory.from_dict({"tags": []})

    def test_dict_round_trip(self):
        memory = Memory(
            text="fact",
            tags=["x"],
            importance=0.7,
            timestamp=NOW,
            source="test",
            pinned=True,
            id="mem-0009",
            access_count=3,
            metadata={"k": "v"},
        )
        clone = Memory.from_dict(memory.to_dict())
        self.assertEqual(clone.to_dict(), memory.to_dict())


class TestStoreBasics(unittest.TestCase):
    def test_add_assigns_sequential_ids(self):
        store = MemoryStore()
        a = store.add("first fact", timestamp=NOW)
        b = store.add("second fact", timestamp=NOW)
        self.assertEqual((a.id, b.id), ("mem-0001", "mem-0002"))

    def test_add_explicit_id_and_duplicate_rejected(self):
        store = MemoryStore()
        store.add("fact", memory_id="custom", timestamp=NOW)
        with self.assertRaises(ValueError):
            store.add("other fact", memory_id="custom", timestamp=NOW)

    def test_len_contains_get(self):
        store = make_store()
        self.assertEqual(len(store), 3)
        self.assertIn("mem-0001", store)
        self.assertEqual(store.get("mem-0001").source, "chat")
        self.assertIsNone(store.get("nope"))

    def test_remove(self):
        store = make_store()
        self.assertTrue(store.remove("mem-0002"))
        self.assertFalse(store.remove("mem-0002"))
        self.assertEqual(len(store), 2)

    def test_all_oldest_first(self):
        store = make_store()
        stamps = [m.timestamp for m in store.all()]
        self.assertEqual(stamps, sorted(stamps))

    def test_pin_unpin(self):
        store = make_store()
        self.assertTrue(store.pin("mem-0001"))
        self.assertTrue(store.get("mem-0001").pinned)
        self.assertTrue(store.pin("mem-0001", pinned=False))
        self.assertFalse(store.get("mem-0001").pinned)
        self.assertFalse(store.pin("missing"))

    def test_invalid_capacity_and_half_life(self):
        with self.assertRaises(ValueError):
            MemoryStore(capacity=0)
        with self.assertRaises(ValueError):
            MemoryStore(half_life_days=0)

    def test_stats(self):
        stats = make_store().stats(now=NOW)
        self.assertEqual(stats["count"], 3)
        self.assertEqual(stats["pinned"], 1)
        self.assertEqual(stats["tags"]["maya"], 2)
        self.assertAlmostEqual(stats["mean_importance"], (0.9 + 0.15 + 0.95) / 3)
        self.assertFalse(stats["over_capacity"])

    def test_stats_empty_store(self):
        stats = MemoryStore().stats(now=NOW)
        self.assertEqual(stats["count"], 0)
        self.assertEqual(stats["mean_importance"], 0.0)
        self.assertIsNone(stats["oldest_timestamp"])


class TestRecallScoring(unittest.TestCase):
    def test_recall_finds_relevant_memory(self):
        results = make_store().recall("What does Maya drink in the morning?", now=NOW)
        self.assertTrue(results)
        self.assertEqual(results[0].memory.id, "mem-0001")

    def test_no_lexical_overlap_returns_empty(self):
        self.assertEqual(make_store().recall("quantum chromodynamics lattice", now=NOW), [])

    def test_empty_query_returns_empty(self):
        self.assertEqual(make_store().recall("the and of", now=NOW), [])

    def test_empty_store_returns_empty(self):
        self.assertEqual(MemoryStore().recall("anything", now=NOW), [])

    def test_k_limits_results_and_validates(self):
        store = make_store()
        self.assertEqual(len(store.recall("Maya morning", k=1, now=NOW)), 1)
        with self.assertRaises(ValueError):
            store.recall("Maya", k=0, now=NOW)

    def test_score_breakdown_components_in_range_and_sum(self):
        result = make_store().recall("Maya morning drink", now=NOW)[0]
        breakdown = result.breakdown()
        for key in ("lexical", "recency", "importance"):
            self.assertGreaterEqual(breakdown[key], 0.0)
            self.assertLessEqual(breakdown[key], 1.0)
        self.assertAlmostEqual(
            sum(breakdown["weighted"].values()), breakdown["score"], places=9
        )

    def test_best_lexical_match_normalised_to_one(self):
        results = make_store().recall("Maya morning", now=NOW)
        self.assertEqual(max(r.lexical for r in results), 1.0)

    def test_importance_breaks_lexical_tie(self):
        store = MemoryStore()
        store.add("the meeting is on Tuesday afternoon", importance=0.1, timestamp=NOW)
        store.add("the meeting is on Tuesday morning", importance=0.9, timestamp=NOW)
        results = store.recall("meeting Tuesday", now=NOW)
        self.assertEqual(results[0].importance, 0.9)

    def test_recency_breaks_tie_when_weighted(self):
        store = MemoryStore()
        store.add("project deadline is Friday", importance=0.5, timestamp=NOW - 90 * DAY)
        store.add("project deadline is Monday", importance=0.5, timestamp=NOW - 1 * DAY)
        results = store.recall("project deadline", now=NOW)
        self.assertIn("Monday", results[0].memory.text)

    def test_lexical_only_weights_ignore_importance(self):
        store = MemoryStore()
        old_important = store.add(
            "budget review scheduled", importance=1.0, timestamp=NOW - 365 * DAY
        )
        store.add("budget review scheduled", importance=0.0, timestamp=NOW)
        weights = ScoringWeights(lexical=1.0, recency=0.0, importance=0.0)
        results = store.recall("budget review", now=NOW, weights=weights)
        # Identical text: lexical tie broken by newer first, importance ignored.
        self.assertNotEqual(results[0].memory.id, old_important.id)
        self.assertAlmostEqual(results[0].score, results[1].score)

    def test_custom_weights_change_ranking(self):
        store = make_store()
        recency_only = ScoringWeights(lexical=0.01, recency=1.0, importance=0.0)
        results = store.recall(
            "Maya morning", now=NOW, weights=recency_only
        )
        self.assertEqual(results[0].memory.id, "mem-0002")  # yesterday's chatter

    def test_weights_validation(self):
        with self.assertRaises(ValueError):
            ScoringWeights(lexical=-1)
        with self.assertRaises(ValueError):
            ScoringWeights(lexical=0, recency=0, importance=0)

    def test_weights_normalised(self):
        w = ScoringWeights(lexical=2.0, recency=1.0, importance=1.0)
        self.assertEqual(w.normalized(), (0.5, 0.25, 0.25))

    def test_tag_filter(self):
        results = make_store().recall("Maya", now=NOW, tag="allergy")
        self.assertEqual(results, [])
        results = make_store().recall("shellfish", now=NOW, tag="ALLERGY")
        self.assertEqual(len(results), 1)

    def test_access_tracking(self):
        store = make_store()
        store.recall("Maya morning", k=1, now=NOW)
        self.assertEqual(store.get("mem-0001").access_count, 1)
        self.assertEqual(store.get("mem-0001").last_accessed, NOW)
        store.recall("Maya morning", k=1, now=NOW, update_access=False)
        self.assertEqual(store.get("mem-0001").access_count, 1)

    def test_tags_are_searchable(self):
        store = MemoryStore()
        store.add("something happened", tags=["zephyr"], timestamp=NOW)
        self.assertEqual(len(store.recall("zephyr", now=NOW)), 1)


class TestDecay(unittest.TestCase):
    def test_recency_now_is_one(self):
        store = MemoryStore(half_life_days=30)
        memory = store.add("fact", timestamp=NOW)
        self.assertEqual(store.recency_factor(memory, now=NOW), 1.0)

    def test_recency_half_life(self):
        store = MemoryStore(half_life_days=30)
        memory = store.add("fact", timestamp=NOW - 30 * DAY)
        self.assertAlmostEqual(store.recency_factor(memory, now=NOW), 0.5)

    def test_recency_two_half_lives(self):
        store = MemoryStore(half_life_days=10)
        memory = store.add("fact", timestamp=NOW - 20 * DAY)
        self.assertAlmostEqual(store.recency_factor(memory, now=NOW), 0.25)

    def test_future_timestamp_clamped_to_one(self):
        store = MemoryStore()
        memory = store.add("fact", timestamp=NOW + 5 * DAY)
        self.assertEqual(store.recency_factor(memory, now=NOW), 1.0)

    def test_utility_is_importance_times_recency(self):
        store = MemoryStore(half_life_days=30)
        memory = store.add("fact", importance=0.8, timestamp=NOW - 30 * DAY)
        self.assertAlmostEqual(store.utility(memory, now=NOW), 0.4)


class TestDedupConsolidation(unittest.TestCase):
    def test_jaccard_identical_and_disjoint(self):
        self.assertEqual(jaccard(["a", "b"], ["b", "a"]), 1.0)
        self.assertEqual(jaccard(["a"], ["b"]), 0.0)
        self.assertEqual(jaccard([], []), 0.0)

    def test_find_duplicates_threshold(self):
        store = MemoryStore()
        store.add("Maya prefers flat white coffee in the morning", timestamp=NOW)
        store.add("Maya prefers flat white coffee every morning", timestamp=NOW)
        store.add("Completely unrelated note about trains", timestamp=NOW)
        pairs = store.find_duplicates(threshold=0.6)
        self.assertEqual(len(pairs), 1)
        self.assertGreaterEqual(pairs[0].similarity, 0.6)
        self.assertEqual(store.find_duplicates(threshold=0.99), [])

    def test_find_duplicates_invalid_threshold(self):
        with self.assertRaises(ValueError):
            MemoryStore().find_duplicates(threshold=1.5)

    def test_consolidate_merges_and_keeps_more_important(self):
        store = MemoryStore()
        keep = store.add(
            "Maya prefers flat white coffee in the morning",
            tags=["drink"],
            importance=0.9,
            timestamp=NOW - 10 * DAY,
        )
        drop = store.add(
            "Maya prefers flat white coffee every morning",
            tags=["maya"],
            importance=0.4,
            timestamp=NOW - 1 * DAY,
        )
        merges = store.consolidate(threshold=0.6)
        self.assertEqual(merges, [(keep.id, drop.id)])
        self.assertEqual(len(store), 1)
        survivor = store.get(keep.id)
        self.assertEqual(sorted(survivor.tags), ["drink", "maya"])
        self.assertEqual(survivor.importance, 0.9)
        self.assertEqual(survivor.timestamp, NOW - 1 * DAY)  # max timestamp
        self.assertEqual(survivor.metadata["merged_from"], [drop.id])

    def test_consolidate_pinned_survives(self):
        store = MemoryStore()
        pinned = store.add(
            "Omar is allergic to shellfish always",
            importance=0.2,
            timestamp=NOW,
            pinned=True,
        )
        store.add("Omar is allergic to shellfish", importance=0.9, timestamp=NOW)
        store.consolidate(threshold=0.6)
        self.assertIn(pinned.id, store)
        self.assertTrue(store.get(pinned.id).pinned)
        self.assertEqual(store.get(pinned.id).importance, 0.9)  # max taken

    def test_consolidate_no_duplicates_is_noop(self):
        store = make_store()
        self.assertEqual(store.consolidate(threshold=0.95), [])
        self.assertEqual(len(store), 3)

    def test_consolidate_chain_of_three(self):
        store = MemoryStore()
        for suffix in ("daily", "often", "always"):
            store.add(f"team standup happens at nine {suffix}", timestamp=NOW)
        merges = store.consolidate(threshold=0.6)
        self.assertEqual(len(store), 1)
        self.assertEqual(len(merges), 2)


class TestEvictionForgetting(unittest.TestCase):
    def test_capacity_evicts_lowest_utility(self):
        store = MemoryStore(capacity=2)
        store.add("important old fact", importance=0.9, timestamp=NOW - 5 * DAY, now=NOW)
        store.add("trivial recent note", importance=0.05, timestamp=NOW, now=NOW)
        store.add("medium fact here", importance=0.5, timestamp=NOW, now=NOW)
        self.assertEqual(len(store), 2)
        texts = [m.text for m in store.all()]
        self.assertNotIn("trivial recent note", texts)

    def test_pinned_never_evicted(self):
        store = MemoryStore(capacity=1)
        pinned = store.add(
            "pinned fact", importance=0.01, timestamp=NOW - 365 * DAY,
            pinned=True, now=NOW,
        )
        store.add("new shiny fact", importance=0.9, timestamp=NOW, now=NOW)
        self.assertIn(pinned.id, store)
        self.assertEqual(len(store), 1)

    def test_all_pinned_stays_over_capacity(self):
        store = MemoryStore(capacity=1)
        store.add("pinned one", pinned=True, timestamp=NOW, now=NOW)
        store.add("pinned two", pinned=True, timestamp=NOW, now=NOW)
        self.assertEqual(len(store), 2)
        self.assertTrue(store.stats(now=NOW)["over_capacity"])

    def test_no_capacity_no_eviction(self):
        store = MemoryStore()
        for i in range(20):
            store.add(f"fact number {i}", importance=0.01, timestamp=NOW)
        self.assertEqual(len(store), 20)
        self.assertEqual(store.enforce_capacity(now=NOW), [])

    def test_enforce_capacity_returns_evicted(self):
        store = MemoryStore()
        store.add("low utility note", importance=0.01, timestamp=NOW - 90 * DAY)
        store.add("high utility note", importance=0.9, timestamp=NOW)
        store.capacity = 1
        evicted = store.enforce_capacity(now=NOW)
        self.assertEqual([m.text for m in evicted], ["low utility note"])

    def test_prune_below_utility_floor_keeps_pinned(self):
        store = MemoryStore(half_life_days=30)
        store.add("stale trivial", importance=0.1, timestamp=NOW - 90 * DAY)
        store.add("stale pinned", importance=0.1, timestamp=NOW - 90 * DAY, pinned=True)
        store.add("fresh important", importance=0.9, timestamp=NOW)
        pruned = store.prune(min_utility=0.05, now=NOW)
        self.assertEqual([m.text for m in pruned], ["stale trivial"])
        self.assertEqual(len(store), 2)


class TestPersistence(unittest.TestCase):
    def test_save_load_round_trip(self):
        store = make_store()
        store.recall("Maya morning", k=1, now=NOW)  # access counts persist too
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.jsonl"
            store.save(path)
            loaded = MemoryStore.load(path)
        self.assertEqual(len(loaded), 3)
        for original, clone in zip(store.all(), loaded.all()):
            self.assertEqual(original.to_dict(), clone.to_dict())

    def test_save_creates_parent_dirs_and_jsonl_shape(self):
        store = make_store()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "dir" / "memory.jsonl"
            store.save(path)
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)
            for line in lines:
                record = json.loads(line)
                self.assertIn("text", record)
                self.assertIn("importance", record)

    def test_load_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.jsonl"
            path.write_text(
                '\n{"text": "one fact", "timestamp": 1}\n\n{"text": "two fact", "timestamp": 2}\n',
                encoding="utf-8",
            )
            self.assertEqual(len(MemoryStore.load(path)), 2)

    def test_load_malformed_line_names_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.jsonl"
            path.write_text('{"text": "ok", "timestamp": 1}\nnot json\n', encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                MemoryStore.load(path)
            self.assertIn(":2:", str(ctx.exception))

    def test_load_does_not_enforce_capacity_until_asked(self):
        store = make_store()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.jsonl"
            store.save(path)
            loaded = MemoryStore.load(path, capacity=1)
            self.assertEqual(len(loaded), 3)  # file is the record
            loaded.enforce_capacity(now=NOW)
            self.assertEqual(len(loaded), 1)

    def test_ids_continue_after_load(self):
        store = make_store()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.jsonl"
            store.save(path)
            loaded = MemoryStore.load(path)
            added = loaded.add("brand new fact", timestamp=NOW)
            self.assertEqual(added.id, "mem-0004")

    def test_empty_store_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.jsonl"
            MemoryStore().save(path)
            self.assertEqual(len(MemoryStore.load(path)), 0)


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_add_recall_list_stats_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "memory.jsonl")
            code, out, _ = self.run_cli(
                ["--store", path, "add", "Maya prefers flat white coffee",
                 "--tags", "drink,maya", "--importance", "0.9"]
            )
            self.assertEqual(code, 0)
            self.assertIn("added mem-0001", out)

            code, out, _ = self.run_cli(
                ["--store", path, "recall", "What coffee does Maya prefer?"]
            )
            self.assertEqual(code, 0)
            self.assertIn("score=", out)
            self.assertIn("lexical=", out)
            self.assertIn("flat white", out)

            code, out, _ = self.run_cli(["--store", path, "list"])
            self.assertEqual(code, 0)
            self.assertIn("tags=drink,maya", out)

            code, out, _ = self.run_cli(["--store", path, "stats"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["count"], 1)

    def test_recall_missing_store_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "missing.jsonl")
            code, _, err = self.run_cli(["--store", path, "recall", "anything"])
            self.assertEqual(code, 2)
            self.assertIn("store not found", err)

    def test_add_invalid_importance_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "memory.jsonl")
            code, _, err = self.run_cli(
                ["--store", path, "add", "fact", "--importance", "2"]
            )
            self.assertEqual(code, 2)
            self.assertIn("importance", err)

    def test_recall_no_match_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "memory.jsonl")
            self.run_cli(["--store", path, "add", "Maya likes coffee"])
            code, out, _ = self.run_cli(
                ["--store", path, "recall", "quantum chromodynamics"]
            )
            self.assertEqual(code, 0)
            self.assertIn("no memories matched", out)

    def test_recall_weights_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "memory.jsonl")
            self.run_cli(["--store", path, "add", "Maya likes coffee"])
            code, out, _ = self.run_cli(
                ["--store", path, "recall", "Maya coffee", "--weights", "1,0,0"]
            )
            self.assertEqual(code, 0)
            self.assertIn("score=1.000", out)
            code, _, err = self.run_cli(
                ["--store", path, "recall", "Maya coffee", "--weights", "1,0"]
            )
            self.assertEqual(code, 2)
            self.assertIn("three numbers", err)

    def test_benchmark_subcommand_json(self):
        code, out, _ = self.run_cli(["benchmark", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["memories"], 120)
        self.assertEqual(report["queries"], 40)
        self.assertIn("full", report["strategies"])


class TestBenchmark(unittest.TestCase):
    def test_dataset_shape(self):
        store, queries = build_dataset(seed=7)
        self.assertEqual(len(store), 120)
        self.assertEqual(len(queries), 40)
        for query in queries:
            self.assertIn(query.gold_id, store)

    def test_dataset_no_duplicate_texts(self):
        store, _ = build_dataset(seed=7)
        texts = [m.text for m in store.all()]
        self.assertEqual(len(texts), len(set(texts)))

    def test_benchmark_deterministic_quality(self):
        first = evaluate(seed=7, latency_repeats=1)
        second = evaluate(seed=7, latency_repeats=1)
        for name in first["strategies"]:
            for metric in ("recall@1", "recall@3", "mrr"):
                self.assertEqual(
                    first["strategies"][name][metric],
                    second["strategies"][name][metric],
                )

    def test_full_beats_baselines_on_recall_at_1(self):
        report = evaluate(seed=7, latency_repeats=1)
        strategies = report["strategies"]
        self.assertGreater(
            strategies["full"]["recall@1"], strategies["recency-only"]["recall@1"]
        )
        self.assertGreater(
            strategies["full"]["recall@1"], strategies["substring"]["recall@1"]
        )
        self.assertGreaterEqual(
            strategies["full"]["recall@3"], strategies["lexical-only"]["recall@3"]
        )

    def test_metrics_in_range(self):
        report = evaluate(seed=7, latency_repeats=1)
        for metrics in report["strategies"].values():
            for metric in ("recall@1", "recall@3", "mrr"):
                self.assertGreaterEqual(metrics[metric], 0.0)
                self.assertLessEqual(metrics[metric], 1.0)
            self.assertGreater(metrics["mean_latency_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
