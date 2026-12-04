"""Comprehensive unit tests for all custom DSA modules in app/dsa."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["DISABLE_PORTAL_PERSISTENCE"] = "1"

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import app

from app.dsa.benchmark import run_dsa_benchmarks
from app.dsa.graph import SkillGraph
from app.dsa.hash_table import HashTable
from app.dsa.heap import MinHeap
from app.dsa.merge_sort import merge_sort, sort_candidates
from app.dsa.queue import FIFOQueue, ResumeProcessingQueue
from app.dsa.trie import SkillTrie
from src.skill_taxonomy import RELATED_SKILLS, SKILL_TAXONOMY


class TestMinHeap(unittest.TestCase):
    def test_push_pop_heapify_delete_and_empty(self) -> None:
        h = MinHeap()
        self.assertIsNone(h.peek())
        self.assertIsNone(h.pop())

        for val in [0.42, 0.91, 0.15, 0.77, 0.63]:
            h.push(val, {"score": val})
        self.assertEqual(len(h), 5)
        self.assertEqual(h.peek()[0], 0.15)  # type: ignore[index]

        self.assertTrue(h.delete(lambda p: p["score"] == 0.15))
        self.assertFalse(h.delete(lambda p: p["score"] == 9.99))
        self.assertEqual(h.peek()[0], 0.42)  # type: ignore[index]

        h2 = MinHeap()
        h2.heapify([(0.8, "a"), (0.2, "b"), (0.5, "c"), (0.1, "d")])
        ordered = [h2.pop()[0] for _ in range(4)]  # type: ignore[index]
        self.assertEqual(ordered, [0.1, 0.2, 0.5, 0.8])

    def test_top_k_matches_full_sort_large_dataset(self) -> None:
        items = [{"name": f"C{i}", "score": ((i * 73) % 1000) / 1000.0} for i in range(1500)]
        top10, ops, trace = MinHeap.top_k_largest(items, k=10, key_fn=lambda x: x["score"], record_trace=True)
        expected = sorted([x["score"] for x in items], reverse=True)[:10]
        self.assertEqual([x["score"] for x in top10], expected)
        self.assertGreater(ops, 0)
        self.assertEqual(len(trace), 1500)
        self.assertEqual(MinHeap.top_k_largest([], k=5, key_fn=lambda x: x)[0], [])


class TestSkillTrie(unittest.TestCase):
    def test_insert_search_prefix_dedup_and_case(self) -> None:
        trie = SkillTrie.from_taxonomy(SKILL_TAXONOMY)
        found, canon, _ = trie.search("  K8S  ")
        self.assertTrue(found)
        self.assertEqual(canon, "kubernetes")

        res = trie.autocomplete("py", limit=10)
        skills = [m["skill"] for m in res["matches"]]
        self.assertIn("python", skills)
        self.assertIn("pytorch", skills)
        self.assertIn("pyspark", skills)

        dup = trie.insert("Python", canonical="python")
        self.assertTrue(dup["duplicate"])
        self.assertEqual(trie.autocomplete("zzzz_unknown")["matches"], [])


class TestSkillGraph(unittest.TestCase):
    def test_bfs_dfs_and_transferable_skills(self) -> None:
        g = SkillGraph.from_taxonomy(SKILL_TAXONOMY, RELATED_SKILLS)
        bfs_res = g.bfs("python", max_depth=2)
        dfs_res = g.dfs("python", max_depth=2)
        self.assertTrue(bfs_res["found"])
        self.assertTrue(dfs_res["found"])
        self.assertEqual(bfs_res["visited"][0]["skill"], "python")
        self.assertEqual(dfs_res["visited"][0]["skill"], "python")

        recs = g.recommend_transferable_skills(
            missing_skills=["kubernetes", "gcp"],
            candidate_skills=["docker", "aws"],
            max_depth=2,
        )
        mapped = {r["missing_skill"]: r["candidate_has"] for r in recs}
        self.assertEqual(mapped.get("kubernetes"), "docker")
        self.assertEqual(mapped.get("gcp"), "aws")


class TestCustomHashTable(unittest.TestCase):
    def test_insert_lookup_delete_collisions_and_resize(self) -> None:
        ht = HashTable(initial_capacity=4, max_load_factor=0.75)
        for i in range(120):
            ht.insert(f"RES-{i:03d}", {"id": f"RES-{i:03d}", "idx": i})

        self.assertEqual(len(ht), 120)
        self.assertGreater(ht.resize_count, 0)
        self.assertGreater(ht.collision_count, 0)
        self.assertEqual(ht.get("res-042")["idx"], 42)
        self.assertTrue(ht.contains("RES-119"))
        self.assertTrue(ht.delete("RES-042"))
        self.assertIsNone(ht.get("RES-042"))
        self.assertFalse(ht.delete("RES-999"))

        # Test explicit collision chain handling on same capacity
        ht_col = HashTable(initial_capacity=4, max_load_factor=10.0)
        for ch in ["a", "e", "i", "m", "q"]:
            ht_col.insert(ch, ch.upper())
        self.assertEqual(ht_col.get("e"), "E")
        self.assertTrue(ht_col.delete("i"))
        self.assertIsNone(ht_col.get("i"))
        self.assertEqual(ht_col.get("q"), "Q")


class TestManualMergeSort(unittest.TestCase):
    def test_stability_and_criteria_sorting(self) -> None:
        items = [
            {"name": "First", "raw_score": 0.80, "features": {"skill_score": 0.5, "experience_score": 1.0, "education_score": 0.6}},
            {"name": "Second", "raw_score": 0.80, "features": {"skill_score": 0.9, "experience_score": 0.5, "education_score": 1.0}},
            {"name": "Third", "raw_score": 0.95, "features": {"skill_score": 0.7, "experience_score": 0.8, "education_score": 1.0}},
        ]
        sorted_overall, _ = sort_candidates(items, sort_by="raw_score", reverse=True)
        self.assertEqual([x["name"] for x in sorted_overall], ["Third", "First", "Second"])

        sorted_skill, stats = sort_candidates(items, sort_by="skill_score", reverse=True, record_steps=True)
        self.assertEqual([x["name"] for x in sorted_skill], ["Second", "Third", "First"])
        self.assertGreater(len(stats["steps"]), 0)

        # Large dataset parity against Python sorted()
        big = [{"val": ((i * 97) % 500) / 500.0, "id": i} for i in range(1200)]
        manual_res, _ = merge_sort(big, key_fn=lambda x: x["val"], reverse=True)
        builtin_res = sorted(big, key=lambda x: x["val"], reverse=True)
        self.assertEqual([x["id"] for x in manual_res], [x["id"] for x in builtin_res])


class TestQueueAndBenchmarks(unittest.TestCase):
    def test_fifo_queue_and_duplicate_prevention(self) -> None:
        q = FIFOQueue()
        q.enqueue("A")
        q.enqueue("B")
        self.assertEqual(q.dequeue(), "A")
        self.assertEqual(q.dequeue(), "B")
        self.assertIsNone(q.dequeue())

        rq = ResumeProcessingQueue()
        r1 = rq.enqueue_resume("Alice", "Python FastAPI SQL 3 years", filename="alice.txt")
        self.assertTrue(r1["enqueued"])
        dup = rq.enqueue_resume("Alice", "Python FastAPI SQL 3 years", filename="alice.txt")
        self.assertFalse(dup["enqueued"])
        self.assertTrue(dup["duplicate"])

        r2 = rq.enqueue_resume("Bob", "React TypeScript CSS 2 years", filename="bob.txt")
        self.assertTrue(r2["enqueued"])

        order: list[str] = []
        done = rq.process_all(lambda rec: order.append(rec["candidate_name"]) or {"id": "RES-X", "skills": ["python"]})
        self.assertEqual(order, ["Alice", "Bob"])
        self.assertEqual(len(done), 2)
        self.assertEqual(done[0]["status"], "completed")

    def test_benchmark_runner_produces_real_timings(self) -> None:
        trie = SkillTrie.from_taxonomy(SKILL_TAXONOMY)
        graph = SkillGraph.from_taxonomy(SKILL_TAXONOMY, RELATED_SKILLS)
        bench = run_dsa_benchmarks([], trie, graph, list(SKILL_TAXONOMY.keys()), scale_n=200, top_k=5)
        self.assertEqual(len(bench["benchmarks"]), 6)
        for entry in bench["benchmarks"]:
            self.assertGreaterEqual(entry["execution_time_ms"], 0.0)
            self.assertGreater(entry["operations"], 0)


class TestDSAEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_trie_graph_heap_merge_hash_queue_and_benchmark_endpoints(self) -> None:
        # Trie autocomplete & insert
        t_res = self.client.get("/api/dsa/trie/autocomplete?prefix=py&limit=5")
        self.assertEqual(t_res.status_code, 200)
        self.assertTrue(any(m["skill"] == "python" for m in t_res.json()["matches"]))

        ins = self.client.post("/api/dsa/trie/insert", json={"term": "langgraph", "category": "ml_ai"})
        self.assertEqual(ins.status_code, 200)
        self.assertTrue(ins.json()["inserted"])

        # Graph BFS/DFS & recommend
        g_bfs = self.client.get("/api/dsa/graph/explore?skill=python&method=bfs&depth=2")
        g_dfs = self.client.get("/api/dsa/graph/explore?skill=python&method=dfs&depth=2")
        self.assertEqual(g_bfs.status_code, 200)
        self.assertEqual(g_dfs.status_code, 200)
        self.assertTrue(g_bfs.json()["found"])
        rec = self.client.post(
            "/api/dsa/graph/recommend",
            json={"missing_skills": ["kubernetes"], "candidate_skills": ["docker"], "max_depth": 2},
        )
        self.assertEqual(rec.status_code, 200)
        self.assertEqual(rec.json()["recommendations"][0]["candidate_has"], "docker")

        # Heap Top-K trace & Merge Sort trace
        heap_res = self.client.get("/api/dsa/heap/trace?job_id=JOB-001&k=5")
        self.assertEqual(heap_res.status_code, 200)
        self.assertEqual(len(heap_res.json()["top_k"]), 5)

        ms_res = self.client.get("/api/dsa/merge-sort/trace?job_id=JOB-001&sort_by=skill_score")
        self.assertEqual(ms_res.status_code, 200)
        self.assertGreater(ms_res.json()["comparisons"], 0)

        # Rank endpoint with sort_by and top_k
        ranked = self.client.post("/api/rank", json={"job_id": "JOB-001", "top_k": 5, "sort_by": "skill_score"})
        self.assertEqual(ranked.status_code, 200)
        self.assertEqual(len(ranked.json()["results"]), 5)
        self.assertEqual(ranked.json()["dsa_meta"]["method"], "manual_merge_sort")

        # HashTable O(1) lookup endpoint & ops
        r_get = self.client.get("/api/resumes/RES-001")
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(r_get.json()["resume"]["id"], "RES-001")

        ht_op = self.client.post("/api/dsa/hash-table/op", json={"action": "get", "key": "RES-002"})
        self.assertEqual(ht_op.status_code, 200)
        self.assertTrue(ht_op.json()["result"]["found"])

        # Queue enqueue + duplicate prevention + process
        q1 = self.client.post(
            "/api/dsa/queue/enqueue",
            json={"candidate_name": "Queue Test", "filename": "q_unique.txt", "text": "Python SQL Docker 3 years"},
        )
        self.assertEqual(q1.status_code, 200)
        self.assertTrue(q1.json()["enqueued"])
        q_dup = self.client.post(
            "/api/dsa/queue/enqueue",
            json={"candidate_name": "Queue Test", "filename": "q_unique.txt", "text": "Python SQL Docker 3 years"},
        )
        self.assertEqual(q_dup.status_code, 200)
        self.assertTrue(q_dup.json()["duplicate"])
        q_proc = self.client.post("/api/dsa/queue/process-all")
        self.assertEqual(q_proc.status_code, 200)
        self.assertGreaterEqual(q_proc.json()["processed_count"], 1)

        # Benchmark endpoint
        bench = self.client.get("/api/dsa/benchmark?scale_n=250&top_k=5")
        self.assertEqual(bench.status_code, 200)
        self.assertEqual(len(bench.json()["benchmarks"]), 6)


if __name__ == "__main__":
    unittest.main()
