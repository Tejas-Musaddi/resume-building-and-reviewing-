"""Real-time empirical DSA performance benchmark comparing each module against an alternative."""

from __future__ import annotations

import time
from typing import Any, Sequence

from app.dsa.graph import SkillGraph
from app.dsa.hash_table import HashTable
from app.dsa.heap import MinHeap
from app.dsa.merge_sort import merge_sort
from app.dsa.queue import FIFOQueue
from app.dsa.trie import SkillTrie


def run_dsa_benchmarks(
    scored_candidates: Sequence[dict[str, Any]],
    trie: SkillTrie,
    graph: SkillGraph,
    skill_list: Sequence[str],
    scale_n: int = 1000,
    top_k: int = 10,
) -> dict[str, Any]:
    """Execute live timing and operation-count benchmarks for all 6 DSA structures."""
    results: list[dict[str, Any]] = []

    # Build a deterministic scaled candidate dataset from real scored candidates
    base = list(scored_candidates)
    if not base:
        base = [{"resume_id": f"RES-{i:03d}", "name": f"Candidate {i}", "raw_score": (i % 100) / 100.0, "features": {"skill_score": 0.5, "experience_score": 0.5, "education_score": 1.0}} for i in range(32)]

    scaled_candidates: list[dict[str, Any]] = []
    for i in range(scale_n):
        src = base[i % len(base)]
        # Small deterministic perturbation so scores vary realistically across N
        delta = ((i * 37) % 1000) * 1e-6
        scaled_candidates.append(
            {
                "resume_id": f"{src.get('resume_id', 'RES')}-{i}",
                "name": f"{src.get('name', 'Candidate')} #{i}",
                "raw_score": round(float(src.get("raw_score", 0.5)) - delta, 6),
                "features": src.get("features", {}),
            }
        )

    # 1. Min Heap Top-K vs Full Sort
    t0 = time.perf_counter()
    heap_top, heap_ops, _ = MinHeap.top_k_largest(
        scaled_candidates, k=top_k, key_fn=lambda c: c["raw_score"]
    )
    heap_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    full_sorted = sorted(scaled_candidates, key=lambda c: c["raw_score"], reverse=True)[:top_k]
    full_sort_ms = (time.perf_counter() - t0) * 1000.0
    assert len(heap_top) == len(full_sorted)

    results.append(
        {
            "id": "heap",
            "name": f"Min Heap Top-{top_k} Selection",
            "dataset_size": len(scaled_candidates),
            "operations": heap_ops,
            "execution_time_ms": round(heap_ms, 4),
            "complexity": f"O(n log k), k={top_k}",
            "alternative": "Full Sort + Slice (Timsort)",
            "alternative_time_ms": round(full_sort_ms, 4),
            "alternative_complexity": "O(n log n)",
            "space_complexity": "O(k)",
        }
    )

    # 2. Trie Prefix Search vs Linear Scan over taxonomy skills
    prefixes = ["py", "da", "ma", "po", "re", "ku", "ml", "te", "gr", "cl"] * 50
    all_skills = list(skill_list) or list(trie.unique_skills)

    t0 = time.perf_counter()
    trie_ops = 0
    for p in prefixes:
        res = trie.autocomplete(p, limit=10)
        trie_ops += res["operations"]
    trie_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    linear_ops = 0
    for p in prefixes:
        matches: list[str] = []
        for sk in all_skills:
            linear_ops += 1
            if sk.startswith(p):
                matches.append(sk)
                if len(matches) >= 10:
                    break
    linear_trie_ms = (time.perf_counter() - t0) * 1000.0

    results.append(
        {
            "id": "trie",
            "name": "Trie Prefix Autocomplete (500 queries)",
            "dataset_size": trie.surface_forms_count,
            "operations": trie_ops,
            "execution_time_ms": round(trie_ms, 4),
            "complexity": "O(L + m)",
            "alternative": f"Linear List Prefix Scan ({linear_ops} checks)",
            "alternative_time_ms": round(linear_trie_ms, 4),
            "alternative_complexity": "O(N * L)",
            "space_complexity": "O(N * L)",
        }
    )

    # 3. Graph BFS vs DFS traversal
    seed_skill = "python" if "python" in graph.adj else next(iter(graph.adj.keys()), "")
    t0 = time.perf_counter()
    bfs_res = graph.bfs(seed_skill, max_depth=3)
    bfs_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dfs_res = graph.dfs(seed_skill, max_depth=3)
    dfs_ms = (time.perf_counter() - t0) * 1000.0

    results.append(
        {
            "id": "graph",
            "name": "Skill Graph BFS Traversal (depth=3)",
            "dataset_size": f"{len(graph.adj)}V / {graph.edge_count}E",
            "operations": bfs_res["operations"],
            "execution_time_ms": round(bfs_ms, 4),
            "complexity": "O(V + E)",
            "alternative": f"Graph DFS Traversal ({dfs_res['operations']} ops)",
            "alternative_time_ms": round(dfs_ms, 4),
            "alternative_complexity": "O(V + E)",
            "space_complexity": "O(V + E)",
        }
    )

    # 4. Custom Hash Table Lookup vs Linear Search
    ht = HashTable(initial_capacity=32)
    for item in scaled_candidates:
        ht.insert(item["resume_id"], item)
    lookup_keys = [scaled_candidates[i]["resume_id"] for i in range(0, len(scaled_candidates), 2)]

    t0 = time.perf_counter()
    ht_ops = 0
    for key in lookup_keys:
        ht.get(key)
        ht_ops += ht.last_operations
    ht_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    lin_search_ops = 0
    for key in lookup_keys:
        for item in scaled_candidates:
            lin_search_ops += 1
            if item["resume_id"].lower() == key.lower():
                break
    lin_search_ms = (time.perf_counter() - t0) * 1000.0

    results.append(
        {
            "id": "hash_table",
            "name": f"Custom Hash Table ({len(lookup_keys)} lookups)",
            "dataset_size": len(scaled_candidates),
            "operations": ht_ops,
            "execution_time_ms": round(ht_ms, 4),
            "complexity": "O(1) avg / O(n) worst",
            "alternative": f"Linear List Scan ({lin_search_ops} checks)",
            "alternative_time_ms": round(lin_search_ms, 4),
            "alternative_complexity": "O(n) per lookup",
            "space_complexity": "O(n)",
            "extra": ht.stats(),
        }
    )

    # 5. Manual Merge Sort vs Python Built-in sorted()
    t0 = time.perf_counter()
    _, ms_stats = merge_sort(scaled_candidates, key_fn=lambda c: c["raw_score"], reverse=True)
    merge_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = sorted(scaled_candidates, key=lambda c: c["raw_score"], reverse=True)
    builtin_ms = (time.perf_counter() - t0) * 1000.0

    results.append(
        {
            "id": "merge_sort",
            "name": "Manual Stable Merge Sort",
            "dataset_size": len(scaled_candidates),
            "operations": ms_stats["comparisons"] + ms_stats["writes"],
            "execution_time_ms": round(merge_ms, 4),
            "complexity": "O(n log n) best/avg/worst",
            "alternative": "Python Built-in Timsort (C)",
            "alternative_time_ms": round(builtin_ms, 4),
            "alternative_complexity": "O(n log n) worst / O(n) best",
            "space_complexity": "O(n)",
        }
    )

    # 6. Linked-list FIFO Queue vs Array list.pop(0)
    q = FIFOQueue()
    t0 = time.perf_counter()
    for item in scaled_candidates:
        q.enqueue(item["resume_id"])
    while not q.is_empty():
        q.dequeue()
    queue_ms = (time.perf_counter() - t0) * 1000.0

    arr_q: list[str] = []
    t0 = time.perf_counter()
    for item in scaled_candidates:
        arr_q.append(item["resume_id"])
    while arr_q:
        arr_q.pop(0)
    arr_q_ms = (time.perf_counter() - t0) * 1000.0

    results.append(
        {
            "id": "queue",
            "name": "Linked-List FIFO Queue (Enqueue+Dequeue)",
            "dataset_size": len(scaled_candidates),
            "operations": q.operations,
            "execution_time_ms": round(queue_ms, 4),
            "complexity": "O(1) enqueue / O(1) dequeue",
            "alternative": "Python list.pop(0) Shift Queue",
            "alternative_time_ms": round(arr_q_ms, 4),
            "alternative_complexity": "O(n) dequeue",
            "space_complexity": "O(n)",
        }
    )

    return {
        "scale_n": len(scaled_candidates),
        "top_k": top_k,
        "benchmarks": results,
    }
