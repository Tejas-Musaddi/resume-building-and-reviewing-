"""Explicit Adjacency-List Skill Graph with BFS, DFS, and transferable skill recommendations."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from app.dsa.queue import FIFOQueue


# Curated meaningful domain relationships supplementing RELATED_SKILLS
DOMAIN_SKILL_EDGES: tuple[tuple[str, str, float, str], ...] = (
    ("python", "pandas", 0.75, "ecosystem"),
    ("python", "scikit-learn", 0.72, "ecosystem"),
    ("python", "pytorch", 0.72, "ecosystem"),
    ("python", "fastapi", 0.75, "web_framework"),
    ("python", "airflow", 0.65, "orchestration"),
    ("pandas", "statistics", 0.6, "analytics"),
    ("pandas", "feature engineering", 0.68, "ml_pipeline"),
    ("scikit-learn", "feature engineering", 0.7, "ml_pipeline"),
    ("machine learning", "deep learning", 0.68, "subfield"),
    ("machine learning", "statistics", 0.65, "foundation"),
    ("deep learning", "computer vision", 0.7, "application"),
    ("deep learning", "nlp", 0.7, "application"),
    ("pytorch", "cuda", 0.62, "acceleration"),
    ("pytorch", "onnx", 0.65, "deployment"),
    ("computer vision", "opencv", 0.8, "tooling"),
    ("fastapi", "rest api", 0.82, "architecture"),
    ("fastapi", "microservices", 0.68, "architecture"),
    ("rest api", "graphql", 0.62, "api_design"),
    ("postgresql", "redis", 0.5, "data_layer"),
    ("docker", "ci/cd", 0.65, "devops"),
    ("docker", "mlops", 0.68, "deployment"),
    ("kubernetes", "terraform", 0.62, "infrastructure"),
    ("kubernetes", "mlops", 0.7, "serving"),
    ("aws", "terraform", 0.64, "cloud_iac"),
    ("mlops", "mlflow", 0.82, "experiment_tracking"),
    ("mlops", "prometheus", 0.6, "observability"),
    ("kafka", "apache spark", 0.72, "streaming"),
    ("airflow", "etl", 0.78, "pipeline"),
    ("dbt", "etl", 0.72, "transformation"),
    ("dbt", "bigquery", 0.68, "warehouse"),
    ("dbt", "snowflake", 0.68, "warehouse"),
    ("javascript", "typescript", 0.85, "superset"),
    ("javascript", "react", 0.82, "frontend_ui"),
    ("react", "html", 0.65, "web_core"),
    ("react", "css", 0.65, "web_core"),
    ("css", "tailwind css", 0.78, "styling"),
    ("statistics", "a/b testing", 0.8, "experimentation"),
    ("a/b testing", "product analytics", 0.72, "growth"),
    ("vector databases", "llm", 0.72, "rag"),
    ("information retrieval", "nlp", 0.68, "search"),
    ("git", "ci/cd", 0.66, "workflow"),
    ("git", "unit testing", 0.55, "engineering"),
)


class SkillGraph:
    """Weighted undirected Skill Relationship Graph stored as an adjacency list."""

    def __init__(self) -> None:
        # node -> list of (neighbor, weight, relation)
        self.adj: dict[str, list[tuple[str, float, str]]] = {}
        self.categories: dict[str, str] = {}
        self.edge_count: int = 0

    def add_node(self, skill: str, category: str = "general") -> None:
        key = skill.strip().lower()
        if not key:
            return
        if key not in self.adj:
            self.adj[key] = []
        if key not in self.categories or self.categories[key] == "general":
            self.categories[key] = category

    def add_edge(
        self,
        src: str,
        dst: str,
        weight: float = 0.6,
        relation: str = "related",
        bidirectional: bool = True,
    ) -> None:
        u = src.strip().lower()
        v = dst.strip().lower()
        if not u or not v or u == v:
            return
        self.add_node(u)
        self.add_node(v)

        if not any(nbr == v for nbr, _, _ in self.adj[u]):
            self.adj[u].append((v, round(float(weight), 4), relation))
            self.edge_count += 1
        if bidirectional and not any(nbr == u for nbr, _, _ in self.adj[v]):
            self.adj[v].append((u, round(float(weight), 4), relation))

    def neighbors(self, skill: str) -> list[tuple[str, float, str]]:
        key = skill.strip().lower()
        return sorted(self.adj.get(key, []), key=lambda x: x[1], reverse=True)

    def bfs(self, start_skill: str, max_depth: int = 2) -> dict[str, Any]:
        """Breadth-First Search traversal from start_skill in O(V + E) time."""
        start = start_skill.strip().lower()
        if start not in self.adj:
            return {"start": start, "found": False, "visited": [], "edges": [], "operations": 0}

        queue = FIFOQueue()
        visited_dist: dict[str, int] = {start: 0}
        order: list[dict[str, Any]] = []
        traversed_edges: list[dict[str, Any]] = []
        ops = 1
        queue.enqueue((start, 0, 1.0, None))

        while not queue.is_empty():
            item = queue.dequeue()
            if item is None:
                break
            curr, depth, path_weight, parent = item
            ops += 1
            order.append(
                {
                    "skill": curr,
                    "category": self.categories.get(curr, "general"),
                    "depth": depth,
                    "path_weight": round(path_weight, 4),
                    "parent": parent,
                }
            )
            if depth >= max_depth:
                continue

            for nbr, w, rel in self.neighbors(curr):
                ops += 1
                if nbr not in visited_dist:
                    visited_dist[nbr] = depth + 1
                    traversed_edges.append(
                        {"source": curr, "target": nbr, "weight": w, "relation": rel}
                    )
                    queue.enqueue((nbr, depth + 1, path_weight * w, curr))

        return {
            "start": start,
            "found": True,
            "method": "bfs",
            "visited": order,
            "edges": traversed_edges,
            "operations": ops,
        }

    def dfs(self, start_skill: str, max_depth: int = 2) -> dict[str, Any]:
        """Depth-First Search traversal from start_skill in O(V + E) time."""
        start = start_skill.strip().lower()
        if start not in self.adj:
            return {"start": start, "found": False, "visited": [], "edges": [], "operations": 0}

        visited: set[str] = set()
        order: list[dict[str, Any]] = []
        traversed_edges: list[dict[str, Any]] = []
        ops = 0

        def _visit(curr: str, depth: int, path_weight: float, parent: str | None) -> None:
            nonlocal ops
            visited.add(curr)
            ops += 1
            order.append(
                {
                    "skill": curr,
                    "category": self.categories.get(curr, "general"),
                    "depth": depth,
                    "path_weight": round(path_weight, 4),
                    "parent": parent,
                }
            )
            if depth >= max_depth:
                return
            for nbr, w, rel in self.neighbors(curr):
                ops += 1
                if nbr not in visited:
                    traversed_edges.append(
                        {"source": curr, "target": nbr, "weight": w, "relation": rel}
                    )
                    _visit(nbr, depth + 1, path_weight * w, curr)

        _visit(start, 0, 1.0, None)
        return {
            "start": start,
            "found": True,
            "method": "dfs",
            "visited": order,
            "edges": traversed_edges,
            "operations": ops,
        }

    def recommend_transferable_skills(
        self,
        missing_skills: Iterable[str],
        candidate_skills: Iterable[str],
        max_depth: int = 2,
    ) -> list[dict[str, Any]]:
        """Use BFS over the SkillGraph to find transferable candidate skills for missing JD requirements."""
        cand_set = {s.strip().lower() for s in candidate_skills if s.strip()}
        recommendations: list[dict[str, Any]] = []

        for missing in missing_skills:
            m_key = missing.strip().lower()
            if not m_key or m_key in cand_set or m_key not in self.adj:
                continue

            bfs_res = self.bfs(m_key, max_depth=max_depth)
            best_bridge: dict[str, Any] | None = None
            for node in bfs_res["visited"]:
                if node["depth"] == 0:
                    continue
                if node["skill"] in cand_set:
                    if best_bridge is None or node["path_weight"] > best_bridge["transfer_score"]:
                        best_bridge = {
                            "missing_skill": m_key,
                            "candidate_has": node["skill"],
                            "hops": node["depth"],
                            "transfer_score": node["path_weight"],
                            "via": node["parent"] if node["depth"] > 1 else None,
                        }
            if best_bridge is not None:
                recommendations.append(best_bridge)

        recommendations.sort(key=lambda r: r["transfer_score"], reverse=True)
        return recommendations

    def export_subgraph(self, start_skill: str, method: str = "bfs", max_depth: int = 2) -> dict[str, Any]:
        """Return nodes & edges around start_skill ready for interactive SVG graph rendering."""
        res = self.dfs(start_skill, max_depth=max_depth) if method == "dfs" else self.bfs(start_skill, max_depth=max_depth)
        if not res["found"]:
            return res

        node_names = {n["skill"] for n in res["visited"]}
        all_edges: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for u in node_names:
            for v, w, rel in self.adj.get(u, []):
                if v in node_names:
                    pair = (u, v) if u < v else (v, u)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        all_edges.append({"source": u, "target": v, "weight": w, "relation": rel})

        res["subgraph_edges"] = all_edges
        res["total_nodes"] = len(self.adj)
        res["total_edges"] = self.edge_count
        return res

    @classmethod
    def from_taxonomy(
        cls,
        taxonomy: Mapping[str, Mapping[str, Any]],
        related_skills: Mapping[str, Mapping[str, float]],
    ) -> "SkillGraph":
        """Build SkillGraph from canonical taxonomy, RELATED_SKILLS, and domain edges."""
        graph = cls()
        for skill, meta in taxonomy.items():
            graph.add_node(skill, category=str(meta.get("category", "general")))

        for src, neighbors in related_skills.items():
            for dst, weight in neighbors.items():
                graph.add_edge(src, dst, weight=weight, relation="semantic_neighbor", bidirectional=True)

        for src, dst, weight, rel in DOMAIN_SKILL_EDGES:
            graph.add_edge(src, dst, weight=weight, relation=rel, bidirectional=True)
        return graph
