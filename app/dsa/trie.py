"""Manual Trie (Prefix Tree) implementation for technical skill indexing and autocomplete."""

from __future__ import annotations

import re
from typing import Any, Mapping


class TrieNode:
    """Single character node inside the SkillTrie."""

    __slots__ = ("children", "is_end", "canonical_skill", "category", "surface_form")

    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.is_end: bool = False
        self.canonical_skill: str | None = None
        self.category: str | None = None
        self.surface_form: str | None = None


class SkillTrie:
    """Prefix Tree supporting O(L) insert/search and O(L + output) skill autocomplete."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self.node_count: int = 1
        self.unique_skills: set[str] = set()
        self.surface_forms_count: int = 0
        self.last_operations: int = 0

    @staticmethod
    def _normalize(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    def insert(
        self,
        term: str,
        canonical: str | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        """Insert a skill or alias into the Trie in O(L) time."""
        norm = self._normalize(term)
        canon = self._normalize(canonical) if canonical else norm
        ops = 0
        if not norm:
            self.last_operations = ops
            return {"inserted": False, "duplicate": False, "operations": ops}

        node = self.root
        for ch in norm:
            ops += 1
            if ch not in node.children:
                node.children[ch] = TrieNode()
                self.node_count += 1
            node = node.children[ch]

        is_duplicate = node.is_end and node.canonical_skill == canon
        if not node.is_end:
            self.surface_forms_count += 1
        node.is_end = True
        node.canonical_skill = canon
        node.category = category or node.category or "general"
        node.surface_form = norm
        self.unique_skills.add(canon)
        self.last_operations = ops
        return {
            "inserted": not is_duplicate,
            "duplicate": is_duplicate,
            "term": norm,
            "canonical": canon,
            "operations": ops,
        }

    def search(self, term: str) -> tuple[bool, str | None, int]:
        """Exact search in O(L) time. Returns (found, canonical_skill, operations)."""
        norm = self._normalize(term)
        ops = 0
        if not norm:
            self.last_operations = ops
            return False, None, ops

        node = self.root
        for ch in norm:
            ops += 1
            if ch not in node.children:
                self.last_operations = ops
                return False, None, ops
            node = node.children[ch]

        self.last_operations = ops
        return node.is_end, (node.canonical_skill if node.is_end else None), ops

    def autocomplete(self, prefix: str, limit: int = 10) -> dict[str, Any]:
        """Return deduplicated canonical skill suggestions matching prefix in O(L + k)."""
        norm = self._normalize(prefix)
        ops = 0
        node = self.root
        traversed_path: list[str] = []

        for ch in norm:
            ops += 1
            if ch not in node.children:
                self.last_operations = ops
                return {
                    "prefix": norm,
                    "matches": [],
                    "operations": ops,
                    "path": traversed_path,
                }
            traversed_path.append(ch)
            node = node.children[ch]

        seen_canonical: set[str] = set()
        matches: list[dict[str, str]] = []

        def _dfs(curr: TrieNode) -> None:
            nonlocal ops
            if len(matches) >= limit:
                return
            if curr.is_end and curr.canonical_skill and curr.canonical_skill not in seen_canonical:
                seen_canonical.add(curr.canonical_skill)
                matches.append(
                    {
                        "skill": curr.canonical_skill,
                        "matched_form": curr.surface_form or curr.canonical_skill,
                        "category": curr.category or "general",
                    }
                )
            for ch in sorted(curr.children.keys()):
                if len(matches) >= limit:
                    break
                ops += 1
                _dfs(curr.children[ch])

        _dfs(node)
        self.last_operations = ops
        return {
            "prefix": norm,
            "matches": matches,
            "operations": ops,
            "path": traversed_path,
        }

    def inspect_subtree(self, prefix: str = "", max_nodes: int = 24) -> list[dict[str, Any]]:
        """Collect bounded Trie nodes under prefix for UI tree visualization."""
        norm = self._normalize(prefix)
        node = self.root
        for ch in norm:
            if ch not in node.children:
                return []
            node = node.children[ch]

        nodes_out: list[dict[str, Any]] = []

        def _walk(curr: TrieNode, label: str, depth: int) -> None:
            if len(nodes_out) >= max_nodes:
                return
            nodes_out.append(
                {
                    "prefix": label or "ROOT",
                    "depth": depth,
                    "is_end": curr.is_end,
                    "canonical": curr.canonical_skill,
                    "children": sorted(curr.children.keys()),
                }
            )
            for ch in sorted(curr.children.keys()):
                if len(nodes_out) >= max_nodes:
                    break
                _walk(curr.children[ch], label + ch, depth + 1)

        _walk(node, norm, 0)
        return nodes_out

    @classmethod
    def from_taxonomy(cls, taxonomy: Mapping[str, Mapping[str, Any]]) -> "SkillTrie":
        """Build a SkillTrie populated with canonical skills and all known aliases."""
        trie = cls()
        for canonical, meta in taxonomy.items():
            category = str(meta.get("category", "general"))
            trie.insert(canonical, canonical=canonical, category=category)
            for alias in meta.get("aliases", []):
                trie.insert(str(alias), canonical=canonical, category=category)
        return trie
