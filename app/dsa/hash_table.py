"""Manual Hash Table with separate chaining, dynamic resizing, and collision metrics."""

from __future__ import annotations

from typing import Any, Iterator


class HashNode:
    """Singly-linked list node for separate chaining in HashTable buckets."""

    __slots__ = ("key", "value", "next")

    def __init__(self, key: str, value: Any, next_node: HashNode | None = None) -> None:
        self.key = key
        self.value = value
        self.next = next_node


class HashTable:
    """Custom Hash Table using polynomial rolling hash + separate chaining.

    Complexity:
    - Average Insert / Search / Delete: O(1) when load factor <= 0.75.
    - Worst-case Insert / Search / Delete: O(n) if all keys collide into one bucket.
    """

    def __init__(self, initial_capacity: int = 16, max_load_factor: float = 0.75) -> None:
        if initial_capacity < 4:
            initial_capacity = 4
        self._capacity: int = initial_capacity
        self._max_load_factor: float = max_load_factor
        self._buckets: list[HashNode | None] = [None] * self._capacity
        self._size: int = 0
        self.collision_count: int = 0
        self.resize_count: int = 0
        self.last_operations: int = 0

    def __len__(self) -> int:
        return self._size

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def load_factor(self) -> float:
        return self._size / self._capacity if self._capacity else 0.0

    @staticmethod
    def _normalize_key(key: str) -> str:
        return str(key).strip().lower()

    def _hash(self, key: str, capacity: int | None = None) -> int:
        """Compute deterministic polynomial rolling hash index."""
        cap = capacity if capacity is not None else self._capacity
        norm = self._normalize_key(key)
        h = 0
        for ch in norm:
            h = (h * 31 + ord(ch)) % cap
        return h

    def _resize(self, new_capacity: int) -> None:
        """Rehash all nodes into a larger bucket array in O(n) amortized time."""
        old_buckets = self._buckets
        self._capacity = new_capacity
        self._buckets = [None] * new_capacity
        self.resize_count += 1

        for head in old_buckets:
            curr = head
            while curr is not None:
                nxt = curr.next
                idx = self._hash(curr.key, new_capacity)
                curr.next = self._buckets[idx]
                self._buckets[idx] = curr
                curr = nxt

    def insert(self, key: str, value: Any) -> dict[str, Any]:
        """Insert or update (key, value) in O(1) average time (O(n) worst-case)."""
        norm_key = self._normalize_key(key)
        if not norm_key:
            raise ValueError("HashTable key cannot be empty.")

        if (self._size + 1) / self._capacity > self._max_load_factor:
            self._resize(self._capacity * 2)

        idx = self._hash(norm_key)
        ops = 1
        curr = self._buckets[idx]
        had_collision = curr is not None

        while curr is not None:
            ops += 1
            if curr.key == norm_key:
                curr.value = value
                self.last_operations = ops
                return {
                    "action": "updated",
                    "bucket": idx,
                    "collision": False,
                    "operations": ops,
                }
            curr = curr.next

        if had_collision:
            self.collision_count += 1

        self._buckets[idx] = HashNode(norm_key, value, self._buckets[idx])
        self._size += 1
        self.last_operations = ops
        return {
            "action": "inserted",
            "bucket": idx,
            "collision": had_collision,
            "operations": ops,
        }

    def get(self, key: str, default: Any = None) -> Any:
        """Lookup key in O(1) average time (O(n) worst-case)."""
        norm_key = self._normalize_key(key)
        if not norm_key:
            self.last_operations = 0
            return default
        idx = self._hash(norm_key)
        ops = 1
        curr = self._buckets[idx]
        while curr is not None:
            ops += 1
            if curr.key == norm_key:
                self.last_operations = ops
                return curr.value
            curr = curr.next
        self.last_operations = ops
        return default

    def contains(self, key: str) -> bool:
        sentinel = object()
        return self.get(key, sentinel) is not sentinel

    def delete(self, key: str) -> bool:
        """Delete key from its bucket chain in O(1) average time (O(n) worst-case)."""
        norm_key = self._normalize_key(key)
        if not norm_key:
            self.last_operations = 0
            return False
        idx = self._hash(norm_key)
        ops = 1
        prev: HashNode | None = None
        curr = self._buckets[idx]

        while curr is not None:
            ops += 1
            if curr.key == norm_key:
                if prev is None:
                    self._buckets[idx] = curr.next
                else:
                    prev.next = curr.next
                self._size -= 1
                self.last_operations = ops
                return True
            prev = curr
            curr = curr.next

        self.last_operations = ops
        return False

    def items(self) -> Iterator[tuple[str, Any]]:
        for head in self._buckets:
            curr = head
            while curr is not None:
                yield curr.key, curr.value
                curr = curr.next

    def keys(self) -> list[str]:
        return [k for k, _ in self.items()]

    def stats(self) -> dict[str, Any]:
        """Compute bucket distribution & collision metrics."""
        chain_lengths: list[int] = []
        non_empty = 0
        for head in self._buckets:
            length = 0
            curr = head
            while curr is not None:
                length += 1
                curr = curr.next
            if length > 0:
                non_empty += 1
            chain_lengths.append(length)

        return {
            "size": self._size,
            "capacity": self._capacity,
            "load_factor": round(self.load_factor, 4),
            "non_empty_buckets": non_empty,
            "collision_count": self.collision_count,
            "resize_count": self.resize_count,
            "max_chain_length": max(chain_lengths) if chain_lengths else 0,
        }

    def inspect_buckets(self, max_buckets: int = 32) -> list[dict[str, Any]]:
        """Return bucket chains for UI inspection."""
        out: list[dict[str, Any]] = []
        for idx, head in enumerate(self._buckets[:max_buckets]):
            chain: list[str] = []
            curr = head
            while curr is not None:
                chain.append(curr.key)
                curr = curr.next
            out.append({"bucket": idx, "length": len(chain), "keys": chain})
        return out
