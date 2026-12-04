"""Manual Min Heap (Priority Queue) implementation for Top-K candidate selection."""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence


class MinHeap:
    """Array-backed binary Min Heap supporting O(log n) insert/delete and O(n log k) Top-K."""

    def __init__(self) -> None:
        # Each entry is (primary_key, tie_breaker, payload)
        # tie_breaker ensures deterministic ordering without comparing payload dicts.
        self._heap: list[tuple[Any, int, Any]] = []
        self._seq: int = 0
        self.operations: int = 0

    def __len__(self) -> int:
        return len(self._heap)

    def is_empty(self) -> bool:
        return len(self._heap) == 0

    def reset_ops(self) -> None:
        self.operations = 0

    def peek(self) -> tuple[Any, Any] | None:
        """Return (key, payload) of the minimum root in O(1) time."""
        self.operations += 1
        if not self._heap:
            return None
        key, _, payload = self._heap[0]
        return key, payload

    def _sift_up(self, idx: int) -> None:
        while idx > 0:
            parent = (idx - 1) // 2
            self.operations += 1
            if self._heap[idx] < self._heap[parent]:
                self._heap[idx], self._heap[parent] = self._heap[parent], self._heap[idx]
                self.operations += 1
                idx = parent
            else:
                break

    def _sift_down(self, idx: int) -> None:
        n = len(self._heap)
        while True:
            smallest = idx
            left = 2 * idx + 1
            right = 2 * idx + 2

            if left < n:
                self.operations += 1
                if self._heap[left] < self._heap[smallest]:
                    smallest = left
            if right < n:
                self.operations += 1
                if self._heap[right] < self._heap[smallest]:
                    smallest = right

            if smallest != idx:
                self._heap[idx], self._heap[smallest] = self._heap[smallest], self._heap[idx]
                self.operations += 1
                idx = smallest
            else:
                break

    def push(self, key: Any, payload: Any) -> None:
        """Insert (key, payload) into the heap in O(log n) time."""
        self._seq += 1
        self._heap.append((key, -self._seq, payload))
        self.operations += 1
        self._sift_up(len(self._heap) - 1)

    def pop(self) -> tuple[Any, Any] | None:
        """Remove and return the minimum (key, payload) in O(log n) time."""
        if not self._heap:
            return None
        root_key, _, root_payload = self._heap[0]
        last = self._heap.pop()
        self.operations += 1
        if self._heap:
            self._heap[0] = last
            self._sift_down(0)
        return root_key, root_payload

    def delete(self, match_fn: Callable[[Any], bool]) -> bool:
        """Delete the first item satisfying match_fn in O(n) search + O(log n) re-heapify."""
        target_idx = -1
        for i, (_, _, payload) in enumerate(self._heap):
            self.operations += 1
            if match_fn(payload):
                target_idx = i
                break
        if target_idx == -1:
            return False

        last = self._heap.pop()
        self.operations += 1
        if target_idx < len(self._heap):
            self._heap[target_idx] = last
            self._sift_up(target_idx)
            self._sift_down(target_idx)
        return True

    def heapify(self, entries: Iterable[tuple[Any, Any]]) -> None:
        """Build a valid Min Heap in O(n) time using bottom-up Floyd heapify."""
        self._heap = []
        for key, payload in entries:
            self._seq += 1
            self._heap.append((key, -self._seq, payload))
            self.operations += 1
        n = len(self._heap)
        for idx in range((n // 2) - 1, -1, -1):
            self._sift_down(idx)

    def replace_root(self, key: Any, payload: Any) -> tuple[Any, Any] | None:
        """Replace root and sift down in one O(log n) pass."""
        if not self._heap:
            self.push(key, payload)
            return None
        old_key, _, old_payload = self._heap[0]
        self._seq += 1
        self._heap[0] = (key, -self._seq, payload)
        self.operations += 1
        self._sift_down(0)
        return old_key, old_payload

    def as_array(self) -> list[tuple[Any, Any]]:
        """Return heap elements in level-order array representation."""
        return [(k, p) for k, _, p in self._heap]

    @classmethod
    def top_k_largest(
        cls,
        items: Sequence[Any],
        k: int,
        key_fn: Callable[[Any], Any],
        record_trace: bool = False,
    ) -> tuple[list[Any], int, list[dict[str, Any]]]:
        """Select Top-K largest items in O(n log k) time using a bounded Min Heap.

        Returns:
            (top_k_descending, total_operations, trace_steps)
        """
        if k <= 0 or not items:
            return [], 0, []

        k_eff = min(k, len(items))
        heap = cls()
        trace: list[dict[str, Any]] = []

        for idx, item in enumerate(items):
            score = key_fn(item)
            if len(heap) < k_eff:
                heap.push(score, item)
                if record_trace:
                    trace.append(
                        {
                            "step": idx + 1,
                            "action": "push",
                            "candidate": getattr(item, "get", lambda *_: str(item))("name", str(item)),
                            "score": score,
                            "heap_size": len(heap),
                            "root_min": heap.peek()[0] if heap.peek() else None,  # type: ignore[index]
                        }
                    )
            else:
                root = heap.peek()
                assert root is not None
                if score > root[0]:
                    evicted = heap.replace_root(score, item)
                    if record_trace:
                        evicted_name = (
                            evicted[1].get("name", str(evicted[1]))
                            if evicted and isinstance(evicted[1], dict)
                            else ""
                        )
                        trace.append(
                            {
                                "step": idx + 1,
                                "action": "replace_min",
                                "candidate": item.get("name", str(item)) if isinstance(item, dict) else str(item),
                                "score": score,
                                "evicted": evicted_name,
                                "evicted_score": evicted[0] if evicted else None,
                                "heap_size": len(heap),
                                "root_min": heap.peek()[0] if heap.peek() else None,  # type: ignore[index]
                            }
                        )
                elif record_trace:
                    trace.append(
                        {
                            "step": idx + 1,
                            "action": "skip",
                            "candidate": item.get("name", str(item)) if isinstance(item, dict) else str(item),
                            "score": score,
                            "heap_size": len(heap),
                            "root_min": root[0],
                        }
                    )

        # Pop from min heap gives ascending order -> reverse for descending Top-K
        ascending: list[Any] = []
        while not heap.is_empty():
            popped = heap.pop()
            if popped is not None:
                ascending.append(popped[1])
        ascending.reverse()
        return ascending, heap.operations, trace
