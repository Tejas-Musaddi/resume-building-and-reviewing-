"""Manual stable Merge Sort implementation for candidate ranking and visualization."""

from __future__ import annotations

from typing import Any, Callable, Sequence


SORT_CRITERIA: dict[str, Callable[[dict[str, Any]], float]] = {
    "raw_score": lambda c: float(c.get("raw_score", 0.0)),
    "overall": lambda c: float(c.get("raw_score", 0.0)),
    "skill_score": lambda c: float(c.get("features", {}).get("skill_score", 0.0)),
    "experience_score": lambda c: float(c.get("features", {}).get("experience_score", 0.0)),
    "education_score": lambda c: float(c.get("features", {}).get("education_score", 0.0)),
}


def merge_sort(
    items: Sequence[Any],
    key_fn: Callable[[Any], Any],
    reverse: bool = True,
    record_steps: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Stable manual Merge Sort (O(n log n) best, average, and worst case).

    Stability guarantee: when two items have equal keys, the item from the left
    half is always placed before the item from the right half.
    """
    arr = list(items)
    stats = {"comparisons": 0, "writes": 0, "merges": 0}
    steps: list[dict[str, Any]] = []

    if len(arr) <= 1:
        return arr, {"comparisons": 0, "writes": 0, "merges": 0, "steps": steps}

    def _merge(left: list[Any], right: list[Any], depth: int, lo: int, mid: int, hi: int) -> list[Any]:
        merged: list[Any] = []
        i = 0
        j = 0
        n_l = len(left)
        n_r = len(right)

        while i < n_l and j < n_r:
            kl = key_fn(left[i])
            kr = key_fn(right[j])
            stats["comparisons"] += 1
            take_left = (kl >= kr) if reverse else (kl <= kr)
            if take_left:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                j += 1
            stats["writes"] += 1

        while i < n_l:
            merged.append(left[i])
            i += 1
            stats["writes"] += 1

        while j < n_r:
            merged.append(right[j])
            j += 1
            stats["writes"] += 1

        stats["merges"] += 1
        if record_steps and len(steps) < 40:
            steps.append(
                {
                    "merge_id": stats["merges"],
                    "depth": depth,
                    "range": [lo, hi],
                    "left_size": n_l,
                    "right_size": n_r,
                    "merged_preview": [
                        {
                            "name": x.get("name", str(x)) if isinstance(x, dict) else str(x),
                            "value": round(float(key_fn(x)), 4),
                        }
                        for x in merged[:12]
                    ],
                }
            )
        return merged

    def _sort(sub: list[Any], depth: int, lo: int) -> list[Any]:
        if len(sub) <= 1:
            return sub
        mid = len(sub) // 2
        left_sorted = _sort(sub[:mid], depth + 1, lo)
        right_sorted = _sort(sub[mid:], depth + 1, lo + mid)
        return _merge(left_sorted, right_sorted, depth, lo, lo + mid, lo + len(sub) - 1)

    sorted_arr = _sort(arr, 0, 0)
    return sorted_arr, {**stats, "steps": steps}


def sort_candidates(
    candidates: Sequence[dict[str, Any]],
    sort_by: str = "raw_score",
    reverse: bool = True,
    record_steps: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sort scored candidate records by the requested criterion using manual Merge Sort."""
    key_name = sort_by if sort_by in SORT_CRITERIA else "raw_score"
    key_fn = SORT_CRITERIA[key_name]
    return merge_sort(candidates, key_fn=key_fn, reverse=reverse, record_steps=record_steps)
