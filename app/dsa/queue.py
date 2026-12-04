"""Manual linked-list FIFO Queue for O(1) enqueue/dequeue resume processing."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Callable


class QueueNode:
    """Singly-linked node for FIFOQueue."""

    __slots__ = ("data", "next")

    def __init__(self, data: Any) -> None:
        self.data = data
        self.next: QueueNode | None = None


class FIFOQueue:
    """Linked-list FIFO queue with O(1) enqueue and O(1) dequeue."""

    def __init__(self) -> None:
        self._head: QueueNode | None = None
        self._tail: QueueNode | None = None
        self._size: int = 0
        self.operations: int = 0

    def __len__(self) -> int:
        return self._size

    def is_empty(self) -> bool:
        return self._size == 0

    def enqueue(self, item: Any) -> None:
        """Append item to tail in O(1) time."""
        node = QueueNode(item)
        if self._tail is None:
            self._head = node
            self._tail = node
        else:
            self._tail.next = node
            self._tail = node
        self._size += 1
        self.operations += 1

    def dequeue(self) -> Any | None:
        """Remove and return head item in O(1) time."""
        if self._head is None:
            return None
        node = self._head
        self._head = node.next
        if self._head is None:
            self._tail = None
        self._size -= 1
        self.operations += 1
        return node.data

    def peek(self) -> Any | None:
        return self._head.data if self._head is not None else None

    def to_list(self) -> list[Any]:
        items: list[Any] = []
        curr = self._head
        while curr is not None:
            items.append(curr.data)
            curr = curr.next
        return items


class ResumeProcessingQueue:
    """FIFO resume-processing pipeline with status tracking and duplicate prevention."""

    def __init__(self) -> None:
        self._queue = FIFOQueue()
        self._seen_hashes: set[str] = set()
        self._records: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []
        self.duplicate_rejections: int = 0
        self._seq: int = 0

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _fingerprint(text: str, filename: str) -> str:
        normalized = f"{filename.strip().lower()}::{text.strip()}"
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def enqueue_resume(
        self,
        candidate_name: str,
        text: str,
        current_role: str = "Uploaded Candidate",
        filename: str = "inline.txt",
        years_experience: float | None = None,
        education: str | None = None,
        allow_duplicate: bool = False,
    ) -> dict[str, Any]:
        """Enqueue a resume processing job in O(1) time unless duplicate."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Cannot enqueue empty resume text.")

        fp = self._fingerprint(cleaned_text, filename)
        if not allow_duplicate and fp in self._seen_hashes:
            self.duplicate_rejections += 1
            return {
                "enqueued": False,
                "duplicate": True,
                "fingerprint": fp,
                "message": "Duplicate resume submission prevented.",
            }

        self._seq += 1
        job_id = f"RQ-{self._seq:04d}"
        record: dict[str, Any] = {
            "queue_id": job_id,
            "fingerprint": fp,
            "candidate_name": candidate_name.strip() or f"Candidate {self._seq}",
            "current_role": current_role.strip() or "Uploaded Candidate",
            "filename": filename,
            "text": cleaned_text,
            "years_experience": years_experience,
            "education": education,
            "status": "pending",
            "resume_id": None,
            "skills_extracted": 0,
            "error": None,
            "enqueued_at": self._utc_now(),
            "completed_at": None,
        }
        self._seen_hashes.add(fp)
        self._records[job_id] = record
        self._order.append(job_id)
        self._queue.enqueue(job_id)
        return {"enqueued": True, "duplicate": False, "item": self._public_record(record)}

    def mark_completed_external(self, queue_id: str, resume_id: str, skills_count: int) -> dict[str, Any] | None:
        """Mark an item completed after inline synchronous processing."""
        # Pop if it is still at the head so queue remains consistent
        if self._queue.peek() == queue_id:
            self._queue.dequeue()
        rec = self._records.get(queue_id)
        if rec is None:
            return None
        rec["status"] = "completed"
        rec["resume_id"] = resume_id
        rec["skills_extracted"] = skills_count
        rec["completed_at"] = self._utc_now()
        return self._public_record(rec)

    def process_next(self, processor_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any] | None:
        """Dequeue the oldest pending resume in O(1) and process it."""
        while not self._queue.is_empty():
            queue_id = self._queue.dequeue()
            if queue_id is None:
                return None
            rec = self._records.get(queue_id)
            if rec is None or rec["status"] != "pending":
                continue

            rec["status"] = "processing"
            try:
                resume = processor_fn(rec)
                rec["status"] = "completed"
                rec["resume_id"] = resume.get("id")
                rec["skills_extracted"] = len(resume.get("skills", []))
            except Exception as exc:
                rec["status"] = "failed"
                rec["error"] = str(exc)
            rec["completed_at"] = self._utc_now()
            return self._public_record(rec)
        return None

    def process_all(self, processor_fn: Callable[[dict[str, Any]], dict[str, Any]]) -> list[dict[str, Any]]:
        """Process all pending items in strict FIFO submission order."""
        processed: list[dict[str, Any]] = []
        while not self._queue.is_empty():
            res = self.process_next(processor_fn)
            if res is not None:
                processed.append(res)
        return processed

    def _public_record(self, rec: dict[str, Any]) -> dict[str, Any]:
        return {
            "queue_id": rec["queue_id"],
            "candidate_name": rec["candidate_name"],
            "current_role": rec["current_role"],
            "filename": rec["filename"],
            "status": rec["status"],
            "resume_id": rec["resume_id"],
            "skills_extracted": rec["skills_extracted"],
            "error": rec["error"],
            "enqueued_at": rec["enqueued_at"],
            "completed_at": rec["completed_at"],
        }

    def snapshot(self) -> dict[str, Any]:
        items = [self._public_record(self._records[qid]) for qid in self._order]
        return {
            "pending_count": len(self._queue),
            "total_enqueued": len(self._order),
            "completed_count": sum(1 for x in items if x["status"] == "completed"),
            "failed_count": sum(1 for x in items if x["status"] == "failed"),
            "duplicate_rejections": self.duplicate_rejections,
            "operations": self._queue.operations,
            "items": list(reversed(items[-25:])),  # Most recent first for display
            "fifo_order": self._queue.to_list(),
        }
