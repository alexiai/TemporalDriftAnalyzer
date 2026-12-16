"""log.jsonl: one JSON event per line. From it any result can be reconstructed (Accountability)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

LOG_KEYS = ("ts", "run_id", "node", "event", "name", "args", "result_preview", "tokens_in", "tokens_out",
            "duration_s")
EVENTS = {"human_rerun", "node_start", "node_end", "llm_call", "tool_call", "validation", "review", "human_decision", "error"}
PREVIEW_CHARS = 500


def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))


class RunLog:
    """Appends each event to the file at once, so an interrupted run still leaves its log."""

    def __init__(self, run_id: str, path: Path | None):
        self.run_id = run_id
        self.events: list[dict] = []
        self.path = None
        if path is None:
            return
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def log(self, node: str, event: str, *, name: str | None = None, args=None, result=None,
            tokens_in: int | None = None, tokens_out: int | None = None, duration_s: float | None = None) -> dict:
        if event not in EVENTS:
            raise ValueError(f"unknown event {event!r}")
        preview = None
        if result is not None:
            preview = (result if isinstance(result, str) else json.dumps(result, default=str))[:PREVIEW_CHARS]
        e = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "run_id": self.run_id,
             "node": node, "event": event, "name": name, "args": _jsonable(args) if args is not None else None,
             "result_preview": preview, "tokens_in": tokens_in, "tokens_out": tokens_out,
             "duration_s": round(duration_s, 3) if duration_s is not None else None}
        self.events.append(e)
        if self.path is None:
            return e
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(e) + "\n")
        return e

    def count(self, event: str) -> int:
        return sum(e["event"] == event for e in self.events)
