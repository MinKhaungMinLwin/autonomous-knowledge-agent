"""Structured log of every decision: one JSON object per line in logs/udahub.jsonl.

Message texts are not logged. They are stored with the ticket in udahub.db.

Search it from the solution folder with any field:
    python -m agentic.logbook ticket_id=demo-1
    python -m agentic.logbook event=routed next_step=escalation
"""
import json
import logging
import sys
import threading
from datetime import datetime

from agentic import config

log = logging.getLogger(__name__)
_lock = threading.Lock()


def record(ticket_id: str | None, event: str, agent: str, **details) -> None:
    """Add one entry. Logging problems never interrupt a ticket."""
    entry = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "ticket_id": ticket_id, "event": event, "agent": agent, **details,
    }
    try:
        line = json.dumps(entry, ensure_ascii=False, default=str)
        with _lock:
            config.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with config.LOG_FILE.open("a", encoding="utf-8") as file:
                file.write(line + "\n")
    except Exception:
        log.exception("Could not write to the decision log")


def search_logs(**fields) -> list[dict]:
    """Entries where every given field has the given value, oldest first."""
    if not config.LOG_FILE.exists():
        return []
    found = []
    with config.LOG_FILE.open(encoding="utf-8") as file:
        for line in file:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue  # an interrupted write
            if all(str(entry.get(key)) == str(value) for key, value in fields.items()):
                found.append(entry)
    return found


if __name__ == "__main__":
    if any("=" not in argument for argument in sys.argv[1:]):
        sys.exit("Use field=value, for example: python -m agentic.logbook event=escalated")
    for match in search_logs(**dict(argument.split("=", 1) for argument in sys.argv[1:])):
        print(json.dumps(match, ensure_ascii=False))
