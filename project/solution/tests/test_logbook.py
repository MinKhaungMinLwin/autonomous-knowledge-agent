import json

import pytest

from agentic import config
from agentic.logbook import record, search_logs


@pytest.fixture(autouse=True)
def log_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "logs/test.jsonl")
    return config.LOG_FILE


def test_one_json_object_per_line(log_file):
    record("t1", "routed", "supervisor", rule=4, reason="Não\nstarted")
    entry = json.loads(log_file.read_text(encoding="utf-8"))
    assert {"timestamp", "ticket_id", "event", "agent", "rule", "reason"} == set(entry)


def test_search_by_any_fields():
    assert search_logs() == []
    record("t1", "routed", "supervisor", rule=4)
    record("t1", "escalated", "escalation")
    record("t2", "routed", "supervisor", rule=12)
    assert len(search_logs(ticket_id="t1")) == 2
    assert [e["ticket_id"] for e in search_logs(event="routed", rule="4")] == ["t1"]  # text, as from the terminal


def test_damaged_line_is_skipped(log_file):
    record("t1", "routed", "supervisor")
    with log_file.open("a") as file:
        file.write('{"ticket_id": "t1", "ev')
    assert len(search_logs(ticket_id="t1")) == 1


def test_logging_problem_never_raises(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(config, "LOG_FILE", tmp_path / "file/impossible.jsonl")
    record("t1", "routed", "supervisor")
