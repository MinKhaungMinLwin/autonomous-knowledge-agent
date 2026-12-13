"""Runs notebooks 01 and 02 on a temporary copy and checks the databases they build."""
import json
import os
import shutil
from pathlib import Path

import nbformat
import pytest
from nbconvert.preprocessors import ExecutePreprocessor
from sqlalchemy import create_engine, inspect, text

# Run notebooks with this environment's kernel, even if another "python3" kernel is installed.
os.environ["JUPYTER_PREFER_ENV_PATH"] = "1"

SOLUTION = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("solution")
    shutil.copytree(SOLUTION / "data", root / "data", ignore=shutil.ignore_patterns("*.db", "__pycache__"))
    shutil.copy(SOLUTION / "utils.py", root)
    for name in ("01_external_db_setup.ipynb", "02_core_db_setup.ipynb"):
        notebook = nbformat.read(SOLUTION / name, as_version=4)
        ExecutePreprocessor(timeout=120, kernel_name="python3").preprocess(
            notebook, {"metadata": {"path": str(root)}}
        )
    return {
        "udahub": create_engine(f"sqlite:///{root}/data/core/udahub.db"),
        "cultpass": create_engine(f"sqlite:///{root}/data/external/cultpass.db"),
    }


def rows(engine, sql):
    with engine.connect() as connection:
        return connection.execute(text(sql)).all()


def test_udahub_has_required_tables(built):
    tables = set(inspect(built["udahub"]).get_table_names())
    assert {"accounts", "users", "tickets", "ticket_metadata", "ticket_messages", "knowledge"} <= tables


def test_every_article_is_loaded(built):
    source = (SOLUTION / "data/external/cultpass_articles.jsonl").read_text(encoding="utf-8").splitlines()
    stored = {title for (title,) in rows(built["udahub"], "select title from knowledge")}
    assert stored == {json.loads(line)["title"] for line in source}
    assert len(stored) >= 14


@pytest.mark.parametrize(
    "topic", ["account", "billing", "subscription", "reservation", "events", "technical", "policy", "refund"]
)
def test_knowledge_base_covers_topic(built, topic):
    assert rows(built["udahub"], f"select 1 from knowledge where tags like '%{topic}%'")


def test_customers_match_between_databases(built):
    hub = {row[0] for row in rows(built["udahub"], "select external_user_id from users")}
    cultpass = {row[0] for row in rows(built["cultpass"], "select user_id from users")}
    assert hub == cultpass


def test_foreign_keys_are_valid(built):
    for engine in built.values():
        assert rows(engine, "pragma foreign_key_check") == []


def test_sample_scenarios_exist(built):
    cp = built["cultpass"]
    statuses = {row[0] for row in rows(cp, "select status from subscriptions")}
    assert statuses == {"active", "paused", "cancelled"}
    assert rows(cp, "select 1 from users where is_blocked")
    assert rows(cp, "select 1 from experiences where slots_available = 0 and \"when\" > datetime('now')")


def test_quota_matches_knowledge_base(built):
    # The articles promise 4 experiences a month, so the account data must agree.
    assert rows(built["cultpass"], "select distinct monthly_quota from subscriptions") == [(4,)]
