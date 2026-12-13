import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

os.environ["UDAHUB_CHECKPOINT_DB"] = ":memory:"  # never touch real sessions
os.environ["UDAHUB_LOG"] = os.path.join(tempfile.mkdtemp(), "udahub.jsonl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentic import config  # noqa: E402
from data.models import cultpass  # noqa: E402


@pytest.fixture
def cultpass_db(tmp_path, monkeypatch):
    """A small CultPass database with one customer per situation. Returns a function that runs a query."""
    path = tmp_path / "cultpass.db"
    monkeypatch.setattr(config, "CULTPASS_DB", path)
    engine = create_engine(f"sqlite:///{path}")
    cultpass.Base.metadata.create_all(engine)

    now = datetime.now()
    people = [  # id, blocked, status, tier, quota, ended_at
        ("premium", False, "active", "premium", 4, None),
        ("basic", False, "active", "basic", 4, None),
        ("full", False, "active", "premium", 1, None),
        ("paused", False, "paused", "premium", 4, None),
        ("ended", False, "cancelled", "premium", 4, now - timedelta(days=1)),
        ("leaving", False, "cancelled", "premium", 4, now + timedelta(days=20)),
        ("blocked", True, "active", "premium", 4, None),
    ]
    events = [  # id, title, location, when, slots, premium
        ("soon", "Night Concert", "Rio de Janeiro, Brazil", now + timedelta(hours=5), 5, False),
        ("std", "Museum Visit", "São Paulo, Brazil", now + timedelta(days=3), 5, False),
        ("vip", "Opera Gala", "São Paulo, Brazil", now + timedelta(days=3), 5, True),
        ("last", "Jazz Club", "Rio de Janeiro, Brazil", now + timedelta(days=3), 1, False),
        ("sold", "Film Premiere", "Rio de Janeiro, Brazil", now + timedelta(days=3), 0, False),
        ("past", "Old Show", "Rio de Janeiro, Brazil", now - timedelta(days=40), 5, False),
    ]
    bookings = [  # id, user, event, status
        ("r-std", "premium", "std", "reserved"),
        ("r-soon", "premium", "soon", "reserved"),
        ("r-past", "premium", "past", "attended"),
        ("r-full", "full", "std", "reserved"),
    ]
    with Session(engine) as session, session.begin():
        for uid, blocked, status, tier, quota, ended_at in people:
            session.add(cultpass.User(user_id=uid, full_name=uid.title(), email=f"{uid}@example.com", is_blocked=blocked))
            session.add(cultpass.Subscription(
                subscription_id=f"s-{uid}", user_id=uid, status=status, tier=tier, monthly_quota=quota,
                started_at=now - timedelta(days=90), ended_at=ended_at,
            ))
        for eid, title, location, when, slots, premium in events:
            session.add(cultpass.Experience(
                experience_id=eid, title=title, description="An event.", location=location,
                when=when, slots_available=slots, is_premium=premium,
            ))
        session.flush()
        for rid, uid, eid, status in bookings:
            session.add(cultpass.Reservation(reservation_id=rid, user_id=uid, experience_id=eid, status=status))

    def value(sql):
        with engine.connect() as connection:
            return connection.exec_driver_sql(sql).scalar()

    yield value
    engine.dispose()
