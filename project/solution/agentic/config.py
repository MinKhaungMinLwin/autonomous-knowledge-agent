"""Settings shared by every agent and tool. All paths are absolute, so code runs from any folder."""
import os
from pathlib import Path

from dotenv import load_dotenv

SOLUTION_DIR = Path(__file__).resolve().parents[1]
load_dotenv(SOLUTION_DIR / ".env")

UDAHUB_DB = Path(os.getenv("UDAHUB_DB", SOLUTION_DIR / "data/core/udahub.db"))
CULTPASS_DB = Path(os.getenv("CULTPASS_DB", SOLUTION_DIR / "data/external/cultpass.db"))

CHAT_MODEL = os.getenv("UDAHUB_CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("UDAHUB_EMBEDDING_MODEL", "text-embedding-3-small")

ACCOUNT_ID = "cultpass"

# Retrieval
TOP_K = 4
# Drops clear noise only. Relevant and irrelevant questions overlap around 0.27-0.30, so the
# Knowledge agent grades what is left (see agentic/design/architecture.md, section 5).
MIN_SIMILARITY = 0.25
