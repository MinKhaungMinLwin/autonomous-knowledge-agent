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

# Short-term memory (LangGraph checkpoints)
CHECKPOINT_DB = os.getenv("UDAHUB_CHECKPOINT_DB", str(SOLUTION_DIR / "data/core/checkpoints.db"))

# Agents grade with words, which LLMs do more reliably than with numbers. Code turns them into scores.
COVERAGE_GRADES = {"full": 1.0, "mostly": 0.9, "partly": 0.7, "weakly": 0.4, "none": 0.0}
# Groundedness is the share of supported sentences. One unsupported sentence is enough to stop a reply,
# however long it is, so the score is capped below MIN_CONFIDENCE.
MAX_UNSUPPORTED_SCORE = 0.5
MIN_COVERAGE = 0.5          # below this, no article is considered relevant
MIN_CONFIDENCE = 0.60       # needed to send a reply on a normal ticket
MIN_CONFIDENCE_HIGH = 0.75  # needed on a high-priority ticket

# Routing
HIGH_PRIORITY_POINTS = 3
OLD_TICKET_HOURS = 48
MAX_STEPS = 12              # supervisor decisions per message
MAX_DRAFTS = 2              # the Resolver may correct an unsupported reply once
MAX_TOOL_ROUNDS = 5         # LLM calls per Operations run
PENDING_ACTION_TURNS = 2    # unrelated messages before an unanswered action is dropped

# Long-term memory
RECALL_RESOLUTIONS = 3       # past issues recalled per message, most relevant first
RECALL_PREFERENCES = 5       # preferences recalled per message, newest first
MIN_MEMORY_SIMILARITY = 0.30 # past issues less similar than this are not recalled
SAME_MEMORY_SIMILARITY = 0.90  # a new preference this close to an old one replaces it

# Decision log, one JSON object per line
LOG_FILE = Path(os.getenv("UDAHUB_LOG", SOLUTION_DIR / "logs/udahub.jsonl"))
