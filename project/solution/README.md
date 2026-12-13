# UDA-Hub: Universal Decision Agent

UDA-Hub is a multi-agent customer support system built with LangGraph. It classifies a ticket, routes it to a specialist agent, and then either resolves it using knowledge base articles and account tools or escalates it to a human with a summary. Its first customer is CultPass, a cultural-experiences subscription.

The design is documented in [agentic/design/architecture.md](agentic/design/architecture.md).

## Setup

Requires Python 3.12. Run these from this `solution/` folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then add your OPENAI_API_KEY
```

If your key was issued by Udacity/Vocareum, also set `OPENAI_BASE_URL` in `.env`.

## Run

Run these notebooks in order from this folder:

1. `01_external_db_setup.ipynb` creates `data/external/cultpass.db` (CultPass customers, subscriptions, events and reservations).
2. `02_core_db_setup.ipynb` creates `data/core/udahub.db` (account, users, tickets and the 19-article knowledge base).
3. `03_agentic_app.ipynb` sends sample tickets through the system and shows each reply with the decisions behind it. It needs an API key and takes several minutes.

Or from a terminal:

```bash
export JUPYTER_PREFER_ENV_PATH=1    # use this environment's kernel
jupyter nbconvert --to notebook --execute --inplace 01_external_db_setup.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_core_db_setup.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_agentic_app.ipynb
```

Notebooks 01 and 02 need no API key, and running them again resets the data. Notebook 03 works on temporary copies, so it changes nothing. The databases are not committed, and sample events are dated from the day you run notebook 01, so re-run it if the events are in the past.

### Chat with UDA-Hub

After running notebooks 01 and 02:

```bash
python -c "from agentic.workflow import orchestrator; from utils import chat_interface; chat_interface(orchestrator, 'demo-1', 'f556c0')"
```

The arguments are the ticket ID and the customer ID from the table below. Reusing a ticket ID continues that conversation. Running notebook 02 again clears all saved conversations.

### Inspect decisions

Every decision is logged to `logs/udahub.jsonl` and can be searched by any field:

```bash
python -m agentic.logbook ticket_id=demo-1
python -m agentic.logbook event=escalated
python -m agentic.logbook event=tool_called tool=cancel_reservation
```

### Data added to the starter

- **Knowledge base:** 15 articles on top of the 4 provided.
- **Tables:** `refund_requests` (CultPass) and `customer_memories` (UDA-Hub, for long-term memory).
- **Sample customers:**

| Customer | ID | Account | Subscription |
|---|---|---|---|
| Alice Kingsley | `a4ab87` | Blocked | Active, Premium |
| Bob Stone | `f556c0` | Normal, with an earlier ticket | Active, Premium |
| Cathy Bloom | `88382b` | Normal | Active, Basic |
| David Noir | `888fb2` | Blocked | Cancelled, Basic |
| Eva Green | `f1f10d` | Normal | Cancelled, Basic |
| Frank Ocean | `e6376d` | Normal | Paused, Premium |

## What the demonstration shows

| Section of `03_agentic_app.ipynb` | Content |
|---|---|
| 2 | Article search, confidence scores, and escalation when no article fits |
| 3 | Tools called directly and by the agents: lookup, confirmed change, declined change, refund |
| 4 | The same message routed differently by account status, ticket date and channel |
| 5 | A stored preference and a returning problem changing later tickets |
| 6 | Continuing and inspecting a session by `thread_id` |
| 7 | Bad input, unclear messages, prompt injection, and tool and LLM outages |
| 8, 9 | Log search, and the expected and actual outcome of every ticket |

## Test

```bash
python -m pytest            # offline, no API key needed
python -m pytest -m live    # calls the real OpenAI API
```

| File | What it checks |
|---|---|
| `tests/test_data_setup.py` | Runs both setup notebooks on a temporary copy, then checks tables, articles, topic coverage and sample scenarios |
| `tests/test_cultpass_tools.py` | Every CultPass tool through the MCP client: success, business rules, invalid input, access to other customers' data, and outages |
| `tests/test_supervisor.py` | Every routing rule, and how priority is calculated |
| `tests/test_workflow.py` | Full ticket runs with a scripted LLM: resolution, escalation, confirmed changes, session and long-term memory, logging, privacy, bad input and failures |
| `tests/test_logbook.py` | Format and search of the decision log |
| `tests/test_knowledge_search.py` | Article ranking, separation between accounts, empty results, and (live) real questions |

Tests use temporary databases and never change yours.

## Built with

- [LangGraph](https://langchain-ai.github.io/langgraph/): agent graph, state and checkpoints
- [LangChain OpenAI](https://python.langchain.com/docs/integrations/providers/openai/): chat and embedding models
- [FastMCP](https://gofastmcp.com): MCP server for the CultPass tools
- [SQLAlchemy](https://www.sqlalchemy.org): database access

Exact versions are in [requirements.txt](requirements.txt).
