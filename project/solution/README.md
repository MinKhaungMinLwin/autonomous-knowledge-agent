# UDA-Hub: Universal Decision Agent

UDA-Hub is a multi-agent customer support system built with LangGraph. It classifies a ticket, routes it to a specialist agent, and then either resolves it using knowledge base articles and account tools or escalates it to a human with a summary. Its first customer is CultPass, a cultural-experiences subscription.

The design is documented in [agentic/design/architecture.md](agentic/design/architecture.md).

## Status

- [x] Project scaffold and architecture design
- [ ] Databases and knowledge base
- [ ] Tools (MCP server and retrieval)
- [ ] Agents and workflow
- [ ] Long-term memory and logging
- [ ] End-to-end tests and demonstration

## Setup

Requires Python 3.12. Run these from this `solution/` folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then add your OPENAI_API_KEY
```

If your key was issued by Udacity/Vocareum, also set `OPENAI_BASE_URL` in `.env`.

## Built with

- [LangGraph](https://langchain-ai.github.io/langgraph/): agent graph, state and checkpoints
- [LangChain OpenAI](https://python.langchain.com/docs/integrations/providers/openai/): chat and embedding models
- [FastMCP](https://gofastmcp.com): MCP server for the CultPass tools
- [SQLAlchemy](https://www.sqlalchemy.org): database access

Exact versions are in [requirements.txt](requirements.txt).
