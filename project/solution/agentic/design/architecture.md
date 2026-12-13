# UDA-Hub Architecture

UDA-Hub is a multi-agent system that reads a support ticket, decides how to handle it, and either resolves it or hands it to a human with a useful summary. Its first customer is **CultPass**, a cultural-experiences subscription.

Contents: [Principles](#1-design-principles) · [Pattern](#2-architecture-pattern) · [Agents](#3-agents-and-responsibilities) · [Routing](#4-routing-and-decision-making) · [Retrieval](#5-knowledge-retrieval-rag) · [Confidence](#6-confidence-and-escalation) · [Tools](#7-tools) · [Memory](#8-state-and-memory) · [Inputs and outputs](#9-inputs-and-outputs) · [Errors](#10-error-handling) · [Logging](#11-logging) · [Testing](#12-testing) · [Code map](#13-code-map)

## 1. Design principles

1. **LLMs judge, code decides.** Agents use an LLM to understand language: what the ticket is about, whether an article answers it. The choice of what happens next is ordinary Python, so every route can be explained, logged and unit tested.
2. **No article, no answer.** Factual replies are written only from knowledge base articles and tool results. If neither covers the question, the ticket is escalated.
3. **Check the account before giving advice.** "I can't log in" has a different answer when the account is blocked. The customer's account status is loaded before any routing happens.
4. **Nothing changes without a yes.** Tools that modify data run only after the customer confirms the specific action.

## 2. Architecture pattern

The system uses the **Supervisor** pattern. Specialist agents never call each other. Each one does its job, writes its result to the shared state, and returns control to the Supervisor, which picks the next step.

```mermaid
flowchart TD
    T([Ticket: text + metadata]) --> I[Intake<br/>load ticket, account status,<br/>long-term memory]
    I --> S{{Supervisor<br/>routing policy}}

    S <--> C[Classifier]
    S <--> K[Knowledge agent]
    S <--> O[Operations agent]
    S <--> R[Resolver]
    S --> E[Escalation agent]
    S -->|reply approved| F[Finalize<br/>save messages, status, memory]
    E --> F
    F --> X([Reply to customer])

    K -.-> KB[(Knowledge base<br/>udahub.db)]
    O -.-> M[MCP server<br/>CultPass tools]
    M -.-> CP[(cultpass.db)]
    I -.-> M
    I -.-> LT[(Tickets and<br/>long-term memory<br/>udahub.db)]
    F -.-> LT
```

Solid arrows are graph edges. Dotted arrows are data access.

**Why Supervisor?** A support ticket needs a different number of steps each time. A policy question needs retrieval only; a cancellation needs retrieval, a tool and a confirmation; a blocked account should skip straight to a human. A fixed pipeline would run unnecessary steps, and a peer-to-peer network would scatter the escalation rules across agents. A supervisor keeps those rules in one place.

The graph is built directly with LangGraph's `StateGraph`. No prebuilt agent or supervisor is used.

## 3. Agents and responsibilities

| Agent | Responsibility | Reads | Writes | Uses |
|---|---|---|---|---|
| **Supervisor** | Chooses the next step and records why | Whole state | `next_step`, `route_reason`, `priority` | Python rules, no LLM |
| **Classifier** | Turns the message into structured labels, and rewrites follow-ups as a standalone search query | Conversation, pending action | `classification` | LLM, structured output |
| **Knowledge agent** | Finds articles and grades how well they cover the question | Classification | `articles`, `coverage` | Embedding search, LLM grading |
| **Operations agent** | Looks up account data, proposes changes, and runs confirmed ones | Classification, articles, pending action | `tool_results`, `pending_action` | LLM tool calling, MCP tools |
| **Resolver** | Writes the customer reply from articles and tool results, then scores how well it is supported | Articles, tool results, memory, channel | `draft`, `confidence` | LLM, structured output |
| **Escalation agent** | Writes the handoff summary for a human and an honest reply for the customer | Whole state | `handoff`, `draft`, `outcome` | LLM, with a template fallback |

Two plain nodes surround the agents. They contain no routing decisions:

- **Intake** validates the input, finds or creates the ticket, saves the customer's message, loads account status and recalls long-term memory.
- **Finalize** saves the reply and ticket status, and stores new long-term memories.

## 4. Routing and decision-making

### What the Classifier produces

| Field | Values |
|---|---|
| `category` | `account_access`, `subscription`, `billing`, `reservation`, `events`, `technical`, `policy`, `other` |
| `message_type` | `request`, `small_talk`, `unclear` |
| `urgency` | `low`, `medium`, `high`, `critical` |
| `sentiment` | `positive`, `neutral`, `frustrated`, `angry` |
| `complexity` | `simple`, `moderate`, `complex` |
| `needs_account_data` | Whether the answer depends on this customer's records, or a change was requested |
| `wants_human` | Customer asked for a person |
| `sensitive` | Legal, safety, fraud or privacy matter |
| `confirmation` | `yes`, `no` or `none`, when an action is awaiting an answer |
| `search_query` | Standalone version of the question |

### Priority

Priority combines ticket content with metadata:

| Signal | Points |
|---|---|
| Urgency low / medium / high / critical | 0 / 1 / 2 / 3 |
| Customer is angry | +1 |
| Ticket has been open for more than 48 hours | +1 |

Three points or more makes a ticket **high priority**. High-priority tickets need a higher confidence score before an automated reply is sent (see [section 6](#6-confidence-and-escalation)).

### Routing rules

The Supervisor checks these rules in order and takes the first match.

| # | Condition | Next step |
|---|---|---|
| 1 | An agent failed, or the step limit was reached | Escalation |
| 2 | A draft reply exists | Finalize if confidence meets the threshold, otherwise Escalation |
| 3 | Not classified yet | Classifier |
| 4 | Customer wants a human, or the matter is sensitive | Escalation |
| 5 | Small talk, such as "thanks" | Resolver |
| 6 | Account is blocked, and the category is access, subscription, billing or reservation | Escalation |
| 7 | Critical urgency and complex | Escalation |
| 8 | Message is unclear | Resolver asks one clarifying question; Escalation if it is still unclear next time |
| 9 | Customer answered a pending action and Operations has not run | Operations |
| 10 | Knowledge has not been searched | Knowledge agent |
| 11 | No article is relevant enough | Escalation |
| 12 | Account data is needed and Operations has not run | Operations |
| 13 | A tool failed, or the action needs human approval | Escalation |
| 14 | Anything else | Resolver |

Knowledge runs before Operations (rule 10 before 12) so that the Operations agent sees the relevant policy before it proposes an action.

### Example: an action that needs confirmation

```mermaid
sequenceDiagram
    actor U as Customer
    participant S as Supervisor
    participant C as Classifier
    participant K as Knowledge
    participant O as Operations
    participant R as Resolver

    U->>S: "Please cancel my subscription"
    S->>C: classify
    C-->>S: subscription, needs account data
    S->>K: search articles
    K-->>S: "How to Cancel or Pause a Subscription"
    S->>O: handle request
    O-->>S: subscription is active, pending action = cancel
    S->>R: write reply
    R-->>U: "Cancelling takes effect at the end of your cycle. Shall I go ahead?"
    Note over U,R: Same thread_id, so the pending action is remembered
    U->>S: "Yes please"
    S->>C: classify
    C-->>S: confirmation = yes
    S->>O: run the confirmed action
    O-->>S: subscription cancelled
    S->>R: write reply
    R-->>U: "Done. Your subscription is cancelled."
```

## 5. Knowledge retrieval (RAG)

1. **Source.** Articles are read from the `knowledge` table in `udahub.db`, filtered by `account_id` so that one UDA-Hub customer never sees another's content.
2. **Indexing.** Each article becomes one document: title, tags and content. Articles are short, so they are not split into chunks. Vectors are held in memory and built once per process.
3. **Search.** The Classifier's `search_query` is embedded, and the four closest articles by cosine similarity are returned. Articles with a similarity under 0.25 are dropped.
4. **Grading.** The Knowledge agent reads the remaining articles, keeps the ones that help, and gives a `coverage` score from 0 to 1. Similarity alone is not enough: in testing, "Is there parking at the venue?" (no article) scored 0.30, while "Find me something to do in Rio" (has an article) scored 0.27. The 0.25 cutoff therefore removes only clear noise, and grading makes the decision.
5. **Generation.** The Resolver receives only the kept articles and cites their titles in the state and logs.

## 6. Confidence and escalation

Two scores from 0 to 1 are combined:

- **Coverage**: do the articles and tool results answer the question?
- **Groundedness**: is every statement in the draft supported by them?

`confidence = min(coverage, groundedness)`

The lower score is used rather than an average, because a fluent answer to the wrong question and an invented answer to the right one are both failures.

| Ticket | Minimum confidence |
|---|---|
| Normal priority | 0.60 |
| High priority | 0.75 |

Thresholds live in one configuration file and will be checked against sample tickets. Small talk and clarifying questions make no factual claims, so they are not scored.

**A human receives** the reason for escalation, a summary of the issue, what was already tried, articles consulted, tool results, priority and a suggested next step. **The customer receives** a short reply saying that a person will take over. It makes no promise about the outcome or timing.

## 7. Tools

CultPass tools are served by a FastMCP server. Agents never touch `cultpass.db` directly, so a different customer could be supported by swapping the server.

| Tool | Type | Purpose |
|---|---|---|
| `get_customer_profile` | Read | Account status and subscription |
| `list_reservations` | Read | The customer's reservations with event details |
| `search_experiences` | Read | Upcoming events and free slots |
| `create_reservation` | Write | Book an event, checking slots and quota |
| `cancel_reservation` | Write | Cancel a booking and release the slot |
| `update_subscription` | Write | Pause, resume or cancel |
| `request_refund` | Write | Record a refund request for approval; never issues money |

**Common response format**

```json
{"ok": true, "data": {"status": "active"}, "error": null}
{"ok": false, "data": null, "error": {"code": "NOT_FOUND", "message": "..."}}
```

**Safeguards**

- The customer ID comes from the ticket and is injected by code. The LLM never sees it as a parameter, so a message such as "cancel Bob's booking" cannot reach Bob's account.
- The LLM cannot run a write tool. It can only propose one, which is stored as `pending_action`. Code runs it after the customer confirms.
- CultPass policy requires a support lead to approve refunds, so `request_refund` always leads to escalation.

## 8. State and memory

| Type | Scope | Stored in | Used for |
|---|---|---|---|
| **State** | One run | LangGraph state | Passing results between agents |
| **Short-term** | One session, by `thread_id` | LangGraph SQLite checkpointer | Conversation history, pending actions, inspecting past steps |
| **Long-term** | One customer, across sessions | `udahub.db` | Past tickets, resolved issues, preferences |

`thread_id` is the ticket ID. Results that belong to one turn (classification, articles, draft and so on) are cleared by Intake. Messages and `pending_action` carry over.

**Long-term memory** uses the existing ticket tables for complete history, plus a new `customer_memories` table holding short facts of two kinds:

- `resolution`: what the issue was and how it ended
- `preference`: something the customer said about themselves, such as "prefers events in São Paulo"

Each memory has an embedding. Intake recalls the customer's most relevant resolutions by semantic search, together with their preferences. Memories influence decisions in three places: the Classifier uses them to spot repeat issues, the Operations agent uses preferences when searching events, and the Resolver personalises the reply and avoids repeating advice that already failed.

Memories are context, not evidence. They never count as support for a factual claim.

## 9. Inputs and outputs

**Input**

| Field | Required | Notes |
|---|---|---|
| Message text | Yes | Natural language |
| `thread_id` | Yes | Ticket ID |
| Customer ID | For a new ticket | Must match a known customer |
| Channel | No | `chat`, `email` or `social`; defaults to `chat` and sets the length and tone of replies |
| Created date | No | Affects priority |

**Expected handling**

| Example | Path through the agents | Outcome |
|---|---|---|
| "What's included in my plan?" | Classifier → Knowledge → Resolver | Resolved from an article |
| "What have I booked?" | Classifier → Knowledge → Operations → Resolver | Resolved with a tool |
| "Cancel my subscription" | Same, then a confirmation turn | Resolved with an action |
| "I can't log in", blocked account | Classifier → Escalation | Escalated |
| "I want a refund" | Classifier → Knowledge → Operations → confirmation → Escalation | Request recorded, escalated |
| "Do you offer corporate plans in Tokyo?" | Classifier → Knowledge → Escalation | Escalated, no article |
| "It doesn't work" | Classifier → Resolver | Clarifying question |
| "Thanks!" | Classifier → Resolver | Courtesy reply |

**Output**: the customer reply, an outcome (`resolved`, `awaiting_customer` or `escalated`), the confidence score, the articles and tools used, and a handoff summary when escalated. The ticket's status, issue type and tags are updated in the database.

## 10. Error handling

| Problem | Behaviour |
|---|---|
| Empty message or unknown customer | Rejected by Intake with a clear message; no agents run |
| LLM or embedding call fails | Retried, then escalated |
| Tool rejects the input | Structured error returned; the agent can correct itself or escalate |
| MCP server unavailable | Escalated |
| LLM fails while escalating | Handoff is built from a template, so escalation always completes |
| Routing loop | Step limit forces escalation |

## 11. Logging

Every decision is written as one JSON object per line to `logs/udahub.jsonl`. Common fields are `timestamp`, `ticket_id`, `event` and `agent`.

Events: `ticket_received`, `classified`, `routed` (with the rule and reason), `knowledge_retrieved`, `tool_called`, `reply_drafted`, `escalated`, `memory_saved`, `ticket_closed`, `error`.

A helper searches the log by any field, for example all escalations or everything that happened on one ticket.

## 12. Testing

- **Offline tests** (`pytest`) cover tools, database access, routing rules, memory and full graph runs using a fake LLM. They need no API key.
- **Live demonstration** in `03_agentic_app.ipynb` runs sample tickets end to end with the real model, covering resolution, tool use, escalation and memory across sessions.

## 13. Code map

```text
solution/
├── agentic/
│   ├── agents/          one module per agent
│   ├── design/          this document
│   ├── tools/           MCP server, client, retrieval, memory
│   ├── config.py        models, thresholds, paths
│   ├── state.py         shared graph state
│   └── workflow.py      builds the graph, exports `orchestrator`
├── data/                models, JSONL sources, generated databases
├── tests/
├── 01_external_db_setup.ipynb
├── 02_core_db_setup.ipynb
├── 03_agentic_app.ipynb
└── utils.py
```
