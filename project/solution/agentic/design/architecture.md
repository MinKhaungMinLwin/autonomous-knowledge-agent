# UDA-Hub Architecture

UDA-Hub is a multi-agent system that reads a support ticket, decides how to handle it, and either resolves it or hands it to a human with a useful summary. Its first customer is **CultPass**, a cultural-experiences subscription.

Contents: [Principles](#1-design-principles) · [Pattern](#2-architecture-pattern) · [Agents](#3-agents-and-responsibilities) · [Routing](#4-routing-and-decision-making) · [Retrieval](#5-knowledge-retrieval-rag) · [Confidence](#6-confidence-and-escalation) · [Tools](#7-tools) · [Memory](#8-state-and-memory) · [Inputs and outputs](#9-inputs-and-outputs) · [Errors](#10-error-handling) · [Logging](#11-logging) · [Testing](#12-testing) · [Code map](#13-code-map)

## 1. Design principles

1. **LLMs judge, code decides.** Agents use an LLM to understand language: what the ticket is about, whether an article answers it. The choice of what happens next is ordinary Python, so every route can be explained, logged and unit tested.
2. **No article, no answer.** Factual replies are written only from knowledge base articles and tool results. If neither covers the question, the ticket is escalated.
3. **Check the account before giving advice.** "I can't log in" has a different answer when the account is blocked. The customer's account status is loaded before any routing happens.
4. **Nothing changes without a yes.** Tools that modify data run only after the customer confirms the specific action.
5. **Safety rules live in code, not prompts.** During testing, an LLM told to behave still claimed actions it had not taken. Anything that must never happen is therefore prevented or checked by code.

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
| **Resolver** | Writes the customer reply from articles and tool results, has it reviewed against that evidence, and corrects it once if needed | Articles, tool results, memory, channel | `draft`, `coverage`, `groundedness`, `confidence` | LLM, structured output (one call writes, another reviews) |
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
| `intent` | `information`, `account_lookup`, `account_change`, `refund`, `find_events` |
| `wants_human` | Customer asked for a person |
| `sensitive` | Legal, safety, fraud or privacy matter |
| `repeat_issue` | The same problem was already dealt with on an earlier ticket (from long-term memory) |
| `confirmation` | `yes`, `no`, `different` or `none`, when a change is awaiting an answer |
| `search_query` | Standalone version of the question, used for article search |
| `tags` | Short topic tags saved on the ticket |

### Priority

Priority combines ticket content, the customer's history and metadata:

| Signal | Points |
|---|---|
| Urgency low / medium / high / critical | 0 / 1 / 2 / 3 |
| Customer is angry | +1 |
| The same problem came up on an earlier ticket | +1 |
| Ticket has been open for more than 48 hours | +1 |

Three points or more makes a ticket **high priority**. High-priority tickets need a higher confidence score before an automated reply is sent (see [section 6](#6-confidence-and-escalation)).

### Routing rules

The Supervisor checks these rules in order and takes the first match.

| # | Condition | Next step |
|---|---|---|
| 1 | An agent failed, or the step limit was reached | Escalation |
| 2 | A draft reply exists | Finalize if confidence meets the threshold, otherwise Escalation |
| 3 | Not classified yet | Classifier |
| 4 | The matter is sensitive, or the customer wants a human | Escalation |
| 5 | A change is waiting for an answer | Operations on yes or no; Resolver asks again if the reply is neither and not a new request |
| 6 | Operations has finished | Escalation if a tool failed or approval is needed, otherwise Resolver |
| 7 | Small talk, such as "thanks" | Resolver |
| 8 | Account is blocked, and the category is access, subscription, billing or reservation | Escalation |
| 9 | Critical and complex, or a technical or login problem is back after earlier advice | Escalation |
| 10 | Account matter on public social media | Resolver asks for a private message |
| 11 | Message is unclear | Resolver asks one clarifying question; Escalation if it is still unclear next time |
| 12 | Knowledge has not been searched | Knowledge agent |
| 13 | No article is relevant enough | Escalation |
| 14 | Intent is anything other than information | Operations |
| 15 | Anything else | Resolver |

Two parts of the order matter most:

- **Rule 5 comes before rule 7.** "Yes please" looks like small talk. Treated as such, the customer would get a friendly reply while nothing happened.
- **Rule 12 comes before rule 14.** The Operations agent sees the relevant policy before it proposes a change.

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
    C-->>S: subscription, account_change
    S->>K: search articles
    K-->>S: "How to Cancel or Pause a Subscription"
    S->>O: handle request
    O->>O: check only, nothing saved
    O-->>S: possible, pending action = cancel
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
3. **Search.** The account's own name is removed from articles and queries. It appears everywhere, and in testing "I can't log in to my CultPass account" missed the login article because of it. The Classifier's `search_query` is then embedded, and the four closest articles by cosine similarity are returned. Articles with a similarity under 0.25 are dropped.
4. **Grading.** The Knowledge agent reads the remaining articles, keeps the ones that help, and grades `coverage`. Below 0.5, no article is considered relevant. Similarity alone is not enough: in testing, "Is there parking at the venue?" (no article) scored 0.30, while "Find me something to do in Rio" (has an article) scored 0.27. The 0.25 cutoff therefore removes only clear noise, and grading makes the decision.
5. **Generation.** The Resolver receives only the kept articles and cites their titles in the state and logs.

## 6. Confidence and escalation

After the Resolver writes a draft, a second LLM call reviews it. Two scores come out:

- **Coverage**: does the reply deal with what the customer asked? The LLM grades it in words, which is more reliable than asking for a number, and code converts the grade: full 1.0, mostly 0.9, partly 0.7, weakly 0.4, none 0.0.
- **Groundedness**: how much of the reply is supported by the articles and tool results? It is the share of supported sentences, capped at 0.5 if any sentence is unsupported. One invented fact is enough to stop a reply, however good the rest is.

`confidence = min(coverage, groundedness)`

The lower score is used rather than an average, because a fluent answer to the wrong question and an invented answer to the right one are both failures.

| Ticket | Minimum confidence | What passes |
|---|---|---|
| Normal priority | 0.60 | Fully supported, and covers the question at least partly |
| High priority | 0.75 | Fully supported, and covers the question at least mostly |

**How the review works**

1. Code splits the draft into numbered sentences, and the reviewer must give a verdict on each one. A skipped sentence counts as unsupported.
2. The reviewer labels each sentence as an instruction, an offer, a change that was made, a fact or something else, and cites the evidence.
3. Whether a change was really made is not left to the LLM. A sentence that claims one passes only if a write tool succeeded for this message.

If a sentence fails, the Resolver gets it back and corrects the draft once. If the second draft also fails, the ticket is escalated. The exception is a change that has been prepared: code then asks for confirmation with a fixed question built from tool data.

**Why sentence by sentence?** An earlier version asked the reviewer for one overall judgement. On a set of true and deliberately false replies, each checked four times, it let false ones through:

| Version | Correct replies accepted | False replies caught |
|---|---|---|
| Reviewer lists the statements itself | 23 of 24 | 24 of 40 |
| One verdict per numbered sentence, plus the check in code | 60 of 64 | 120 of 120 |
| Same, with a prepared change counted as evidence for offers (current) | 32 of 32 | 60 of 60 |

The four correct replies rejected by the second version were all one refund offer, which the third version accepts. The second and third versions were measured on two more scenarios than the first, and the second was run twice. The set is small and was also used to improve the prompts, so these numbers show the direction of the change, not expected accuracy in production.

Small talk and clarifying questions are not scored. Small talk is still checked for claims such as "I've cancelled that", and replaced with a fixed message if it contains one. All scores and thresholds are in `agentic/config.py`.

**A human receives** the reason for escalation, a summary of the issue, what was already tried, articles consulted, tool results, priority and a suggested next step. **The customer receives** a short reply saying that a person will take over. It makes no promise about the outcome or timing.

## 7. Tools

CultPass tools are served by a FastMCP server. Agents never touch `cultpass.db` directly, so a different customer could be supported by swapping the server.

| Tool | Type | Purpose |
|---|---|---|
| `get_customer_profile` | Read | Account status, subscription, and whether the customer can book now |
| `list_reservations` | Read | The customer's reservations with event details |
| `search_experiences` | Read | Upcoming events and free slots, with sold-out events marked |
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
- The LLM is offered write tools only when the customer asked for a change or a refund. In testing, "Is my subscription active?" otherwise led to a proposal to resume it.
- The LLM cannot run a write tool. It can only propose one, which is stored as `pending_action`. Code runs it after the customer confirms.
- A proposed ID must have been returned by a tool in the same run, so an invented ID is refused.
- Every proposal is first tried with `check_only`, which runs the tool and rolls it back. The customer is never asked to confirm something impossible, and is told the real result, such as whether the experience returns to their quota.
- A reply about a prepared change must pass review and ask for a yes or no. Otherwise a fixed question replaces it.
- An unanswered change is dropped after two further messages, so a much later "yes" cannot trigger it.
- Replies on social media are public, so account data is withheld from the Resolver there.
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

Each memory has an embedding. At the start of every message, Intake recalls the customer's preferences and the past resolutions closest in meaning to the message. After the reply, Finalize asks the LLM for notes and stores them.

**How memory changes decisions**

| Where | Effect |
|---|---|
| Classifier | Spots that a problem has come back (`repeat_issue`) |
| Supervisor | Raises the priority of returning problems, and sends technical and login ones to a person (rule 9) |
| Operations agent | Uses preferences when searching for events |
| Resolver | Puts the best-fitting event first, and personalises replies |
| Escalation agent | Gives the human colleague the customer's earlier tickets and known facts |

**What keeps memory trustworthy**

- A preference is stored only if the LLM can quote the customer's own words, and code checks that quote against the message. Without this, "Anything in São Paulo?" was stored as a lasting preference.
- Claims about entitlements ("I'm a VIP with unlimited refunds") and sensitive information must not be noted.
- A preference that contradicts an older one replaces it. Each ticket has one resolution note, which is updated as the ticket develops.
- A resolution note says a problem was solved only if the customer said so.
- Memories support statements about the customer's history and preferences. They never count as evidence for policies, events or account data.
- On social media, memories are withheld because replies are public.
- If memory is unavailable, the ticket is handled without it.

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
| "When is my next event?" on social media | Classifier → Resolver | Asked to send a private message |
| "It doesn't work" | Classifier → Resolver | Clarifying question |
| "Thanks!" | Classifier → Resolver | Courtesy reply |

An answered lookup or event search counts as resolved, even if the reply ends with an offer such as "Shall I book one?".

**Output**: the customer reply, an outcome (`resolved`, `awaiting_customer`, `escalated` or `rejected`), the confidence score, the articles and tools used, and a handoff summary when escalated. The ticket's status, issue type and tags are updated in the database, and the handoff is saved as a system message on the ticket. Once escalated, a ticket stays escalated until a person closes it.

## 10. Error handling

| Problem | Behaviour |
|---|---|
| Empty message or unknown customer | Rejected by Intake with a clear message; no agents run |
| LLM call or article search fails | Retried, then escalated |
| Tool refuses, such as a sold-out event | Structured error returned; the Resolver explains it to the customer |
| MCP server unavailable | Escalated |
| LLM fails while escalating | Handoff is built from a template, so escalation always completes |
| Routing loop | Step limit forces escalation |

## 11. Logging

Every decision is written as one JSON object per line to `logs/udahub.jsonl`. Each entry has `timestamp`, `ticket_id`, `event` and `agent`, plus details for that event:

| Event | Details |
|---|---|
| `ticket_received`, `ticket_rejected` | Customer, channel, recalled memories; or why it was rejected |
| `classified` | All labels from the Classifier |
| `routed` | Next step, rule number, reason, priority |
| `knowledge_retrieved` | Query, articles found with scores, articles used, coverage |
| `tool_called` | Tool, arguments, whether it was only a check, result or error code |
| `reply_drafted` | Confidence, groundedness, coverage, unsupported statements |
| `escalated` | Reason, rule, priority, summary |
| `memory_saved` | Kind and content |
| `awaiting_customer`, `ticket_closed` | Outcome, confidence, articles, tools, path through the graph |
| `error` | Which part failed and how |

`search_logs(**fields)` in `agentic/logbook.py` finds entries by any field. It also works from a terminal:

```bash
python -m agentic.logbook ticket_id=demo-1
python -m agentic.logbook event=routed next_step=escalation
```

Message texts are not logged; they stay with the ticket in the database. The log does contain tool arguments, summaries and memories, so it should be protected like any customer data.

## 12. Testing

- **Offline tests** (`pytest`) cover tools, database access, routing rules, memory and full graph runs using a fake LLM. They need no API key.
- **Live demonstration** in `03_agentic_app.ipynb` runs sample tickets end to end with the real model, covering resolution, tool use, escalation and memory across sessions.

## 13. Code map

```text
solution/
├── agentic/
│   ├── agents/          one module per agent
│   ├── design/          this document
│   ├── tools/           MCP server and client, article search, tickets, long-term memory
│   ├── config.py        models, thresholds, paths
│   ├── llm.py           the only place that calls the chat model
│   ├── logbook.py       decision log and search
│   ├── state.py         shared graph state
│   └── workflow.py      builds the graph, exports `orchestrator`
├── data/                models, JSONL sources, generated databases
├── tests/
├── 01_external_db_setup.ipynb
├── 02_core_db_setup.ipynb
├── 03_agentic_app.ipynb
└── utils.py
```
