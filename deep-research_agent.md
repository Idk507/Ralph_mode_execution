# RALPH-Researcher — Autonomous Deep-Research Agent
## Azure OpenAI + DuckDuckGo Search + File-Based Memory (deepagents-style)

This is a **second RALPH use case**, distinct from the bug-triage agent.
It borrows the *capabilities* popularised by LangChain's `deepagents`
library — planning, a virtual filesystem, web search — but runs them
through the **RALPH execution model** (fresh context per iteration,
file-based memory, explicit stop condition) instead of one long-running
LangGraph session.

---

## How this maps to `deepagents`

| deepagents concept | This RALPH implementation |
|---|---|
| Planning tool (`write_todos`) | `research_plan.json` — generated once from your topic, then tracked across iterations |
| Virtual filesystem | `findings/<id>.md` — one file per answered question, plus `final_report.md` |
| Sub-agent delegation | Each RALPH iteration *is* effectively a fresh sub-agent instance focused on one question |
| Long-term memory (`~/.deepagents/.../memories/`) | `progress.txt` (what was learned) + `AGENTS.md` (how to research) |
| Custom tools (e.g. `internet_search`) | `web_search` tool backed by **DuckDuckGo** via the `ddgs` package — no API key needed |

`deepagents` keeps all of this inside one long LangGraph run with
summarization middleware to manage context. RALPH instead **resets the
context window every iteration** and relies entirely on files to carry
state forward — a different trade-off: more predictable, easier to
debug, slightly more token overhead per iteration from re-reading files.

---

## What the agent does

```
┌──────────────────────────────────────────────────────────┐
│              RALPH-Researcher OUTER LOOP                 │
│                                                            │
│  for iteration in 1..MAX_ITERATIONS:                      │
│    ┌──────────────────────────────────────────┐           │
│    │      Fresh Context Window (Azure OpenAI) │           │
│    │  1. read_research_plan → open questions  │           │
│    │  2. read_progress      → past learnings  │           │
│    │  3. read_agents_md     → conventions     │           │
│    │  4. web_search (DuckDuckGo, real, live)  │           │
│    │  5. write_finding → save + mark answered │           │
│    │  6. update_convention (optional)         │           │
│    │  7. compile_final_report (when all done) │           │
│    │  8. emit_complete → EXIT                 │           │
│    └──────────────────────────────────────────┘           │
│    Memory persists via files — survives every reset       │
└──────────────────────────────────────────────────────────┘
```

1. You give it a **topic** (e.g. `"Impact of small modular reactors on grid stability"`).
2. It calls Azure OpenAI **once**, up front, to break the topic into N
   specific, web-searchable questions → `research_plan.json` (the "PRD").
3. Each RALPH iteration: picks one unanswered question, searches
   DuckDuckGo for real evidence, synthesises a cited answer, writes
   `findings/Q1.md`, marks the question answered.
4. Once every question is answered, it compiles `final_report.md` and
   calls `emit_complete` to stop the loop.

---

## Memory Files

| File | Purpose | Survives context reset? |
|---|---|---|
| `research_plan.json` | Living list of research questions (the "PRD") | ✅ Yes |
| `progress.txt` | Inter-iteration memory — what was learned and when | ✅ Yes |
| `AGENTS.md` | Accumulated research conventions (sourcing rules, style) | ✅ Yes |
| `findings/Q*.md` | One markdown file per answered question, with sources | ✅ Yes |
| `final_report.md` | Assembled report from all findings | ✅ Yes |
| `chat_history.json` | Short-term, within-iteration tool-call trace | ❌ Cleared each loop |

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

The web search tool uses the **`ddgs`** package (the current name for
what used to be `duckduckgo-search` — it was renamed upstream). No API
key is required for DuckDuckGo search.

### 2. Configure Azure OpenAI credentials

```bash
export AZURE_OPENAI_ENDPOINT="https://YOUR_RESOURCE.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-azure-openai-key"
export AZURE_OPENAI_API_VERSION="2025-01-01-preview"
export AZURE_DEPLOYMENT_NAME="gpt-4o"          # your deployment name
```

(Or edit the constants at the top of `ralph_research_agent.py` directly.)

### 3. Run

```bash
# First run — generates research_plan.json from your topic
python ralph_research_agent.py --topic "Impact of small modular reactors on grid stability"

# Generate more/fewer questions
python ralph_research_agent.py --topic "Future of solid-state batteries" --questions 6

# HITL mode — approve write_finding / compile_final_report / emit_complete manually
python ralph_research_agent.py --hitl

# Resume an existing plan (no --topic needed once research_plan.json exists)
python ralph_research_agent.py

# Wipe everything and start over
python ralph_research_agent.py --reset --topic "New topic here"

# Cap iterations
python ralph_research_agent.py --max-iterations 5
```

---

## Modes

### HITL (Human-in-the-Loop)
```bash
python ralph_research_agent.py --hitl
```
Pauses before `write_finding`, `update_convention`, `compile_final_report`,
and `emit_complete` (read-only tools and `web_search` run automatically,
since they're safe and non-destructive). You can approve (`y`), skip
(`n`), or quit (`q`).

### AFK (Away From Keyboard)
```bash
python ralph_research_agent.py
```
Fully autonomous. Runs until every question is answered and the report
is compiled, or until `MAX_ITERATIONS` is reached.

---

## Example output structure after a run

```
your-workspace/
├── research_plan.json       # 4 questions, all answered=true
├── progress.txt              # timestamped log of every iteration
├── AGENTS.md                 # base conventions + anything the agent learned
├── chat_history.json         # trace of the LAST iteration only
├── final_report.md           # the deliverable
└── findings/
    ├── Q1.md
    ├── Q2.md
    ├── Q3.md
    └── Q4.md
```

---

## Why DuckDuckGo (`ddgs`) instead of Tavily/SerpAPI

- **No API key** — works immediately, no signup, no billing.
- Good enough for synthesising grounded, cited findings in a demo or
  internal-tool context.
- Swappable: `ddg_search()` is a single function — replace its body
  with a Tavily/SerpAPI/Bing call and every tool definition stays the same.

If `ddgs` is not installed, `web_search` returns a clear error message
("ddgs library not installed... pip install ddgs") instead of crashing
the agent loop — the same graceful-degradation principle applies if
DuckDuckGo rate-limits or blocks a request (the agent receives an error
string and can decide to retry with a different query).

---

## Customising

### Change the number of questions per topic
```bash
python ralph_research_agent.py --topic "..." --questions 6
```

### Change DuckDuckGo search behaviour
Environment variables:
```bash
export DDG_MAX_RESULTS=8
export DDG_REGION=uk-en
export DDG_SAFESEARCH=off
```

### Swap the search backend entirely
Edit `ddg_search()` — keep the same return shape
(`[{"title": ..., "href": ..., "body": ...}, ...]`) and nothing else
in the agent needs to change.

---

## References

- [AIHero — Getting Started with Ralph](https://www.aihero.dev/getting-started-with-ralph)
- [LangChain — deepagents (GitHub)](https://github.com/langchain-ai/deepagents)
- [LangChain — Deep Agents overview docs](https://docs.langchain.com/oss/python/deepagents/overview)
- [`ddgs` on PyPI](https://pypi.org/project/ddgs/) (formerly `duckduckgo-search`)