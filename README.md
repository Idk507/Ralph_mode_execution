# RALPH Loop — Autonomous Bug-Triage Agent
## Azure OpenAI + File-Based Memory

> **RALPH** = Recursive Autonomous Loop for Programming Harness  
> Coined by Geoffrey Huntley · popularised by AIHero (Matt Pocock)

---

## What is the RALPH Pattern?

RALPH is an **agentic loop architecture** where an AI agent runs the same prompt
repeatedly, each time with a **fresh context window**, until every item in a
Product Requirements Document (PRD) is marked `passes: true`.

```
┌─────────────────────────────────────────────────────────┐
│                    RALPH OUTER LOOP                     │
│                                                         │
│   for iteration in 1..MAX_ITERATIONS:                   │
│     ┌─────────────────────────────────────────┐         │
│     │    Fresh Context Window (Azure OpenAI)  │         │
│     │  1. read_prd      → see open tasks      │         │
│     │  2. read_progress → recall past work    │         │
│     │  3. read_agents_md→ load conventions    │         │
│     │  4. analyse_bug   → diagnose 1 item     │         │
│     │  5. write_fix     → patch + mark done   │         │
│     │  6. emit_complete → if all done → EXIT  │         │
│     └─────────────────────────────────────────┘         │
│     Memory persists via: prd.json, progress.txt,        │
│     AGENTS.md  (files survive context window resets)    │
└─────────────────────────────────────────────────────────┘
```

### Why RALPH solves real LLM problems

| Problem | RALPH Solution |
|---|---|
| Context window exhaustion | Fresh context each iteration |
| Context rot (quality degrades) | Max ~20 turns per window |
| State loss between sessions | File-based memory (prd.json, progress.txt) |
| Runaway agents | max_iterations cap + emit_complete stop condition |
| Quality drift | AGENTS.md accumulates conventions over time |

---

## Use Case: Autonomous Bug-Triage Agent

The agent reads a backlog of code bugs from `prd.json`, and for each one:

1. **Analyses** the buggy code snippet (root cause)
2. **Writes a corrected** code file (`fix_B001.py`, etc.)
3. **Marks** the PRD item `passes: true`
4. **Logs** what it did to `progress.txt`
5. **Accumulates** reusable coding conventions to `AGENTS.md`

---

## Memory Files (RALPH-canonical)

| File | Purpose | Survives context reset? |
|---|---|---|
| `prd.json` | Living TODO / completion tracker | ✅ Yes |
| `progress.txt` | Inter-iteration memory (what was done & why) | ✅ Yes |
| `AGENTS.md` | Accumulated project conventions | ✅ Yes |
| `chat_history.json` | Short-term within-iteration tool-call log | ❌ Cleared each loop |
| `fix_B00N.py` | Generated fix files | ✅ Yes |

---

## Modes

### HITL (Human-in-the-Loop) — recommended for learning
```bash
python ralph_agent.py --hitl
```
- Pauses before each non-read tool call
- You approve, skip, or quit (`y / n / q`)
- Best for understanding what the agent does

### AFK (Away From Keyboard) — production use
```bash
python ralph_agent.py
```
- Fully autonomous — agent runs until done or max iterations hit
- Use for trusted, well-scoped tasks

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Azure OpenAI credentials

**Option A — environment variables (recommended):**
```bash
export AZURE_OPENAI_ENDPOINT="https://YOUR_RESOURCE.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-api-key"
export AZURE_OPENAI_API_VERSION="2025-01-01-preview"
export AZURE_DEPLOYMENT_NAME="gpt-4o"        # your deployment name
```

**Option B — edit the constants** at the top of `ralph_agent.py`.

### 3. Run

```bash
# First run — auto-generates prd.json with 4 sample bugs
python ralph_agent.py

# HITL mode — step through with human approval
python ralph_agent.py --hitl

# Reset all memory and restart
python ralph_agent.py --reset

# Limit to 3 iterations
python ralph_agent.py --max-iterations 3
```

---

## Customising the PRD

Edit `prd.json` before running. Each item must follow this schema:

```json
{
  "id":          "B005",
  "category":    "bug",
  "priority":    "high",
  "description": "What the bug is",
  "code_snippet":"def broken(): ...",
  "steps_to_verify": ["Step 1", "Step 2"],
  "passes":      false
}
```

When the agent fixes a bug it sets `"passes": true` and adds `"fix_file"` and
`"fixed_at"` fields automatically.

---

## Architecture Diagram

```
ralph_agent.py
│
├── ralph_loop()              ← outer bash-style loop
│     └── run_one_iteration() ← one fresh Azure OpenAI context window
│           ├── SYSTEM_PROMPT (agent persona + rules)
│           ├── Tool: read_prd        → reads prd.json
│           ├── Tool: read_progress   → reads progress.txt
│           ├── Tool: read_agents_md  → reads AGENTS.md
│           ├── Tool: analyse_bug     → inner Azure OpenAI call
│           ├── Tool: write_fix       → writes fix_BXXX.py, updates prd.json
│           ├── Tool: update_convention → appends to AGENTS.md
│           └── Tool: emit_complete   → sets stop flag → exits loop
│
└── Memory layer (plain files)
      prd.json · progress.txt · AGENTS.md · chat_history.json
```

---

## RALPH Modes: HITL vs AFK

```
HITL (Human-In-The-Loop)          AFK (Away From Keyboard)
─────────────────────────          ────────────────────────
• You watch each tool call         • Fully autonomous
• Approve / skip / quit            • Runs overnight
• Great for learning & tuning      • Cap with max_iterations
• Same prompts as AFK              • Same prompts as HITL
```

> Geoffrey Huntley's principle: *"The technique is deterministically bad in
> an undeterministic world. It's better to fail predictably than succeed
> unpredictably."*

---

## Tips (from AIHero)

1. **Start with HITL**, go AFK once you trust the prompt
2. **Keep PRD items small** — one logical fix per item
3. **Use feedback loops** — real tests/linting in acceptance criteria
4. **Prioritise risky tasks first** in the PRD
5. **Define quality explicitly** in AGENTS.md
6. **Cap iterations** — never let RALPH run unbounded

---

## References

- [AIHero — Getting Started with Ralph](https://www.aihero.dev/getting-started-with-ralph)
- [AIHero — 11 Tips for Ralph](https://www.aihero.dev/tips-for-ai-coding-with-ralph-wiggum)
- [Geoffrey Huntley — Ralph](https://ghuntley.com/ralph/)
- [Anthropic — Effective Harnesses for Long-Running Agents](https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents)