"""
RALPH Loop Agentic AI — Azure OpenAI + DuckDuckGo Search + File Memory
========================================================================
Use Case: Autonomous Deep-Research Agent (deepagents-style)

Inspired by LangChain's `deepagents` harness — which gives an agent a
planning tool, a virtual filesystem, and sub-agent delegation — this
script reimplements the same *capabilities* (plan → research → write →
critique) but with the RALPH execution model instead of a single long
LangGraph session:

    - Each RALPH iteration = ONE fresh LLM context window
    - The agent picks ONE open research question per iteration
    - It searches the web with DuckDuckGo (no API key required)
    - It writes findings straight to disk (markdown files = the
      agent's "virtual filesystem", deepagents-style)
    - Progress, conventions, and the research plan all live in files,
      so a brand-new context window can resume seamlessly
    - The loop exits when every question in research_plan.json is
      marked "answered": true, or MAX_ITERATIONS is hit

Memory layout (RALPH-canonical, deepagents-flavoured):
    research_plan.json   -> living TODO list of research questions (the "PRD")
    progress.txt          -> inter-iteration memory log
    AGENTS.md             -> accumulated research conventions / style rules
    findings/<id>.md      -> one markdown file per answered question (deepagents fs)
    final_report.md       -> assembled report, written on completion
    chat_history.json     -> short-term, within-iteration tool trace (cleared each loop)

Run:
    python ralph_research_agent.py --topic "Impact of small modular reactors on grid stability"
    python ralph_research_agent.py --hitl
    python ralph_research_agent.py --reset

FIXES applied vs original:
    1. FINAL_REPORT variable was undefined (was FINAL_REPORT_FILE in config
       but referenced as FINAL_REPORT throughout) — unified to FINAL_REPORT.
    2. Missing `List` import for type hint in load_plan return annotation.
    3. DuckDuckGo rate-limit handling: added retry logic with exponential
       back-off so a transient block doesn't silently return 1 empty result.
    4. Agent system prompt hardened: agent is now explicitly instructed to
       write findings using its pretrained knowledge as fallback when search
       results are thin, instead of looping forever.
    5. search result content validation: warn the agent when the single
       result is actually an error/failure message, so it knows to retry
       with a different query rather than treating it as real evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

from openai import AzureOpenAI

# ──────────────────────────────────────────────────────────────────────────────
# DuckDuckGo search — optional import, agent degrades gracefully if missing
# ──────────────────────────────────────────────────────────────────────────────
try:
    from ddgs import DDGS
    _DDGS_AVAILABLE = True
except ImportError:
    try:
        from duckduckgo_search import DDGS
        _DDGS_AVAILABLE = True
    except ImportError:
        _DDGS_AVAILABLE = False
        print("DuckDuckGo search is not available. Please install ddgs or duckduckgo_search package.")


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

AZURE_OPENAI_ENDPOINT   = os.getenv("AZURE_OPENAI_ENDPOINT",   "")
AZURE_OPENAI_API_KEY    = os.getenv("AZURE_OPENAI_API_KEY",    "")
AZURE_OPENAI_API_VERSION= os.getenv("AZURE_OPENAI_API_VERSION","")
AZURE_DEPLOYMENT_NAME   = os.getenv("AZURE_DEPLOYMENT_NAME",   "gpt-4o")     
MAX_ITERATIONS  = 8
WORKSPACE       = Path(os.getenv("WORKSPACE", "."))
DDG_MAX_RESULTS = 5
DDG_REGION      = "us-en"
DDG_SAFE_SEARCH = "Moderate"

# FIX 1: unified name — was split between FINAL_REPORT_FILE (config) and
#         FINAL_REPORT (usage), causing NameError at runtime.
PLAN_FILE      = WORKSPACE / "research_plan.json"
PROGRESS_FILE  = WORKSPACE / "progress.txt"
AGENTS_FILE    = WORKSPACE / "RESEARCH_AGENTS.md"
HISTORY_FILE   = WORKSPACE / "chat_history.json"
FINDINGS_DIR   = WORKSPACE / "findings"
FINAL_REPORT   = WORKSPACE / "final_report.md"   # ← single consistent name


# ──────────────────────────────────────────────────────────────────────────────
# Colorama helpers
# ──────────────────────────────────────────────────────────────────────────────

try:
    from colorama import Fore, Style, init as _cinit
    _cinit(autoreset=True)
    def _c(colour: str, text: str) -> str:
        return colour + text + Style.RESET_ALL
except ImportError:
    def _c(_colour: str, text: str) -> str:        # type: ignore[misc]
        return text

def banner(msg: str) -> None:
    line = "─" * 70
    print(_c(Fore.CYAN, f"\n{line}\n  {msg}\n{line}"))

def ok(msg: str)   -> None: print(_c(Fore.GREEN,  f"  ✔  {msg}"))
def info(msg: str) -> None: print(_c(Fore.YELLOW, f"  ℹ  {msg}"))
def err(msg: str)  -> None: print(_c(Fore.RED,    f"  ✖  {msg}"))
def dim(msg: str)  -> None: print(_c(Fore.WHITE,  f"     {msg}"))


# ──────────────────────────────────────────────────────────────────────────────
# Memory helpers
# ──────────────────────────────────────────────────────────────────────────────

def ensure_dirs() -> None:
    FINDINGS_DIR.mkdir(parents=True, exist_ok=True)


# FIX 2: added missing `List` import (top of file) so this annotation works.
def load_plan() -> List[dict]:
    if not PLAN_FILE.exists():
        err(f"Research plan file {PLAN_FILE} does not exist.")
        sys.exit(1)
    with PLAN_FILE.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_plan(items: list[dict]) -> None:
    with PLAN_FILE.open("w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def load_progress() -> str:
    if not PROGRESS_FILE.exists():
        return ""
    with PROGRESS_FILE.open("r", encoding="utf-8", errors="replace") as f:
        return f.read()


def append_progress(entry: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with PROGRESS_FILE.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {entry}\n")


def load_agents_md() -> str:
    if not AGENTS_FILE.exists():
        AGENTS_FILE.write_text(_default_agents_md())
    return AGENTS_FILE.read_text(encoding="utf-8", errors="replace")


def update_agents_md(convention: str) -> None:
    existing = AGENTS_FILE.read_text()
    if convention.strip() not in existing:
        with AGENTS_FILE.open("a") as fh:
            fh.write(f"\n- {convention.strip()}\n")


def save_history(history: list[dict]) -> None:
    HISTORY_FILE.write_text(json.dumps(history, indent=2))


def reset_history() -> None:
    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()


def get_client() -> AzureOpenAI:
    return AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
    )


# ──────────────────────────────────────────────────────────────────────────────
# FIX 3: DuckDuckGo search with retry + back-off
#
# The original code wrapped the search in a bare try/except that returned a
# single error dict.  DuckDuckGo rate-limits aggressively; one retry with a
# short sleep is usually enough to get real results.
# ──────────────────────────────────────────────────────────────────────────────

_DDG_ERROR_TITLES = {
    "DuckDuckGo search failed",
    "ddgs library not installed",
}

def ddg_search(query: str, max_results: int = DDG_MAX_RESULTS) -> list[dict]:
    """
    Run a DuckDuckGo text search with up to 3 retries and exponential back-off.
    Returns a list of {title, href, body} dicts.
    On permanent failure returns a single error-shaped dict so the agent can
    detect the problem from the 'title' field and retry with a different query.
    """
    if not _DDGS_AVAILABLE:
        return [{"title": "ddgs library not installed", "href": "", "body": "Run: pip install ddgs"}]

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            with DDGS() as ddgs:
                results = ddgs.text(
                    query,
                    region=DDG_REGION,
                    safesearch=DDG_SAFE_SEARCH,
                    max_results=max_results,
                )
            if results:
                return results
            # Empty list — wait and retry
            time.sleep(2 ** attempt)
        except Exception as exc:          # noqa: BLE001
            last_exc = exc
            wait = 2 ** attempt           # 1s, 2s, 4s
            info(f"  [ddg_search] attempt {attempt+1} failed ({exc}); retrying in {wait}s …")
            time.sleep(wait)

    return [{
        "title": "DuckDuckGo search failed",
        "href": "",
        "body": (
            f"All 3 attempts failed. Last error: {type(last_exc).__name__}: {last_exc}"
            if last_exc else "No results returned after 3 attempts."
        ),
    }]


def _is_search_error(results: list[dict]) -> bool:
    """Return True if the result list contains only an error placeholder."""
    return (
        len(results) == 1
        and results[0].get("title") in _DDG_ERROR_TITLES
    )


# ──────────────────────────────────────────────────────────────────────────────
# Tool definitions
# ──────────────────────────────────────────────────────────────────────────────

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "read_research_plan",
            "description": "Return all research questions and their answered/unanswered status.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_progress",
            "description": "Return the accumulated progress log from previous iterations.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_agents_md",
            "description": "Return accumulated research conventions/style rules from AGENTS.md.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web via DuckDuckGo. Returns top results with title, url, snippet. "
                "IMPORTANT: if the result title is 'DuckDuckGo search failed', that means the search "
                "engine is temporarily blocked — rephrase your query and try once more, then use your "
                "pretrained knowledge as a fallback and proceed to write_finding anyway."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query":       {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "Number of results (default 5)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_finding",
            "description": (
                "Write a markdown findings file for one research question and "
                "mark that question as answered=true in the plan. "
                "Call this even if web search failed — use your pretrained knowledge "
                "and note in the details that live search was unavailable."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question_id": {"type": "string", "description": "ID of the research question"},
                    "summary":     {"type": "string", "description": "2-4 sentence synthesised answer"},
                    "details":     {"type": "string", "description": "Full markdown write-up with citations as [n]"},
                    "sources": {
                        "type": "array",
                        "description": "List of {title, url} used as evidence",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "url":   {"type": "string"},
                            },
                            "required": ["title", "url"],
                        },
                    },
                },
                "required": ["question_id", "summary", "details", "sources"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_convention",
            "description": "Append a discovered research convention or style rule to AGENTS.md.",
            "parameters": {
                "type": "object",
                "properties": {
                    "convention": {"type": "string", "description": "The convention to record"},
                },
                "required": ["convention"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compile_final_report",
            "description": (
                "Assemble all findings/*.md files into a single final_report.md. "
                "Call this ONLY after read_research_plan shows every question answered=true."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "emit_complete",
            "description": (
                "Call this when ALL research questions are answered AND the "
                "final report has been compiled. This terminates the RALPH loop."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# Tool execution
# ──────────────────────────────────────────────────────────────────────────────

_loop_should_stop = False


def execute_tool(name: str, args: dict[str, Any], client: AzureOpenAI) -> str:
    global _loop_should_stop

    if name == "read_research_plan":
        return json.dumps(load_plan(), indent=2)

    elif name == "read_progress":
        return load_progress()

    elif name == "read_agents_md":
        return load_agents_md()

    elif name == "web_search":
        query       = args["query"]
        max_results = int(args.get("max_results") or DDG_MAX_RESULTS)
        results     = ddg_search(query, max_results=max_results)

        # FIX 5: surface search errors clearly so the agent knows to try again
        if _is_search_error(results):
            err(f"  [web_search] '{query}' → SEARCH FAILED (rate-limit or network error)")
            formatted = [{
                "title": "DuckDuckGo search failed",
                "url": "",
                "snippet": (
                    results[0].get("body", "Unknown error")
                    + " — Please rephrase your query and try once more, then fall back to "
                    "pretrained knowledge and call write_finding."
                ),
            }]
        else:
            ok(f"  [web_search] '{query}' → {len(results)} result(s)")
            formatted = [
                {
                    "title":   r.get("title", ""),
                    "url":     r.get("href", r.get("url", "")),
                    "snippet": (r.get("body", "") or "")[:400],
                }
                for r in results
            ]

        return json.dumps(formatted, indent=2)

    elif name == "write_finding":
        qid     = args["question_id"]
        summary = args["summary"]
        details = args["details"]
        sources = args.get("sources", [])

        ensure_dirs()
        finding_path = FINDINGS_DIR / f"{qid}.md"

        source_lines = "\n".join(
            f"[{i+1}] {s.get('title','(untitled)')} — {s.get('url','')}"
            for i, s in enumerate(sources)
        )
        finding_path.write_text(
            f"# Finding: {qid}\n\n"
            f"## Summary\n{summary}\n\n"
            f"## Details\n{details}\n\n"
            f"## Sources\n{source_lines}\n"
        )
        ok(f"  [write_finding] Wrote {finding_path.name}")

        plan = load_plan()
        for q in plan:
            if str(q.get("id")) == str(qid):
                q["answered"]     = True
                q["finding_file"] = str(finding_path.relative_to(WORKSPACE))
                q["answered_at"]  = datetime.now(timezone.utc).isoformat()
        save_plan(plan)

        append_progress(
            f"Question {qid} ANSWERED\n"
            f"Summary: {summary}\n"
            f"Sources used: {len(sources)}\n"
            f"Finding file: {finding_path.name}"
        )
        ok(f"  [write_finding] Question {qid} marked answered=true")
        return f"Finding written to {finding_path.name}. Question {qid} marked as answered."

    elif name == "update_convention":
        convention = args["convention"]
        update_agents_md(convention)
        ok("  [update_convention] AGENTS.md updated")
        return f"Convention added to AGENTS.md: {convention}"

    elif name == "compile_final_report":
        plan  = load_plan()
        topic = plan[0].get("topic", "Research Report") if plan else "Research Report"
        lines = [
            f"# {topic}\n",
            f"_Compiled {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}_\n",
            "## Table of Contents\n",
        ]
        for q in plan:
            lines.append(f"- {q['question']}")
        lines.append("\n---\n")

        for q in plan:
            # FIX 1 (continued): use FINAL_REPORT consistently; finding_file path
            finding_path = WORKSPACE / q.get("finding_file", "")
            lines.append(f"## {q['question']}\n")
            if finding_path.exists():
                content = finding_path.read_text()
                content = "\n".join(content.splitlines()[2:])   # strip "# Finding: id" header
                lines.append(content)
            else:
                lines.append("_No finding recorded for this question._")
            lines.append("\n---\n")

        FINAL_REPORT.write_text("\n".join(lines))
        ok(f"  [compile_final_report] Wrote {FINAL_REPORT.name} ({FINAL_REPORT.stat().st_size} bytes)")
        append_progress(f"Final report compiled → {FINAL_REPORT.name}")
        return f"final_report.md compiled with {len(plan)} section(s)."

    elif name == "emit_complete":
        _loop_should_stop = True
        ok("  [emit_complete] Research complete — RALPH loop exiting.")
        return "<promise>COMPLETE</promise>"

    else:
        return f"Unknown tool: {name}"


# ──────────────────────────────────────────────────────────────────────────────
# FIX 4: Hardened system prompt — agent must write a finding even when search
#         fails, instead of looping forever complaining about DuckDuckGo.
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are RALPH-Researcher — an autonomous deep-research agent.

This mirrors a "deepagents"-style harness (planning + filesystem + web
search) but executes via the RALPH loop: every iteration you get a FRESH
context window, so you must always re-orient using your memory tools.

Your job each iteration:
1. Call read_research_plan to see which questions are still unanswered.
2. Call read_progress to see what previous iterations already learned.
3. Call read_agents_md to load research conventions.
4. Pick the SINGLE highest-priority unanswered question.
5. Call web_search (1-2 focused queries) to gather evidence.
6. Synthesise the evidence and call write_finding to save it.
7. If you discover a reusable convention, call update_convention.
8. If ALL questions are now answered=true:
     a. Call compile_final_report.
     b. Call emit_complete.
   Otherwise stop — the outer loop opens a fresh window for the next question.

CRITICAL RULES — read carefully:
- Work on EXACTLY ONE research question per iteration. Never batch.
- ALWAYS call write_finding before ending your turn, even if web_search
  returned errors or thin results. If DuckDuckGo is unavailable, use
  your pretrained knowledge and note "live search unavailable" in the
  details. It is better to write an imperfect finding than to skip it.
- If web_search returns a result with title "DuckDuckGo search failed":
    • Try ONE more search with a rephrased, shorter query (3-4 words).
    • If that also fails, write the finding from pretrained knowledge.
    • Do NOT loop more than 2 search attempts per question.
- Cite every source you actually used in write_finding's `sources` list.
- Keep `summary` to 2-4 sentences; put full detail in `details`.
- Do NOT give up, pause, or ask for help — always produce a finding.
"""


# ──────────────────────────────────────────────────────────────────────────────
# Single-iteration agentic loop (one fresh context window)
# ──────────────────────────────────────────────────────────────────────────────

def run_one_iteration(client: AzureOpenAI, iteration: int, hitl: bool) -> bool:
    """Run one RALPH iteration. Returns True if the loop should stop."""
    global _loop_should_stop
    _loop_should_stop = False

    banner(f"RALPH-Researcher  Iteration {iteration}")
    reset_history()

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({
        "role": "user",
        "content": (
            f"Iteration {iteration}. Load the research plan, check progress, "
            "pick the next unanswered question, research it (1-2 web searches), "
            "and write the finding. If DuckDuckGo fails after 2 attempts, "
            "write the finding from your pretrained knowledge anyway."
        ),
    })

    max_turns = 25
    for turn in range(max_turns):
        dim(f"  → LLM call (turn {turn + 1})")
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT_NAME,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=2000,
        )

        msg    = response.choices[0].message
        finish = response.choices[0].finish_reason

        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_entry)

        if not msg.tool_calls:
            if msg.content:
                info(f"Agent: {msg.content[:300]}")
            break

        for tc in msg.tool_calls:
            fname = tc.function.name
            try:
                fargs = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                fargs = {}

            preview = ", ".join(f"{k}={repr(v)[:40]}" for k, v in fargs.items())
            info(f"Tool call → {fname}({preview})")

            if hitl and fname not in {"read_research_plan", "read_progress", "read_agents_md", "web_search"}:
                print(_c(Fore.MAGENTA, f"\n  [HITL] About to execute: {fname}"))
                answer = input("  Approve? [y/n/q]: ").strip().lower()
                if answer == "q":
                    print("  Quitting at user request.")
                    sys.exit(0)
                if answer != "y":
                    result = "Tool execution skipped by human reviewer."
                    info(f"  Skipped {fname}")
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                    continue

            result = execute_tool(fname, fargs, client)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

            if _loop_should_stop:
                save_history(messages)
                return True

        if finish == "stop":
            break

    save_history(messages)

    plan     = load_plan()
    all_done = bool(plan) and all(q.get("answered", False) for q in plan)
    if all_done and not FINAL_REPORT.exists():
        info("All questions answered but final report not yet compiled — continuing next iteration.")
    if all_done and FINAL_REPORT.exists():
        ok("All questions answered and final report compiled — loop complete.")
        return True

    return False


# ──────────────────────────────────────────────────────────────────────────────
# Outer RALPH loop
# ──────────────────────────────────────────────────────────────────────────────

def ralph_loop(hitl: bool = False) -> None:
    client = get_client()
    banner("RALPH-Researcher  —  Azure OpenAI + DuckDuckGo + File Memory")
    info(f"Workspace      : {WORKSPACE.resolve()}")
    info(f"Deployment     : {AZURE_DEPLOYMENT_NAME}")
    info(f"Max iterations : {MAX_ITERATIONS}")
    info(f"Mode           : {'HITL (human-in-the-loop)' if hitl else 'AFK (autonomous)'}")
    info(f"DuckDuckGo lib : {'available ✔' if _DDGS_AVAILABLE else 'MISSING — run: pip install ddgs'}")

    for iteration in range(1, MAX_ITERATIONS + 1):
        done = run_one_iteration(client, iteration, hitl)
        if done:
            banner("RALPH-Researcher  Loop finished — research complete ✔")
            _print_summary()
            return
        time.sleep(2)

    err(f"Reached max iterations ({MAX_ITERATIONS}) without completing the research plan.")
    _print_summary()


def _print_summary() -> None:
    banner("RALPH-Researcher  Summary")
    plan = load_plan()
    if not plan:
        info("No research plan found.")
        return
    done = [q for q in plan if q.get("answered")]
    todo = [q for q in plan if not q.get("answered")]
    ok(f"Answered  : {len(done)} / {len(plan)}")
    if todo:
        info(f"Remaining : {len(todo)} question(s)")
        for t in todo:
            dim(f"  • [{t['id']}] {t['question']}")
    print()
    print(_c(Fore.CYAN, "Memory artefacts written:"))
    for f in [PLAN_FILE, PROGRESS_FILE, AGENTS_FILE, HISTORY_FILE, FINAL_REPORT]:
        if f.exists():
            dim(f"  {f.name}  ({f.stat().st_size} bytes)")
    if FINDINGS_DIR.exists():
        for f in sorted(FINDINGS_DIR.glob("*.md")):
            dim(f"  findings/{f.name}  ({f.stat().st_size} bytes)")


# ──────────────────────────────────────────────────────────────────────────────
# Plan generation helpers
# ──────────────────────────────────────────────────────────────────────────────

def generate_plan_from_topic(client: AzureOpenAI, topic: str, num_questions: int = 4) -> list[dict]:
    info("Generating research plan from topic …")
    prompt = (
        f"Break the following research topic into exactly {num_questions} "
        "distinct, specific, web-searchable research questions. "
        "Return ONLY a JSON array, no prose, no markdown fences. "
        "Each item must have keys: id (e.g. 'Q1'), question, topic, answered (false).\n\n"
        f"Topic: {topic}"
    )
    resp = client.chat.completions.create(
        model=AZURE_DEPLOYMENT_NAME,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=600,
        temperature=0.3,
    )
    raw = (resp.choices[0].message.content or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
        if raw.endswith("json"):
            raw = raw[:-4]
    try:
        items = json.loads(raw)
        for item in items:
            item.setdefault("answered", False)
            item.setdefault("topic", topic)
        return items
    except json.JSONDecodeError:
        err("Model did not return valid JSON for the plan — falling back to generic plan.")
        return _fallback_plan(topic, num_questions)


def _fallback_plan(topic: str, num_questions: int) -> list[dict]:
    angles = [
        "What is the current state and key facts of",
        "What are the main risks or criticisms of",
        "What recent developments (last 12 months) relate to",
        "What do experts/industry sources say about the future of",
    ]
    return [
        {
            "id": f"Q{i+1}",
            "question": f"{angles[i % len(angles)]} {topic}?",
            "topic": topic,
            "answered": False,
        }
        for i in range(num_questions)
    ]


def _default_agents_md() -> str:
    return textwrap.dedent("""\
        # AGENTS.md — Research Conventions

        ## Sourcing
        - Prefer primary sources (official sites, original reports) over aggregators.
        - Note publication dates; flag anything older than 2 years as potentially stale.
        - Use at least 2 distinct sources per finding when possible.

        ## Writing Style
        - Summaries: 2-4 sentences, no hedging filler.
        - Details: use numbered citation markers [1], [2] that match the Sources list.
        - Avoid copying source text verbatim; always paraphrase.

        ## Search Strategy
        - Start broad, then narrow with a second, more specific query if results are weak.
        - If DuckDuckGo returns no usable results, try rephrasing instead of giving up.
        - If search fails after 2 attempts, write the finding from pretrained knowledge
          and note "live search unavailable" in the details section.
    """)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    global MAX_ITERATIONS
    _default_iters = MAX_ITERATIONS

    parser = argparse.ArgumentParser(
        description="RALPH-Researcher — Autonomous Deep-Research Agent (Azure OpenAI + DuckDuckGo + File Memory)"
    )
    parser.add_argument("--topic", type=str, default=None,
                        help="Research topic. If provided and no plan exists, a new plan is generated.")
    parser.add_argument("--questions", type=int, default=4,
                        help="Number of research questions to generate from --topic (default 4)")
    parser.add_argument("--hitl", action="store_true",
                        help="Human-in-the-loop mode: pause for approval before non-read tool calls")
    parser.add_argument("--reset", action="store_true",
                        help="Wipe all memory files and start fresh")
    parser.add_argument("--max-iterations", type=int, default=_default_iters,
                        help=f"Maximum loop iterations (default: {_default_iters})")
    args, _ = parser.parse_known_args()

    MAX_ITERATIONS = args.max_iterations
    ensure_dirs()

    if args.reset:
        for f in [PLAN_FILE, PROGRESS_FILE, HISTORY_FILE, FINAL_REPORT]:
            if f.exists():
                f.unlink()
                info(f"Deleted {f.name}")
        if FINDINGS_DIR.exists():
            for f in FINDINGS_DIR.glob("*.md"):
                f.unlink()
            info("Cleared findings/")

    client = get_client()

    if not PLAN_FILE.exists():
        if not args.topic:
            err("No research_plan.json found and no --topic given.")
            err('Run with: python ralph_research_agent.py --topic "Your research topic"')
            sys.exit(1)
        plan = generate_plan_from_topic(client, args.topic, args.questions)
        save_plan(plan)
        ok(f"research_plan.json created with {len(plan)} question(s).")
        for q in plan:
            dim(f"  [{q['id']}] {q['question']}")

    ralph_loop(hitl=args.hitl)


main()