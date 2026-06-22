
"""
RALPH Loop Agentic AI — Azure OpenAI + File-Based Memory
=========================================================
Use Case: Autonomous Bug-Triage & Code-Review Agent
 
The agent reads a PRD (prd.json), picks one bug/task per iteration,
analyses the code snippet, writes a fix plan and patch, marks the PRD
item as passes=True, appends a progress note, and loops until done.
 
Memory strategy (RALPH-canonical):
  - prd.json         → living TODO / completion tracker
  - progress.txt     → inter-iteration memory (what was done & why)
  - AGENTS.md        → conventions the agent accumulates over time
  - chat_history.json→ short-term within-iteration tool-call context
 
Run:
  python ralph_agent.py            # runs up to MAX_ITERATIONS iterations
  python ralph_agent.py --hitl     # pauses for human approval after each step
  python ralph_agent.py --reset    # wipes progress and starts fresh
"""

from __future__ import annotations 
import argparse 
import json 
import os 
import sys
import textwrap
import time 
from datetime import datetime , timezone
from pathlib import Path 
from typing import Any 

from openai import AzureOpenAI

# config 


AZURE_OPENAI_ENDPOINT   = os.getenv("AZURE_OPENAI_ENDPOINT",   "")
AZURE_OPENAI_API_KEY    = os.getenv("AZURE_OPENAI_API_KEY",    "")
AZURE_OPENAI_API_VERSION= os.getenv("AZURE_OPENAI_API_VERSION","")
AZURE_DEPLOYMENT_NAME   = os.getenv("AZURE_DEPLOYMENT_NAME",   "gpt-4o")       

MAX_ITERATIONS = 10
WORKSPACE = Path(os.getenv("RALPH_WORKSPACE","."))

# Memory files (RALPH-canonical names)
PRD_FILE       = WORKSPACE / "prd.json"
PROGRESS_FILE  = WORKSPACE / "progress.txt"
AGENTS_FILE    = WORKSPACE / "AGENTS.md"
HISTORY_FILE   = WORKSPACE / "chat_history.json"


# colour helpers
 
try:
    from colorama import Fore, Style, init as _cinit
    _cinit(autoreset=True)
    def _c(colour: str, text: str) -> str:
        return colour + text + Style.RESET_ALL
except ImportError:
    def _c(_colour: str, text: str) -> str:          # type: ignore[misc]
        return text
 
def banner(msg: str) -> None:
    line = "─" * 68
    print(_c(Fore.CYAN, f"\n{line}\n  {msg}\n{line}"))
 
def ok(msg: str)   -> None: print(_c(Fore.GREEN,  f"  ✔  {msg}"))
def info(msg: str) -> None: print(_c(Fore.YELLOW, f"  ℹ  {msg}"))
def err(msg: str)  -> None: print(_c(Fore.RED,    f"  ✖  {msg}"))
def dim(msg: str)  -> None: print(_c(Fore.WHITE,  f"     {msg}"))
 

 # Memory helpers

 
def load_prd() -> list[dict]:
    """Load PRD items from prd.json. Creates a sample PRD if none exists."""
    if not PRD_FILE.exists():
        info("No prd.json found — creating sample bug-triage PRD …")
        sample = _sample_prd()
        PRD_FILE.write_text(json.dumps(sample, indent=2))
    return json.loads(PRD_FILE.read_text())
 
 
def save_prd(items: list[dict]) -> None:
    PRD_FILE.write_text(json.dumps(items, indent=2))
 
 
def load_progress() -> str:
    """Return the full progress log as a string."""
    if not PROGRESS_FILE.exists():
        return "(No progress recorded yet.)"
    return PROGRESS_FILE.read_text()
 
 
def append_progress(entry: str) -> None:
    """Append a timestamped entry to progress.txt."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    block = f"\n[{ts}]\n{entry}\n"
    with PROGRESS_FILE.open("a") as fh:
        fh.write(block)
 
 
def load_agents_md() -> str:
    if not AGENTS_FILE.exists():
        AGENTS_FILE.write_text(_default_agents_md())
    return AGENTS_FILE.read_text()
 
 
def update_agents_md(new_convention: str) -> None:
    """Append a discovered convention to AGENTS.md."""
    existing = AGENTS_FILE.read_text()
    if new_convention.strip() not in existing:
        with AGENTS_FILE.open("a") as fh:
            fh.write(f"\n- {new_convention.strip()}\n")
 
 
def load_history() -> list[dict]:
    """Load short-term chat history for the current iteration."""
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text())
    except json.JSONDecodeError:
        return []
 
 
def save_history(history: list[dict]) -> None:
    HISTORY_FILE.write_text(json.dumps(history, indent=2))
 
 
def reset_history() -> None:
    """Clear per-iteration chat history (fresh context window per loop)."""
    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()
 

 # Azure Client 

def get_client() -> AzureOpenAI:
    """Initialize and return an Azure OpenAI client."""
    return AzureOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION,
    )


# Tool definitions (functiona-calling schema)

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "read_prd",
            "description": "Return all PRD items and their current pass/fail status.",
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
            "description": "Return the project conventions from AGENTS.md.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyse_bug",
            "description": (
                "Analyse a code snippet for the given bug description and return "
                "a structured diagnosis and fix plan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prd_id":      {"type": "string", "description": "PRD item ID"},
                    "bug_desc":    {"type": "string", "description": "Description of the bug"},
                    "code_snippet":{"type": "string", "description": "The buggy code snippet"},
                },
                "required": ["prd_id", "bug_desc", "code_snippet"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_fix",
            "description": "Write and validate a code fix, then mark the PRD item as passed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prd_id":      {"type": "string", "description": "PRD item ID to mark done"},
                    "fix_code":    {"type": "string", "description": "Fixed code snippet"},
                    "explanation": {"type": "string", "description": "Plain-English explanation of the fix"},
                },
                "required": ["prd_id", "fix_code", "explanation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_convention",
            "description": "Append a newly discovered coding convention or pattern to AGENTS.md.",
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
            "name": "emit_complete",
            "description": (
                "Call this when ALL PRD items have passes=true. "
                "This terminates the Ralph loop."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

# Tool execution 

_loop_should_stop = False   # set to True by emit_complete
 
 
def execute_tool(name: str, args: dict[str, Any], client: AzureOpenAI) -> str:
    """Dispatch tool calls and return a string result for the next message."""
    global _loop_should_stop
 
    if name == "read_prd":
        items = load_prd()
        return json.dumps(items, indent=2)
 
    elif name == "read_progress":
        return load_progress()
 
    elif name == "read_agents_md":
        return load_agents_md()
 
    elif name == "analyse_bug":
        prd_id      = args["prd_id"]
        bug_desc    = args["bug_desc"]
        code_snippet= args["code_snippet"]
        # Ask Azure OpenAI to analyse (inner call — no tools, just analysis)
        analysis_prompt = (
            f"You are a senior code reviewer.\n\n"
            f"Bug: {bug_desc}\n\nCode:\n```\n{code_snippet}\n```\n\n"
            "Provide:\n"
            "1. Root-cause analysis (3–5 sentences)\n"
            "2. Exact fix with corrected code\n"
            "3. How to verify the fix (test steps)\n"
            "Be concise."
        )
        resp = client.chat.completions.create(
            model=AZURE_DEPLOYMENT_NAME,
            messages=[{"role": "user", "content": analysis_prompt}],
            max_tokens=800,
        )
        result = resp.choices[0].message.content or ""
        ok(f"  [analyse_bug] PRD-{prd_id}: analysis complete")
        return result
 
    elif name == "write_fix":
        prd_id      = args["prd_id"]
        fix_code    = args["fix_code"]
        explanation = args["explanation"]
 
        # Save fix to a file
        fix_path = WORKSPACE / f"fix_{prd_id}.py"
        fix_path.write_text(
            f'"""Fix for PRD item {prd_id}\n\n{explanation}\n"""\n\n{fix_code}\n'
        )
        ok(f"  [write_fix] Wrote fix → {fix_path.name}")
 
        # Mark PRD item done
        items = load_prd()
        for item in items:
            if str(item.get("id")) == str(prd_id):
                item["passes"] = True
                item["fix_file"] = str(fix_path.name)
                item["fixed_at"] = datetime.now(timezone.utc).isoformat()
        save_prd(items)
 
        # Append to progress
        append_progress(
            f"PRD-{prd_id} FIXED\n"
            f"Explanation: {explanation}\n"
            f"Fix file: {fix_path.name}"
        )
        ok(f"  [write_fix] PRD-{prd_id} marked passes=true in prd.json")
        return f"Fix written to {fix_path.name}. PRD-{prd_id} marked as passed."
 
    elif name == "update_convention":
        convention = args["convention"]
        update_agents_md(convention)
        ok(f"  [update_convention] AGENTS.md updated")
        return f"Convention added to AGENTS.md: {convention}"
 
    elif name == "emit_complete":
        _loop_should_stop = True
        ok("  [emit_complete] All PRD items complete — Ralph loop exiting.")
        return "<promise>COMPLETE</promise>"
 
    else:
        return f"Unknown tool: {name}"
 
 
 
SYSTEM_PROMPT = """\
You are RALPH — an autonomous bug-triage and code-review agent.
 
Your job each iteration:
1. Call read_prd to see which items still need work (passes=false).
2. Call read_progress to understand what was done previously.
3. Call read_agents_md to load project conventions.
4. Pick the SINGLE highest-priority open PRD item.
5. Call analyse_bug with the code snippet from the PRD item.
6. Call write_fix with the corrected code and plain-English explanation.
7. If you notice a reusable pattern/convention, call update_convention.
8. If ALL items now have passes=true, call emit_complete. Otherwise stop —
   the outer loop will start you fresh for the next item.
 
Rules:
- Work on EXACTLY ONE PRD item per iteration. Never batch items.
- Do NOT fabricate tool results. Always call the tool, then use its output.
- Keep explanations concise (3–6 sentences max).
- Quality over speed. If a fix needs more analysis, analyse first.
"""
 
 
def run_one_iteration(client: AzureOpenAI, iteration: int, hitl: bool) -> bool:
    """
    Run one Ralph iteration (one fresh context window).
    Returns True if the loop should stop (all done or emit_complete called).
    """
    global _loop_should_stop
    _loop_should_stop = False
 
    banner(f"RALPH  Iteration {iteration}")
    reset_history()   # fresh context window per loop
 
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Seed with a brief user trigger
    messages.append({
        "role": "user",
        "content": (
            f"Iteration {iteration}. Load the PRD, check progress, "
            "pick the next open task, fix it, and commit."
        ),
    })
 
    max_turns = 20   # guard against runaway tool loops
    for turn in range(max_turns):
        dim(f"  → LLM call (turn {turn + 1})")
        response = client.chat.completions.create(
            model=AZURE_DEPLOYMENT_NAME,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=1500,
        )
 
        msg = response.choices[0].message
        finish = response.choices[0].finish_reason
 
        # Append assistant message (preserving tool_calls if present)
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
 
        # No tool calls → agent finished its turn
        if not msg.tool_calls:
            if msg.content:
                info(f"Agent: {msg.content[:300]}")
            break
 
        # Process each tool call
        for tc in msg.tool_calls:
            fname = tc.function.name
            try:
                fargs = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                fargs = {}
 
            info(f"Tool call → {fname}({', '.join(f'{k}={repr(v)[:40]}' for k, v in fargs.items())})")
 
            if hitl and fname not in {"read_prd", "read_progress", "read_agents_md"}:
                print(_c(Fore.MAGENTA, f"\n  [HITL] About to execute: {fname}"))
                answer = input("  Approve? [y/n/q]: ").strip().lower()
                if answer == "q":
                    print("  Quitting at user request.")
                    sys.exit(0)
                if answer != "y":
                    result = "Tool execution skipped by human reviewer."
                    info(f"  Skipped {fname}")
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                    continue
 
            result = execute_tool(fname, fargs, client)
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })
 
            if _loop_should_stop:
                save_history(messages)
                return True   # emit_complete was called
 
        if finish == "stop":
            break
 
    save_history(messages)
 
    # Check if all items are done (in case emit_complete wasn't explicitly called)
    items = load_prd()
    all_done = all(item.get("passes", False) for item in items)
    if all_done:
        ok("All PRD items are passes=true — loop complete.")
        return True
 
    return False
 


def ralph_loop(hitl: bool = False) -> None:
    client = get_client()
    banner("RALPH  Autonomous Bug-Triage Agent  —  Azure OpenAI + File Memory")
    info(f"Workspace : {WORKSPACE.resolve()}")
    info(f"Deployment: {AZURE_DEPLOYMENT_NAME}")
    info(f"Max iters : {MAX_ITERATIONS}")
    info(f"Mode      : {'HITL (human-in-the-loop)' if hitl else 'AFK (autonomous)'}")
 
    for iteration in range(1, MAX_ITERATIONS + 1):
        done = run_one_iteration(client, iteration, hitl)
        if done:
            banner("RALPH  Loop finished — all tasks complete ✔")
            _print_summary()
            return
        # Brief pause between iterations (be polite to the API)
        time.sleep(2)
 
    err(f"Reached max iterations ({MAX_ITERATIONS}) without completing all items.")
    _print_summary()
 
 
def _print_summary() -> None:
    banner("RALPH  Summary")
    try:
        items = load_prd()
        done  = [i for i in items if i.get("passes")]
        todo  = [i for i in items if not i.get("passes")]
        ok(f"Completed : {len(done)} / {len(items)}")
        if todo:
            info(f"Remaining : {len(todo)} item(s)")
            for t in todo:
                dim(f"  • [{t['id']}] {t['description']}")
        print()
        print(_c(Fore.CYAN, "Memory files written:"))
        for f in [PRD_FILE, PROGRESS_FILE, AGENTS_FILE, HISTORY_FILE]:
            if f.exists():
                dim(f"  {f.name}  ({f.stat().st_size} bytes)")
    except Exception as exc:
        err(f"Could not read summary: {exc}")
 
 
def _sample_prd() -> list[dict]:
    """A realistic bug-triage PRD with 4 items."""
    return [
        {
            "id": "B001",
            "category": "bug",
            "priority": "high",
            "description": "Off-by-one error in pagination: last page is skipped",
            "code_snippet": textwrap.dedent("""\
                def get_page_items(items, page, page_size):
                    start = page * page_size          # bug: should be (page-1)*page_size
                    end   = start + page_size
                    return items[start:end]
            """),
            "steps_to_verify": [
                "Call get_page_items(list(range(10)), 1, 3) → should return [0, 1, 2]",
                "Call get_page_items(list(range(10)), 3, 3) → should return [6, 7, 8]",
            ],
            "passes": False,
        },
        {
            "id": "B002",
            "category": "bug",
            "priority": "high",
            "description": "Division by zero when input list is empty in average() function",
            "code_snippet": textwrap.dedent("""\
                def average(numbers):
                    return sum(numbers) / len(numbers)   # raises ZeroDivisionError if empty
            """),
            "steps_to_verify": [
                "average([]) → should return 0 or raise ValueError with message",
                "average([1, 2, 3]) → should return 2.0",
            ],
            "passes": False,
        },
        {
            "id": "B003",
            "category": "bug",
            "priority": "medium",
            "description": "SQL injection vulnerability: user input concatenated directly into query string",
            "code_snippet": textwrap.dedent("""\
                def get_user(conn, username):
                    query = f\"SELECT * FROM users WHERE name = '{username}'\"  # SQL injection!
                    return conn.execute(query).fetchone()
            """),
            "steps_to_verify": [
                "Input \"'; DROP TABLE users; --\" must not execute DDL",
                "Normal usernames still return correct rows",
            ],
            "passes": False,
        },
        {
            "id": "B004",
            "category": "bug",
            "priority": "low",
            "description": "Resource leak: file handle never closed when exception is raised",
            "code_snippet": textwrap.dedent("""\
                def read_config(path):
                    f = open(path)           # never closed on exception
                    data = f.read()
                    config = json.loads(data)
                    f.close()
                    return config
            """),
            "steps_to_verify": [
                "Pass a path to a malformed JSON file → file handle must be closed",
                "Normal JSON files still parse correctly",
            ],
            "passes": False,
        },
    ]
 

 
def _default_agents_md() -> str:
    return textwrap.dedent("""\
        # AGENTS.md — Project Conventions
 
        ## Code Style
        - Use Python 3.10+ syntax.
        - All functions must have type hints.
        - Prefer explicit error messages over bare exceptions.
 
        ## Testing
        - Each fix must include at least one doctest or inline verification comment.
 
        ## Security
        - Never concatenate user input into SQL queries; use parameterised queries.
 
        ## File Handling
        - Always use context managers (with open(...)) for file I/O.
    """)
 
 


def main() -> None:
    global MAX_ITERATIONS               # must be declared before any reference
    _default_iters = MAX_ITERATIONS
    parser = argparse.ArgumentParser(
        description="RALPH — Autonomous Bug-Triage Agent (Azure OpenAI + File Memory)"
    )
    parser.add_argument(
        "--hitl", action="store_true",
        help="Human-in-the-loop mode: pause for approval before each tool call"
    )
    parser.add_argument(
        "--reset", action="store_true",
        help="Wipe all memory files and start fresh"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=_default_iters,
        help=f"Maximum loop iterations (default: {_default_iters})"
    )
    # Use parse_known_args to ignore unexpected args (e.g. Jupyter's --f=...)
    args, _ = parser.parse_known_args()
 
    MAX_ITERATIONS = args.max_iterations
 
    if args.reset:
        for f in [PRD_FILE, PROGRESS_FILE, HISTORY_FILE]:
            if f.exists():
                f.unlink()
                info(f"Deleted {f.name}")
        # Regenerate sample PRD
        items = _sample_prd()
        PRD_FILE.write_text(json.dumps(items, indent=2))
        ok("Fresh prd.json written. AGENTS.md preserved.")
 
    ralph_loop(hitl=args.hitl)
 
 

if __name__ == "__main__":
  main()
  