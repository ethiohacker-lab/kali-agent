#!/usr/bin/env python3
"""
Free AI Terminal Agent — 100% free LLM backend via freelm.
Uses freelm's OpenAI-compatible shim so the existing agent code stays almost unchanged.
"""

import os
import sys
import json
import subprocess
import argparse
from typing import Any
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.markdown import Markdown
from rich.prompt import Confirm

# freelm's drop-in replacement for the OpenAI SDK
from freelm.compat import OpenAI

console = Console()

# ----------------------------- Config -----------------------------

# "auto" lets freelm pick the best available free model across providers
MODEL = os.environ.get("AGENT_MODEL", "auto")
MAX_OUTPUT_CHARS = 8000
MAX_ITERATIONS = 15
COMMAND_TIMEOUT = 120
CONFIRM_DESTRUCTIVE = True

DESTRUCTIVE_PATTERNS = [
    "rm ", "rm -", "rmdir", "mkfs", "dd if=", ":(){", "shutdown",
    "reboot", "> /dev/sd", "chmod -R 777 /", "mv /*", "sudo rm",
    "format ", "del /", "taskkill", "kill -9 1", "> /etc/",
]

# ----------------------------- Tool Definition -----------------------------

TOOLS = [{
    "type": "function",
    "function": {
        "name": "run_command",
        "description": (
            "Execute a shell command in the terminal and return its stdout, stderr, "
            "and exit code. Use this to inspect the system, run programs, read files, etc."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to execute."},
                "reason": {"type": "string", "description": "Short explanation of why."},
            },
            "required": ["command", "reason"],
        },
    },
}]

# ----------------------------- Command Execution -----------------------------

def is_destructive(command: str) -> bool:
    low = command.lower()
    return any(p in low for p in DESTRUCTIVE_PATTERNS)


def run_command(command: str) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            command, shell=True, capture_output=True, text=True,
            timeout=COMMAND_TIMEOUT, cwd=os.getcwd(),
        )
        stdout, stderr, code = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired:
        return {"stdout": "", "stderr": f"Timed out after {COMMAND_TIMEOUT}s.", "exit_code": -1}
    except Exception as e:
        return {"stdout": "", "stderr": f"Execution error: {e}", "exit_code": -1}

    return {
        "stdout": stdout[:MAX_OUTPUT_CHARS],
        "stderr": stderr[:MAX_OUTPUT_CHARS],
        "exit_code": code,
    }


def execute_tool(name: str, args: dict) -> str:
    if name != "run_command":
        return f"Unknown tool: {name}"

    command = args.get("command", "").strip()
    reason = args.get("reason", "")

    console.print(Panel(
        Syntax(command, "bash", theme="monokai", word_wrap=True),
        title=f"[bold yellow]▶ Running[/] [dim]({reason})[/]",
        border_style="yellow",
    ))

    if CONFIRM_DESTRUCTIVE and is_destructive(command):
        console.print("[bold red]⚠  This command looks destructive![/]")
        if not Confirm.ask("Run anyway?", default=False):
            return json.dumps({"stdout": "", "stderr": "User denied.", "exit_code": 1})

    result = run_command(command)

    if result["stdout"]:
        console.print(Panel(result["stdout"], title="[green]stdout[/]",
                            border_style="green", expand=False))
    if result["stderr"]:
        console.print(Panel(result["stderr"], title="[red]stderr[/]",
                            border_style="red", expand=False))
    console.print(f"[dim]exit code: {result['exit_code']}[/]\n")

    return json.dumps(result)

# ----------------------------- Agent Loop -----------------------------

SYSTEM_PROMPT = """You are an autonomous terminal-control AI agent.
You have ONE tool: `run_command`, which executes a shell command and returns its output.

Rules:
- Always call run_command to inspect state; never guess about the system.
- Explain your reasoning briefly in the `reason` field of every tool call.
- After executing commands, analyze stdout/stderr/exit code and decide next step.
- Prefer safe, read-only commands first (ls, pwd, cat, ps, etc.).
- Avoid destructive operations unless explicitly asked.
- When the task is complete, respond with a short summary and DO NOT call more tools."""


class FreeAgent:
    def __init__(self):
        # freelm.compat.OpenAI ignores api_key/base_url and routes to free providers
        self.client = OpenAI()
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def run(self, user_msg: str) -> str:
        self.messages.append({"role": "user", "content": user_msg})

        for _ in range(MAX_ITERATIONS):
            try:
                resp = self.client.chat.completions.create(
                    model=MODEL,
                    messages=self.messages,
                    tools=TOOLS,
                    tool_choice="auto",
                )
            except Exception as e:
                return f"[bold red]LLM call failed:[/] {e}\n\nCheck your free API key(s) and network."

            msg = resp.choices[0].message
            self.messages.append(msg.model_dump(exclude_none=True))

            if not msg.tool_calls:
                return msg.content or "(no response)"

            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = execute_tool(tc.function.name, args)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        return "(reached max iterations — task may be incomplete)"

# ----------------------------- Main -----------------------------

def main():
    global CONFIRM_DESTRUCTIVE

    ap = argparse.ArgumentParser(description="Free AI Terminal Agent (freelm backend)")
    ap.add_argument("task", nargs="?", help="One-shot task; omit for interactive mode")
    ap.add_argument("--no-confirm", action="store_true", help="Skip confirmation for destructive commands")
    args = ap.parse_args()

    if args.no_confirm:
        CONFIRM_DESTRUCTIVE = False

    console.print(Panel.fit(
        f"[bold cyan]Free AI Terminal Agent[/]\n"
        f"backend=[green]freelm (auto-failover)[/]  model=[green]{MODEL}[/]\n"
        f"cwd=[dim]{os.getcwd()}[/]",
        border_style="cyan",
    ))

    agent = FreeAgent()

    if args.task:
        console.print(f"\n[bold]Task:[/] {args.task}\n")
        answer = agent.run(args.task)
        console.print(Panel(Markdown(answer), title="[bold cyan]Agent[/]", border_style="cyan"))
        return

    console.print("[dim]Interactive mode. Type 'exit' to quit.[/]\n")
    while True:
        try:
            user = console.input("[bold blue]you ›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not user or user.lower() in {"exit", "quit"}:
            break
        answer = agent.run(user)
        console.print(Panel(Markdown(answer), title="[bold cyan]agent[/]", border_style="cyan"))
        console.print()


if __name__ == "__main__":
    main()
