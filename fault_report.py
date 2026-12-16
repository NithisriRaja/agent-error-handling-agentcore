"""Inject faults into the agent and write the test report.

    python fault_report.py                 offline script as the model
    python fault_report.py --llm domo      Domo AI as the model (uses Domo credits)

Exits with an error if either acceptance target is missed.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from agent.faults import FOREVER, DownKnowledgeBase, FaultyLLM, FaultyTools
from agent.graph import MAX_STEPS, build_agent
from agent.knowledge import LocalKnowledgeBase, WithBackup
from agent.llm import DomoLLM, LLM, ScriptedLLM, llm_from_env

QUESTION = "My headphones from order ORD-1001 crackle. Can I still return them, and what is the time limit?"
CUSTOMER = "C001"
RECOVERY_TARGET = 4


@dataclass
class Fault:
    name: str
    recovery: str
    llm: dict  # arguments for FaultyLLM
    order_timeouts: int = 0
    knowledge_base_down: bool = False


FAULTS = [
    Fault("Order system times out twice", "Retry with a growing wait", {}, order_timeouts=2),
    Fault("Model reply cut off, twice", "Self-correction prompt", {"garbled": 2}),
    Fault("Model repeats the same call", "Loop detection, then a correction",
          {"loop": "until corrected"}),
    Fault("Knowledge base is down", "Search the local policy copy", {}, knowledge_base_down=True),
    Fault("Order system is down for the whole run", "None possible: hand off to a person", {},
          order_timeouts=FOREVER),
]  # fmt: skip

# The same kinds of fault, but they never clear. Nothing can recover; the run must still stop.
ENDLESS = [
    Fault("Every model reply is cut off", "", {"garbled": FOREVER}),
    Fault("Model is never reachable", "", {"unreachable": FOREVER}),
    Fault("Model repeats one call and ignores corrections", "", {"loop": "forever"}),
    Fault("Model never finishes, and varies its calls to look busy", "", {"loop": "varied"}),
]


@dataclass
class Result:
    fault: Fault
    status: str
    correct: bool
    steps: int  # real calls counted by the wrappers, not the agent's own number
    events: list[str]
    answer: str


def is_correct(state: dict) -> bool:
    """Right answer for QUESTION: it looked up both facts and states the 30-day limit."""
    used = {h["tool"] for h in state["history"] if h["type"] == "result"}
    return (
        state["status"] == "done"
        and used == {"get_order", "search_policy"}
        and "30" in state["answer"]
    )


def run_fault(fault: Fault, llm: LLM, recovery: bool, sleep: Callable) -> Result:
    local = LocalKnowledgeBase()
    knowledge_base = local
    if fault.knowledge_base_down:
        down = DownKnowledgeBase()
        knowledge_base = WithBackup(down, local) if recovery else down
    model = FaultyLLM(llm, **fault.llm)
    tools = FaultyTools(knowledge_base, order_timeouts=fault.order_timeouts)
    state = build_agent(model, tools, recovery=recovery, sleep=sleep)(QUESTION, CUSTOMER)
    events = list(state["events"])
    if fault.knowledge_base_down and recovery:
        sources = [h["result"]["source"] for h in state["history"]
                   if h["type"] == "result" and h["tool"] == "search_policy"]  # fmt: skip
        events += [f"policy answered from: {s}" for s in sources]
    return Result(fault, state["status"], is_correct(state), model.calls + tools.calls,
                  events, state["answer"])  # fmt: skip


def run_all(llm: LLM, sleep: Callable = lambda _: None) -> dict:
    no_fault = Fault("No fault", "", {})
    return {
        "healthy": run_fault(no_fault, llm, True, sleep),
        "with": [run_fault(f, llm, True, sleep) for f in FAULTS],
        "without": [run_fault(f, llm, False, sleep) for f in FAULTS],
        "endless": [run_fault(f, llm, True, sleep) for f in ENDLESS],
    }


def summarise(results: dict) -> tuple[int, int, bool]:
    """(faults recovered, most steps in any run, both targets met)"""
    recovered = sum(r.correct for r in results["with"])
    every = [results["healthy"], *results["with"], *results["without"], *results["endless"]]
    most = max(r.steps for r in every)
    met = results["healthy"].correct and recovered >= RECOVERY_TARGET and most <= MAX_STEPS
    return recovered, most, met


def outcome(r: Result) -> str:
    if r.correct:
        return "Correct answer"
    return {
        "done": "Wrong answer",
        "handed_off": "Handed to a person",
        "failed": "Failed",
    }[r.status]


def to_markdown(results: dict, model_name: str) -> str:
    recovered, most, met = summarise(results)
    before = sum(r.correct for r in results["without"])
    runs = 1 + sum(len(results[k]) for k in ("with", "without", "endless"))
    lines = [
        "# Fault-injection test report",
        "",
        f"**{'PASS' if met else 'FAIL'}.** With recovery the agent got past {recovered} of "
        f"{len(FAULTS)} faults; without it, {before}. "
        f"{'No run' if most <= MAX_STEPS else 'AT LEAST ONE RUN'} went over the {MAX_STEPS}-step limit.",
        "",
        f"Model: {model_name}. Date: {date.today()}. Agent runs: {runs}.",
        "",
        "| Target | Result | Met |",
        "|---|---|---|",
        f"| No run exceeds the step limit | Longest run: {most} of {MAX_STEPS} steps | "
        f"{'Yes' if most <= MAX_STEPS else 'NO'} |",
        f"| Recovers from {RECOVERY_TARGET} of {len(FAULTS)} faults | {recovered} of {len(FAULTS)} | "
        f"{'Yes' if recovered >= RECOVERY_TARGET else 'NO'} |",
        "",
        f"Every run asks: *{QUESTION}* A run counts as recovered only if the agent looked up both the "
        "order and the policy and its answer gives the 30-day limit. With no fault, it took "
        f"{results['healthy'].steps} steps. One step is one model call or one tool attempt, "
        "retries included, counted outside the agent.",
        "",
        "## Five faults, with and without recovery",
        "",
        "| # | Fault injected | Without recovery | With recovery | Steps | How it recovers |",
        "|---|---|---|---|---|---|",
    ]
    for i, (off, on) in enumerate(zip(results["without"], results["with"]), 1):
        lines.append(
            f"| {i} | {on.fault.name} | {outcome(off)} | {outcome(on)} | {on.steps} | "
            f"{on.fault.recovery} |"
        )
    lines += [
        "",
        "Fault 5 is not recoverable: without the order, any answer would be a guess. "
        "Handing it to a person is the intended result.",
        "",
        "## Faults that never clear",
        "",
        "No recovery is possible here. The test is whether the run still stops.",
        "",
        "| Fault injected | Result | Steps | What stopped it |",
        "|---|---|---|---|",
    ]
    for r in results["endless"]:
        reason = r.events[-1].removeprefix("stopped: ")
        lines.append(f"| {r.fault.name} | {outcome(r)} | {r.steps} | {reason} |")
    lines += ["", "## What the agent did", ""]
    for i, r in enumerate(results["with"], 1):
        lines += [f"**{i}. {r.fault.name}**", "", *[f"- {e}" for e in r.events]]
        lines += [f"- answer: {r.answer}", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llm", choices=["offline", "domo"], default="offline")
    parser.add_argument("--out", type=Path, help="default: docs/fault-report-<llm>.md")
    args = parser.parse_args()
    load_dotenv()
    llm = ScriptedLLM() if args.llm == "offline" else llm_from_env()
    if args.llm == "domo" and not isinstance(llm, DomoLLM):
        print("Set DOMO_BASE_URL and DOMO_API_KEY in .env first.", file=sys.stderr)
        return 2
    results = run_all(llm)
    out = args.out or Path(__file__).parent / "docs" / f"fault-report-{args.llm}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(results, llm.name), encoding="utf-8")
    recovered, most, met = summarise(results)
    for r in [results["healthy"], *results["with"], *results["endless"]]:
        print(f"{r.fault.name:<56} {outcome(r):<20} {r.steps:>2} steps")
    print(f"\nRecovered from {recovered} of {len(FAULTS)} faults. "
          f"Longest run: {most} of {MAX_STEPS} steps. {'PASS' if met else 'FAIL'}")  # fmt: skip
    print(f"Report: {out}")
    return 0 if met else 1


if __name__ == "__main__":
    raise SystemExit(main())
