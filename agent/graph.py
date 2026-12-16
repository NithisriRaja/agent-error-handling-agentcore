"""A tool-using agent that recovers from faults and always stops.

think -> act -> think -> ... -> END

One step is one model call or one tool attempt, retries included. The limit is
checked before each step, so no run can go over it whatever the model does.
"""

import json
import time
from collections.abc import Callable
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from .llm import LLM, LLMError
from .tools import ToolInputError, Tools, TransientToolError

MAX_STEPS = 12
MAX_TRIES = 3  # attempts at one tool call, and model mistakes of one kind in a run

HANDOFF_ANSWER = "I couldn't complete this reliably, so I've passed it to a member of our team."


class State(TypedDict):
    question: str
    customer_id: str
    history: list[dict]  # what the model sees: tool results and corrections
    steps: int
    action: dict | None  # the tool call being run
    tries: int  # attempts at that call
    mistakes: dict[str, int]  # model mistakes so far, by kind
    events: list[str]  # readable log of faults and recoveries
    status: str  # running | done | handed_off | failed
    answer: str


class BadAction(Exception):
    """The model's reply is not a valid action. The message tells it how to fix that."""


def parse_action(text: str) -> dict:
    try:
        # Models sometimes wrap JSON in prose or a code fence.
        action = json.loads(text[text.index("{") : text.rindex("}") + 1])
    except ValueError:
        raise BadAction(
            'Your last reply was not valid JSON. Reply with only {"tool": name, "args": {...}}.'
        ) from None
    needed = {**Tools.ARGS, "finish": "answer", "handoff": "reason"}
    tool, args = action.get("tool"), action.get("args")
    if not isinstance(tool, str) or tool not in needed:
        raise BadAction(f"There is no tool called {tool!r}. Use one of: {', '.join(needed)}.")
    value = args.get(needed[tool]) if isinstance(args, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise BadAction(f'{tool} needs args {{"{needed[tool]}": text}}.')
    return {"tool": tool, "args": {needed[tool]: value.strip()}}


def build_agent(
    llm: LLM,
    tools: Tools,
    *,
    max_steps: int = MAX_STEPS,
    recovery: bool = True,
    sleep: Callable[[float], None] = time.sleep,
):
    """`recovery=False` exists for the fault report: it shows what each fault does
    to the same agent without recovery. The step limit stays on either way."""

    def stop(state: State, reason: str, **update) -> Command:
        return Command(
            goto=END,
            update={
                **update,
                "status": "handed_off" if recovery else "failed",
                "answer": HANDOFF_ANSWER,
                "events": [*state["events"], f"stopped: {reason}"],
            },
        )

    def correct(state: State, kind: str, text: str, **update) -> Command:
        """Tell the model what went wrong and let it try again, a limited number of times."""
        count = state["mistakes"].get(kind, 0) + 1
        update["mistakes"] = {**state["mistakes"], kind: count}
        if not recovery or count >= MAX_TRIES:
            return stop(state, f"{kind} ({count}x)", **update)
        return Command(
            goto="think",
            update={
                **update,
                "history": [*state["history"], {"type": "correction", "text": text}],
                "events": [*state["events"], f"{kind}: sent a correction"],
            },
        )

    def think(state: State) -> Command[Literal["think", "act", "__end__"]]:
        if state["steps"] >= max_steps:
            return stop(state, f"step limit of {max_steps} reached")
        steps = state["steps"] + 1
        try:
            action = parse_action(llm.decide(state["question"], state["history"]))
        except LLMError as e:
            sleep(0.5 * 2 ** state["mistakes"].get("model unavailable", 0))
            return correct(state, "model unavailable", f"{e}. Please continue.", steps=steps)
        except BadAction as e:
            return correct(state, "invalid reply", str(e), steps=steps)

        tool, args = action["tool"], action["args"]
        if tool == "finish":
            return Command(
                goto=END, update={"steps": steps, "status": "done", "answer": args["answer"]}
            )
        if tool == "handoff":
            return stop(state, f"the agent asked for a person: {args['reason']}", steps=steps)

        # Loop detection. The tools only read, so the same call gives the same result
        # and a repeat is never progress. This also catches A-B-A-B loops.
        seen = any(
            h["type"] == "result" and (h["tool"], h["args"]) == (tool, args)
            for h in state["history"]
        )
        if seen and recovery:
            text = (
                f"You already called {tool} with these arguments and the result is in the history. "
                "Use that result. Choose a different action, or finish."
            )
            return correct(state, "repeated call", text, steps=steps)
        return Command(goto="act", update={"steps": steps, "action": action, "tries": 0})

    def act(state: State) -> Command[Literal["think", "act", "__end__"]]:
        if state["steps"] >= max_steps:
            return stop(state, f"step limit of {max_steps} reached")
        tool, args = state["action"]["tool"], state["action"]["args"]
        steps, tries = state["steps"] + 1, state["tries"] + 1
        try:
            result = tools.run(tool, args, state["customer_id"])
        except TransientToolError as e:
            if not recovery or tries >= MAX_TRIES:
                # Answering without this tool would mean guessing, so stop.
                return stop(state, f"{tool} failed {tries}x ({e})", steps=steps)
            sleep(0.5 * 2 ** (tries - 1))
            event = f"{tool} failed ({e}): retrying"
            return Command(
                goto="act",
                update={"steps": steps, "tries": tries, "events": [*state["events"], event]},
            )
        except ToolInputError as e:
            text = f"{tool} rejected {json.dumps(args)}: {e} Change the call, or finish and say so."
            return correct(state, "rejected call", text, steps=steps)
        entry = {"type": "result", "tool": tool, "args": args, "result": result}
        return Command(
            goto="think", update={"steps": steps, "history": [*state["history"], entry]}
        )

    g = StateGraph(State)
    g.add_node("think", think)
    g.add_node("act", act)
    g.add_edge(START, "think")
    graph = g.compile()

    def run(question: str, customer_id: str) -> State:
        start: State = {
            "question": question,
            "customer_id": customer_id,
            "history": [],
            "steps": 0,
            "action": None,
            "tries": 0,
            "mistakes": {},
            "events": [],
            "status": "running",
            "answer": "",
        }
        # LangGraph's own limit is a second stop, in case the check above is ever broken.
        return graph.invoke(start, {"recursion_limit": max_steps + 2})

    return run
