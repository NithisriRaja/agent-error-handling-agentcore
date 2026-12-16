"""Wrappers that break the model, the tools or the knowledge base on purpose.

They sit outside the agent, so the agent code under test is the code that ships.
Each wrapper also counts real calls, to check the agent's own step count.
"""

import json

from .knowledge import KnowledgeBaseError
from .llm import LLM, LLMError
from .tools import Tools, TransientToolError

FOREVER = 10**9


class FaultyLLM:
    def __init__(self, llm: LLM, *, garbled: int = 0, unreachable: int = 0, loop: str = ""):
        """garbled / unreachable: how many calls to break.
        loop: "until corrected" (stuck until the agent corrects it), "forever", or
        "varied" (never finishes, and changes its query so no two calls match)."""
        self.llm, self.name = llm, llm.name
        self.garbled, self.unreachable, self.loop = garbled, unreachable, loop
        self.calls = 0

    def decide(self, question: str, history: list[dict]) -> str:
        self.calls += 1
        if self.calls <= self.unreachable:
            raise LLMError("injected: model unreachable")
        corrected = any(h["type"] == "correction" for h in history)
        if self.loop == "varied":
            return self._call("search_policy", query=f"return policy, attempt {self.calls}")
        if self.loop == "forever" or (self.loop == "until corrected" and not corrected):
            return self._call("get_order", order_id="ORD-1001")
        text = self.llm.decide(question, history)
        # Cut off half-way, like a reply that hit a token limit.
        return text[: len(text) // 2] if self.calls <= self.garbled else text

    @staticmethod
    def _call(tool: str, **args: str) -> str:
        return json.dumps({"tool": tool, "args": args})


class FaultyTools(Tools):
    def __init__(self, knowledge_base, *, order_timeouts: int = 0):
        super().__init__(knowledge_base)
        self.order_timeouts = order_timeouts
        self.calls = 0

    def run(self, tool: str, args: dict, customer_id: str) -> dict:
        self.calls += 1
        if tool == "get_order" and self.order_timeouts > 0:
            self.order_timeouts -= 1
            raise TransientToolError("injected: order system timed out")
        return super().run(tool, args, customer_id)


class DownKnowledgeBase:
    def search(self, query: str) -> dict:
        raise KnowledgeBaseError("injected: knowledge base unavailable")
