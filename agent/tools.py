"""The agent's tools. All read-only: money stays behind the approval from Topic 10.1."""

from .knowledge import KnowledgeBase, KnowledgeBaseError

ORDERS = {
    "ORD-1001": {"customer": "C001", "item": "Wireless headphones", "category": "electronics",
                 "status": "delivered", "days_since_delivery": 12},
    "ORD-1002": {"customer": "C001", "item": "Laptop stand", "category": "accessories",
                 "status": "in transit", "days_since_delivery": None},
    "ORD-2001": {"customer": "C002", "item": "Office chair", "category": "furniture",
                 "status": "delivered", "days_since_delivery": 45},
}  # fmt: skip


class TransientToolError(Exception):
    """The system behind the tool failed. The same call may work if tried again."""


class ToolInputError(Exception):
    """The call itself was wrong. Trying it again unchanged cannot help."""


class Tools:
    # Arguments each tool needs.
    ARGS = {"get_order": "order_id", "search_policy": "query"}

    def __init__(self, knowledge_base: KnowledgeBase):
        self.knowledge_base = knowledge_base

    def run(self, tool: str, args: dict, customer_id: str) -> dict:
        if tool == "get_order":
            return self.get_order(args["order_id"], customer_id)
        if tool == "search_policy":
            return self.search_policy(args["query"])
        raise ToolInputError(f"There is no tool called {tool!r}.")

    def get_order(self, order_id: str, customer_id: str) -> dict:
        order = ORDERS.get(order_id.upper())
        # The same message for both cases, so it does not reveal other customers' orders.
        if not order or order["customer"] != customer_id:
            raise ToolInputError(f"{order_id} is not on this customer's account.")
        return {k: v for k, v in order.items() if k != "customer"}

    def search_policy(self, query: str) -> dict:
        try:
            return self.knowledge_base.search(query)
        except KnowledgeBaseError as e:
            raise TransientToolError(str(e)) from e
