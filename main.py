"""Amazon Bedrock AgentCore Runtime entry point.

Run `python main.py` to serve it locally, with the same /invocations and /ping
endpoints that AgentCore uses. Set PORT if 8080 is taken.
"""

import os
from functools import lru_cache

from bedrock_agentcore import BedrockAgentCoreApp
from dotenv import load_dotenv

from agent.graph import build_agent
from agent.knowledge import knowledge_base_from_env
from agent.llm import llm_from_env
from agent.tools import Tools

app = BedrockAgentCoreApp()


@lru_cache(maxsize=1)
def agent():
    load_dotenv()
    return build_agent(llm_from_env(), Tools(knowledge_base_from_env()))


@app.entrypoint
def invoke(payload: dict) -> dict:
    """Payload: {"prompt": "...", "customer_id": "C001"}"""
    prompt, customer_id = payload.get("prompt"), payload.get("customer_id")
    if not all(isinstance(v, str) and v.strip() for v in (prompt, customer_id)):
        return {"status": "error", "answer": "Send both 'prompt' and 'customer_id' as text."}
    state = agent()(prompt, customer_id)
    return {key: state[key] for key in ("status", "answer", "steps", "events")}


if __name__ == "__main__":
    app.run(port=int(os.getenv("PORT", "8080")))
