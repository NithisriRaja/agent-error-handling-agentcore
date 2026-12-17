import json

import boto3
import httpx
import pytest
from botocore.stub import Stubber

import fault_report
from agent.faults import FOREVER, FaultyLLM, FaultyTools
from agent.graph import MAX_STEPS, BadAction, build_agent, parse_action
from agent.knowledge import BedrockKnowledgeBase, LocalKnowledgeBase, WithBackup
from agent.llm import DomoLLM, LLMError, ScriptedLLM, llm_from_env
from agent.tools import ToolInputError, Tools

QUESTION = fault_report.QUESTION


class Replies:
    """A model that gives fixed replies in order, then repeats the last one."""

    name = "replies"

    def __init__(self, *replies):
        self.replies, self.calls, self.history = list(replies), 0, []

    def decide(self, question, history):
        self.calls += 1
        self.history = history
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def action(tool, **args):
    return json.dumps({"tool": tool, "args": args})


def run(llm, tools=None, **options):
    tools = tools or FaultyTools(LocalKnowledgeBase())
    return build_agent(llm, tools, sleep=lambda _: None, **options)(QUESTION, "C001")


# --- The two acceptance targets ---


@pytest.fixture(scope="module")
def results():
    return fault_report.run_all(ScriptedLLM())


def test_recovers_from_four_of_five_faults(results):
    assert [r.correct for r in results["with"]] == [True, True, True, True, False]
    assert results["with"][4].status == "handed_off"


def test_the_same_faults_defeat_the_agent_without_recovery(results):
    assert not any(r.correct for r in results["without"])


def test_no_run_exceeds_the_step_limit(results):
    every = [results["healthy"], *results["with"], *results["without"], *results["endless"]]
    assert all(r.steps <= MAX_STEPS for r in every)
    assert all(r.status == "handed_off" for r in results["endless"])


@pytest.mark.parametrize("limit", range(1, 9))
@pytest.mark.parametrize(
    "fault", [{}, {"garbled": FOREVER}, {"unreachable": FOREVER}, {"loop": "forever"}, {"loop": "varied"}]
)
@pytest.mark.parametrize("timeouts", [0, 1, 2, FOREVER])
@pytest.mark.parametrize("recovery", [True, False])
def test_any_limit_holds_for_any_mix_of_faults(limit, fault, timeouts, recovery):
    model = FaultyLLM(ScriptedLLM(), **fault)
    tools = FaultyTools(LocalKnowledgeBase(), order_timeouts=timeouts)
    state = run(model, tools, max_steps=limit, recovery=recovery)
    assert model.calls + tools.calls == state["steps"] <= limit
    assert state["status"] != "running"


# --- Loop detection ---


def test_alternating_loop_is_caught_before_the_step_limit():
    a, b = action("get_order", order_id="ORD-1001"), action("search_policy", query="returns")
    state = run(Replies(*[a, b] * 10))
    assert state["status"] == "handed_off"
    assert "repeated call" in state["events"][-1]
    assert state["steps"] < MAX_STEPS


# --- Self-correction ---


@pytest.mark.parametrize(
    "bad,hint",
    [
        ("I think I should look up the order.", "not valid JSON"),
        (action("issue_refund", order_id="ORD-1001"), "no tool called 'issue_refund'"),
        (action("get_order", id="ORD-1001"), '"order_id"'),
        ('{"tool": "finish", "args": null}', '"answer"'),
        ('{"tool": ["finish"], "args": {}}', "no tool called"),
    ],
)
def test_bad_reply_gets_a_useful_correction(bad, hint):
    llm = Replies(bad, action("finish", answer="ok"))
    state = run(llm)
    assert state["status"] == "done"
    assert hint in llm.history[-1]["text"]


def test_rejected_call_is_corrected_not_retried():
    llm = Replies(action("get_order", order_id="ORD-9999"), action("finish", answer="Not found"))
    tools = FaultyTools(LocalKnowledgeBase())
    assert run(llm, tools)["status"] == "done"
    assert tools.calls == 1
    assert "ORD-9999" in llm.history[-1]["text"]


def test_parse_accepts_a_code_fence():
    assert parse_action(f"```json\n{action('finish', answer='x')}\n```")["tool"] == "finish"
    with pytest.raises(BadAction):
        parse_action("")


def test_model_can_ask_for_a_person():
    state = run(Replies(action("handoff", reason="refund requested")))
    assert state["status"] == "handed_off"
    assert "refund requested" in state["events"][-1]


# --- Tools and knowledge base ---


def test_other_customers_orders_are_hidden():
    with pytest.raises(ToolInputError):
        Tools(LocalKnowledgeBase()).get_order("ORD-2001", "C001")


def bedrock(stub):
    client = boto3.client(
        "bedrock-agent-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    stubber = Stubber(client)
    stub(stubber)
    stubber.activate()
    return BedrockKnowledgeBase("KB12345678", client)


def test_bedrock_knowledge_base_request_and_result():
    kb = bedrock(
        lambda s: s.add_response(
            "retrieve",
            {"retrievalResults": [{"content": {"text": "30 days"}, "score": 0.9}]},
            {"knowledgeBaseId": "KB12345678", "retrievalQuery": {"text": "returns"}},
        )
    )
    assert kb.search("returns") == {"text": "30 days", "source": "bedrock"}


def test_bedrock_outage_uses_the_local_copy():
    kb = bedrock(lambda s: s.add_client_error("retrieve", "ThrottlingException"))
    result = WithBackup(kb, LocalKnowledgeBase()).search("return headphones")
    assert result["source"] == "local copy"
    assert "30 days" in result["text"]


# --- Domo AI (HTTP is faked; no key needed) ---


def test_domo_request():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), body=json.loads(request.content),
                    key=request.headers["X-DOMO-Developer-Token"])  # fmt: skip
        return httpx.Response(200, json={"output": "{}"})

    llm = DomoLLM("https://acme.domo.com/api", "secret", "m1", httpx.MockTransport(handler))
    assert llm.decide("hi", []) == "{}"
    assert seen["url"] == "https://acme.domo.com/api/ai/v1/text/generation"
    assert (seen["key"], seen["body"]["model"]) == ("secret", "m1")


def test_domo_outage_is_handed_off_without_leaking_the_key():
    transport = httpx.MockTransport(lambda request: httpx.Response(503))
    llm = DomoLLM("https://acme.domo.com/api", "secret", transport=transport)
    with pytest.raises(LLMError):
        llm.decide("hi", [])
    state = run(llm)
    assert state["status"] == "handed_off"
    assert "secret" not in json.dumps(state)


@pytest.mark.parametrize("url", ["http://acme.domo.com", "https://domo.com.evil.test", "acme"])
def test_key_is_only_sent_to_domo(url):
    with pytest.raises(ValueError):
        DomoLLM(url, "secret")


def test_half_configured_domo_is_an_error(monkeypatch):
    monkeypatch.setenv("DOMO_BASE_URL", "https://acme.domo.com/api")
    monkeypatch.delenv("DOMO_API_KEY", raising=False)
    with pytest.raises(ValueError):
        llm_from_env()
