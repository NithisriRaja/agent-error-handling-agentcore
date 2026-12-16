# Agent error handling and Bedrock AgentCore

FDE learning: Error Handling & Bedrock AgentCore. Follows Topic 10.1,
[memory and refund approval](https://github.com/NithisriRaja/support-agent-memory-hitl).

A support agent that chooses its own tools, recovers from common faults, and always stops.
When it cannot recover, it hands the case to a person instead of guessing.

## Results

| Requirement | Result |
|---|---|
| No run exceeds the step limit | Met: the longest run used 12 of 12 steps |
| Recovers from 4 of 5 faults | Met: 4 of 5. Without recovery, the same agent survives none |

**[Fault-injection test report](docs/fault-report-domo.md)**, run with Domo AI (GPT-5.5) as the model.
The faults are injected; the model's other replies are real. It is one run per fault, so it shows
that recovery works, not how often. The [offline report](docs/fault-report-offline.md) uses a fixed
script in place of the model and gives the same result every time.

**Not done yet:** the agent has not been deployed to AWS. It runs locally on the AgentCore SDK, and
the Bedrock Knowledge Base code is tested against simulated AWS responses only.

## Run it

Needs Python 3.12. No key is needed for the offline report or the tests.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python fault_report.py
.venv\Scripts\python -m pytest
```

To use Domo AI, copy `.env.example` to `.env`, fill it in, and run:

```powershell
.venv\Scripts\python fault_report.py --llm domo
```

This makes about 30 model calls, which use Domo credits.

## How it works

```mermaid
flowchart LR
    Q[Question] --> T[Think: model picks an action]
    T -- tool call --> A[Act: run the tool]
    A -- result --> T
    A -- timeout: wait, retry --> A
    T -- bad reply or repeated call: correction --> T
    T -- finish --> D[Answer]
    T -- step limit or 3 mistakes --> H[Hand to a person]
    A -- 3 failures or step limit --> H
```

| Topic | Where | How |
|---|---|---|
| Step limit | [graph.py](agent/graph.py) | Every model call and tool attempt is one step, retries included. Checked before each step |
| Detecting infinite loops | [graph.py](agent/graph.py) | A call that already has a result is blocked. This also catches A-B-A-B loops. The step limit catches loops that keep changing |
| Self-correction prompts | [graph.py](agent/graph.py) | The model is told exactly what was wrong and tries again, up to 3 mistakes of one kind |
| Knowledge base integration | [knowledge.py](agent/knowledge.py) | Bedrock Knowledge Base, with a local policy copy as backup |
| Managed agents | [main.py](main.py) | The agent wrapped for Bedrock AgentCore Runtime |
| Fault injection | [faults.py](agent/faults.py) | Breaks the model, tools or knowledge base from outside, so the agent code is unchanged |

## Bedrock AgentCore

AgentCore offers two ways to run an agent:

- **Managed harness:** you configure the model, prompt and tools, and AWS runs the loop.
- **Code-based:** you write the loop, and AWS hosts it. This project uses this one, because the
  step limit and recovery live in the loop.

Run it locally with the same endpoints AgentCore uses:

```powershell
$env:PORT = "8090"   # only if 8080 is already in use
.venv\Scripts\python main.py
```

In a second terminal:

```powershell
$body = '{"prompt": "Can I still return my headphones from ORD-1001?", "customer_id": "C001"}'
Invoke-RestMethod http://localhost:8090/invocations -Method Post -ContentType application/json -Body $body
```

### Deploying to AWS

These steps follow the AWS guide and have not been run for this project. They need an AWS account
and create resources that cost money.

1. Install the [AgentCore CLI](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/agentcore-get-started-cli.html) and create a project.
2. Run `agentcore add runtime` for Python over HTTP. Copy `main.py`, `agent/` and `knowledge/` into the
   folder it creates, and list the packages from `requirements.txt` in its `pyproject.toml`.
3. Supply the Domo key through a managed secret. Do not package `.env`.
4. To use a Bedrock Knowledge Base, set `KNOWLEDGE_BASE_ID` and allow the runtime to call `bedrock:Retrieve`.
5. Run `agentcore build`, then `agentcore deploy`.

## Limits

- Orders and policies are sample data.
- "Handed to a person" is a status in the response. No ticket or message is sent yet.
- `customer_id` comes from the request. In production it must come from the signed-in user.
- The agent cannot issue refunds. Those requests go to a person, as in Topic 10.1.
- With Domo AI on, questions and tool results are sent to your Domo instance.
