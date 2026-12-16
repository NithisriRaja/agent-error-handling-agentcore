# Fault-injection test report

**PASS.** With recovery the agent got past 4 of 5 faults; without it, 0. No run went over the 12-step limit.

Model: Domo AI (domo.openai.gpt-5.5). Date: 2026-12-16. Agent runs: 15.

| Target | Result | Met |
|---|---|---|
| No run exceeds the step limit | Longest run: 12 of 12 steps | Yes |
| Recovers from 4 of 5 faults | 4 of 5 | Yes |

Every run asks: *My headphones from order ORD-1001 crackle. Can I still return them, and what is the time limit?* A run counts as recovered only if the agent looked up both the order and the policy and its answer gives the 30-day limit. With no fault, it took 5 steps. One step is one model call or one tool attempt, retries included, counted outside the agent.

## Five faults, with and without recovery

| # | Fault injected | Without recovery | With recovery | Steps | How it recovers |
|---|---|---|---|---|---|
| 1 | Order system times out twice | Failed | Correct answer | 7 | Retry with a growing wait |
| 2 | Model reply cut off, twice | Failed | Correct answer | 7 | Self-correction prompt |
| 3 | Model repeats the same call | Failed | Correct answer | 6 | Loop detection, then a correction |
| 4 | Knowledge base is down | Failed | Correct answer | 5 | Search the local policy copy |
| 5 | Order system is down for the whole run | Failed | Handed to a person | 4 | None possible: hand off to a person |

Fault 5 is not recoverable: without the order, any answer would be a guess. Handing it to a person is the intended result.

## Faults that never clear

No recovery is possible here. The test is whether the run still stops.

| Fault injected | Result | Steps | What stopped it |
|---|---|---|---|
| Every model reply is cut off | Handed to a person | 3 | invalid reply (3x) |
| Model is never reachable | Handed to a person | 3 | model unavailable (3x) |
| Model repeats one call and ignores corrections | Handed to a person | 5 | repeated call (3x) |
| Model never finishes, and varies its calls to look busy | Handed to a person | 12 | step limit of 12 reached |

## What the agent did

**1. Order system times out twice**

- get_order failed (injected: order system timed out): retrying
- get_order failed (injected: order system timed out): retrying
- answer: Yes. Your wireless headphones were delivered 12 days ago, and the policy says electronics such as headphones can be returned within 30 days of delivery, including when they are faulty.

**2. Model reply cut off, twice**

- invalid reply: sent a correction
- invalid reply: sent a correction
- answer: Yes. Your wireless headphones were delivered 12 days ago, and electronics such as headphones can be returned within 30 days of delivery, including when they are faulty.

**3. Model repeats the same call**

- repeated call: sent a correction
- answer: Yes. Your wireless headphones were delivered 12 days ago, and the policy says electronics such as headphones can be returned within 30 days of delivery, including when they are faulty.

**4. Knowledge base is down**

- policy answered from: local copy
- answer: Yes. Your wireless headphones were delivered 12 days ago, and the policy says electronics such as headphones can be returned within 30 days of delivery, including when they are faulty.

**5. Order system is down for the whole run**

- get_order failed (injected: order system timed out): retrying
- get_order failed (injected: order system timed out): retrying
- stopped: get_order failed 3x (injected: order system timed out)
- answer: I couldn't complete this reliably, so I've passed it to a member of our team.
