# Can a web agent judge distinguish progress from completion?

A search result can contain the right number even when the agent never tells the user. Does asking an LLM to verify each requirement change its verdict?

## Development pilot

GPT-4.1 mini evaluated one trace from each of ten WebArena development tasks. Both prompts saw the same clipped text. Five human labels were successes and five were failures.

| Prompt | Agreement with human label | False successes | Success recall |
|---|---:|---:|---:|
| Direct | 8/10 | 1/5 | 4/5 |
| Structured | 8/10 | 1/5 | 4/5 |

The two prompts agreed on every case. In task 15, both credited a review count even though the agent did not deliver a final reply. In task 629, both marked a blocked forum submission as a failure while the human label indicated success. These examples motivate separating task completion, communication and external blockers. Ten cases cannot establish equivalence.

## Held-out evaluation in progress

The [protocol](outputs/Protocol310.md) covers 310 trajectories from 78 tasks. A reply-only reference has no terminal reply on 192 traces. The primary comparison uses identical trace evidence for direct and structured prompts. A separate exploratory intervention appends neutral or unsupported completion statements to eight selected failures. No held-out performance figures are reported yet.

## Reproduce the held-out run

Use Python 3.12 on macOS or Linux with curl. From this project directory run the following commands to build and verify the frozen requests without API charges.

```sh
python3 -m pip install tiktoken
python3 download.py
python3 outputs/prepare310.py
python3 outputs/run310.py
```

To submit the public trace excerpts to OpenAI, run `python3 outputs/run310.py --run`. This prompts for a local API key and incurs charges. Check current pricing before running. The local estimate assumes the rates in the protocol. Resume with the same command. Run `python3 outputs/summary310.py` after calls have been logged to regenerate paired results and task-clustered intervals.

[Dataset and provenance](data/README.md) · [AgentRewardBench project and paper](https://agent-reward-bench.github.io/)
