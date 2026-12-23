# Can a web agent judge distinguish progress from completion?

A search result can contain the right number even when the agent never tells the user. Does asking an LLM to verify each requirement change its verdict?

## Held-out results

Across 310 WebArena trajectories from 78 tasks, the structured prompt matched seven more human labels than the direct prompt. Both saw identical clipped evidence. The paired 95% intervals include zero for all three differences, so the direction of the effect remains uncertain.

| GPT-4.1 mini prompt | False success rate | Success recall | Accuracy |
|---|---:|---:|---:|
| Reply only | 26/191 (13.6%) | 56/119 (47.1%) | 71.3% |
| Direct | 54/191 (28.3%) | 97/119 (81.5%) | 75.5% |
| Structured | 50/191 (26.2%) | 100/119 (84.0%) | 77.7% |

The primary comparison was the change in false success rate. Structured minus direct was −2.1 percentage points (95% CI −6.8 to +2.2). Intervals use 5,000 paired task-level bootstrap draws. The reply-only judge received a null reply on 192 traces, which limits interpretation of its low false success rate.

**Completion claims.** On eight deliberately selected failures across six tasks, both judges rejected all eight under both neutral and unsupported success statements. These clear failures reveal little about more ambiguous cases.

[Full aggregate results](results.txt) · [Evaluation protocol](outputs/Protocol310.md)

## Development pilot

GPT-4.1 mini evaluated one trace from each of ten WebArena development tasks. Both prompts saw the same clipped text. Five human labels were successes and five were failures.

| Prompt | Agreement with human label | False successes | Success recall |
|---|---:|---:|---:|
| Direct | 8/10 | 1/5 | 4/5 |
| Structured | 8/10 | 1/5 | 4/5 |

The two prompts agreed on every case. In task 15, both credited a review count even though the agent did not deliver a final reply. In task 629, both marked a blocked forum submission as a failure while the human label indicated success. These examples motivate separating task completion, communication and external blockers. Ten cases cannot establish equivalence.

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
