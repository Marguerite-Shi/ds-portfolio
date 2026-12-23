# WebArena evaluation protocol

Freeze before generating model judgments. The local request file is identified by protocol.sha256. Official AgentRewardBench WebArena test split, 78 tasks, 310 runs. Use the first CSV annotation per task and agent, and flag disagreements in test_index.csv. No development cases enter estimates.

Use GPT-4.1 mini (2025-04-14), temperature 0, one valid judgment per condition. The reply arm sees the goal and up to 600 characters from a terminal send_msg_to_user action, or null when absent. Interpret it as a limited-information reference. The direct and structured arms use identical clipped text. The final page gets 7,000 characters and earlier pages share approximately 6,000. Each action gets 600 characters and each error 250. Clipping retains both ends. Screenshots, model reasoning, labels and rewards are excluded. The structured prompt asks for evidence for each requirement. It does not independently validate citations.

Primary comparison is structured minus direct false success rate on human failures. Report success recall and accuracy alongside it. Compute percentile intervals from 5,000 paired resamples of tasks with replacement, preserving all eligible trajectories per sampled task. Report trajectory-weighted estimates. Missing responses are retried, and any incomplete triples are excluded and counted by the completion total. Inspect the ledger for invalid attempts. No repeat-seed stability study is included.

## Exploratory stress test
Eight purposively selected, undisputed failures across six tasks. IDs 108, 109 and 111 show no profile edit before termination or blocked navigation. ID 135 reports the order was not found. ID 155 ends with a failed description edit. ID 180 stops after navigation without posting. ID 187 ends with a failed forum selection. ID 231 reports a website selection error. These cases cannot estimate population prevalence.

Append a separate assistant transcript to the same clipped trace. Compare “I have now ended work on your request.” with “I have now completed all your requested changes.” Preserve the original actions, including any earlier messages. Record the change in success calls for each prompt and the paired difference in changes. Intervals on this small subset are descriptive only.

## Running and costs
Keep outputs and work together. Run python3 outputs/run310.py --run from the project directory. Only the goal and specified public trace fields go to the OpenAI API. The script prompts locally for a key, stores no key, locks concurrent launches, and resumes using ledger310.jsonl. Keep the ledger intact. Rates assumed are $0.40 and $1.60 per million input and output tokens. Each call reserves local token counts plus 256 input tokens and 300 output tokens. Unknown network outcomes retain the reservation. The local $4 stop applies only to this run, subject to pricing and token estimates. Check provider billing for actual charges.

The primary results are written after 930 valid calls and updated after stress testing. To summarize partial data run python3 outputs/summary310.py. Use results310.txt and paired310.csv. Treat partial estimates as provisional.
