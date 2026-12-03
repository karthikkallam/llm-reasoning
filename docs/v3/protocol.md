# V3 experiment protocol

The starting point is the published V2 study at `af93801ee10831e88fde34126c320179705b425f`. Its prompts, checkpoints, and results remain available under `v0.3.0`. The new study tests whether Qwen3-1.7B can learn to complete the same quantitative workflows reliably from substantially more supervision.

## Data and decisions

Fit on the original 4,000 training cases. Select recipes and checkpoints on the original validation split. Generate 800 new test cases using a separate seed, with 50 familiar and 50 shifted workflows per family. Check disjoint inputs and prompts against every original split and independently replay the new references. Fix a balanced 512-task panel for the main comparison and retain the full fresh split. Test results will be collected after model and decoding selection. Restarts reuse the exact run configuration and IDs.

Start with Qwen3-1.7B on the M2 Pro. Measure an actual optimizer update, peak memory, sample throughput, and successful checkpoint save and reload. Use a training ladder with balanced family coverage. Compare standard transcripts with grounded tool-call notes and final-only supervision on matched training cases. Evaluate on the same 32 validation tasks for pilot decisions and a separate balanced 128-task validation panel for checkpoint selection. Rank by exact solutions, then correct fields, then median latency. Scale the viable recipe toward at least 1,024 distinct cases, with checkpoints throughout the run. Record any memory-related limit on the final run size.

The grounded trajectories supervise short tool-call notes that carry units and values across calls. A subset has loss only on the final answer after a verified tool prefix. The final targets use the existing JSON contract and shorter numerical precision checked against the task tolerance. All examples come from the training split. Record unique tasks, supervised tokens, and total tokens so annotation and exposure costs are visible.

## Comparisons

- Compare the selected 1.7B adapter with upstream 1.7B and 4B on identical task IDs, tool schemas, demonstration policy, decoding, and token limits. Evaluate options for the common prompt and decoding on validation. Report exact accuracy, fields, in-distribution and OOD counts, model tokens, latency, solved tasks per minute, and training time.
- Start policy optimization only after the selected SFT checkpoint solves at least 16 of the 128 validation tasks and reaches at least the upstream 1.7B exact score under the same prompt. Probe several rollouts per training prompt before taking policy gradients. Report exact successes, zero-variance groups, and small reward spans. Assess whether at least half the selected groups have reward spans of 0.05 or more. Compare GRPO against continued SFT from the same checkpoint and training task list. Use a second seed when the pilot cost allows it. Preserve the probe and any failed fits.
- Score tool argument grounding alongside prerequisite order, observation-to-argument handoff, and final-answer consistency with observed values. Independently replay saved transcripts before computing scores. Distinguish agreement with an incorrect observation from a factually correct answer. Use paired resampling within family and distribution for accuracy differences. Report task and training seed counts separately.

For a handoff, the producer's observation must have been available before the consumer's generation turn. Calls proposed together can execute in sequence, so the execution order alone does not qualify. Align repeated calls by tool, outcomes, and argument agreement. Compare only answer fields reconstructible from the actual observations and count agreement separately from agreement with the benchmark reference. Equivalent alternative workflows can still receive full answer credit.

Publish a verified release with the old study referenced by tag, new adapters and holdout, raw experiment records, an executed notebook, and the research report. Check Hugging Face credentials before an upload. Measure on local hardware and use free public CI. Any paid compute requires an estimate and approval before a job starts.
