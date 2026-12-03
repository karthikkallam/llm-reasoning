# Understand the larger-model study

The [V2 guide](../v2/learning-guide.md) covers the agent loop and the mathematics behind the calculators. This guide follows the V3 training decisions through to the observed errors. Start with `validation-options-004` in the [executed notebook](../../notebooks/study-v3.ipynb).

## Follow one number from prompt to answer

The case lists six closes and gives 38 days to expiry. The agent produces a volatility call with the six prices in order and 252 periods per year. The calculator computes the sample standard deviation of consecutive log returns and multiplies by $\sqrt{252}$. Its result is about `0.35928235`. The next call uses that value and the last close, `$97.81`, as spot. It supplies `0.10241344` years for the maturity. The benchmark convention calls for $38/365 \approx 0.10410959$ years. That conversion changes the price even though the volatility handoff succeeds.

Look up this task in the saved trace and the verified procedure. `workflow.py` aligns calls and checks whether the first observation could have reached the model before the second call. It also checks the numeric agreement with the observation and the reference. An experiment that changes the supplying observation and measures the resulting behavior would test whether the model relies on it. The existing replay checks chronology and consistency. [Workflow code](../../src/llm_reasoning/study/workflow.py), [Raw pilot traces](../../results/v3/validation/pilot-tools-42/tools)

## Read one optimizer update

`study.train` assembles verified conversations from training rows. The system message establishes the output contract and calculator inventory. The trajectory alternates assistant calls and tool responses, followed by the assistant's JSON. Qwen's chat template marks the assistant spans. In the larger models, we construct an explicit label tensor and use `-100` for positions excluded from cross-entropy. These tokens still enter the forward pass. The loss at the final answer can propagate through attention to the representations of earlier context tokens. [Supervision encoding](../../src/llm_reasoning/study/supervision.py)

LoRA replaces a frozen projection $W$ with an effective $W + \alpha BA/r$ in the forward pass. The optimizer updates the two small matrices $A$ and $B$. Rank 16 sets their inner dimension. In the scaled fit, four batch-one microbatches contribute to each optimizer update. The final-run configuration lists 1,536 distinct examples and 384 updates. In the pilot ablation, we keep the tokenized messages and change which labels contribute to the loss. It separates the mask change from the prose and numeric-target changes in the grounded treatment. [Trainer](../../src/llm_reasoning/study/train.py), [LoRA paper](https://arxiv.org/abs/2106.09685)

## Decide when a reward provides information

GRPO samples several completions from one prompt. Group-relative advantages center rewards at their group mean and can scale them by their spread. If every reward is equal, the group supplies zero relative advantage. A separate KL term can still contribute if the current policy differs from the reference. Wider sampling can break ties by producing better trajectories, different failures or both. The report includes exact rollouts with reward spans so tie rates can be interpreted in context. [GRPO paper](https://arxiv.org/abs/2402.03300), [Reward implementation](../../src/llm_reasoning/study/rewards.py)

Compare policy training with continued supervised updates from the same adapter and training task list. This controls for the extra opportunity to adapt, while still allowing the optimizers to see different numbers of generated and labeled tokens. Compare both on tasks external to those updates with the same decoding and tool contract. An achieved reward is evidence about the specified objective, and the fresh holdout checks whether the effect transfers.

## Work through the evidence

- **Why did the standard pilot improve by nine exact solutions?** It gained ten tasks and lost one. Compare the strict-format count, correct arguments and observation handoffs before attributing the net change to a single mechanism. Use paired differences because each model saw the same task IDs.
- **How would you identify a missing observation in a trace?** Compare the order of tool invocations with the boundaries between model turns. Try a volatility estimate and option price emitted in the same assistant turn. Predict which workflow counters change, then run the focused tests. [Workflow tests](../../tests/test_study_workflow.py)
- **Which model is more efficient?** Compute exact solves per minute from the count and total episode time. Compare on an identical panel and device and explain the one-time fit cost separately. A model that emits more tokens to recover from bad calls can take longer even at a higher decoding throughput.
- **What does the OOD score cover?** It measures the held-out rule changes listed in the dataset card. Explain how a different expiry convention or hedge constraint affects the model's existing tool arguments. Then name a different evaluation you would design to test transfer outside quantitative workflows. [Benchmark card](../../data/v3/README.md)
- **What if a fitted reward increases but exact accuracy falls?** Check reward components, rollout spans, stop reasons and the continued-SFT control. Start by rewriting one task's ideal and broken trajectory and computing the scores by hand. Verify them against `study.rewards.reward`.

Reproduce the archive analysis on CPU before downloading model weights. Run the task checksum verification, regenerate the pilot summary, and inspect the `by_family` results. When changing a prompt or objective, evaluate the change on development data and record the new decision before running a fresh test panel. [Reproduction commands](report.md)
