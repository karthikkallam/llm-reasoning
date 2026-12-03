# Technical guide

Start with `uv sync --locked`, then run the two checks below. The first proves that the bounded agent can call a calculator and submit a valid answer. The second regenerates the V2 cases in memory and checks their references and workflow replays.

```sh
uv run --no-sync llm-reasoning smoke
uv run --no-sync python -m llm_reasoning.study.benchmark verify
```

## Follow one request through the system

```mermaid
flowchart LR
    P[Public task] --> A[Agent loop]
    A --> M[Qwen generation]
    M --> A
    A --> T[Task-local calculator session]
    T --> A
    A --> X[Raw transcript and submission]
    X --> G[Shared grader]
    R[Separate reference file] --> G
```

- [Benchmark generation](../../src/llm_reasoning/study/benchmark.py) fixes the split, independent random streams, prompt layout, workflow and reference. The model-facing `Task` carries the problem statement and answer contract.
- [The agent loop](../../src/llm_reasoning/agent.py) gives the model a bounded number of turns, calls and generated tokens. A tool call has a name and a JSON arguments object. Each invocation records its call and observation. A submitted answer closes the episode.
- [The V2 calculators](../../src/llm_reasoning/study/calculators.py) validate and calculate on known argument types. A quote feed belongs to an individual episode. The input code snippets are read as text. There is no general-purpose execution tool.
- [The grader](../../src/llm_reasoning/grading.py) checks each required field. Booleans and integers are distinct. Numeric fields use the larger of absolute and relative tolerance. Extra fields fail the entire task. The [trace audit](../../src/llm_reasoning/study/trace.py) reconstructs submitted answers and recalculates those verdicts independently.
- [The evaluation driver](../../src/llm_reasoning/study/evaluate.py) saves each trial before moving on and refuses incompatible run settings. Individual traces include raw generated text, calls, tool feedback and token counts. Check the run configuration when comparing different transcripts.

A tool label can be correct while its input is wrong. Suppose weekly closes were transcribed perfectly but a call annualizes with 252 periods. The calculator returns a reasonable-looking number and the schema validator accepts the call. The expected path uses 52 periods. The V2 argument audit counts the extracted prices, flags the frequency, and records whether the graded answer follows from the right inputs. This is why a high tool validity rate alone says little about correctness.

## Work the mathematics by hand

### From closes to an option decision

For consecutive close prices $P_t$, the log return is $r_t=\log(P_t/P_{t-1})$. Estimate the sample standard deviation of the returns, then multiply by the square root of annual periods. The sample divisor is $n-1$ for $n$ returns. Keep annual volatility as a decimal for Black–Scholes. A 24% annual volatility goes into the calculator as 0.24.

For a continuously paying dividend yield $q$, Black–Scholes uses the discounted spot $S e^{-qT}$ and strike $K e^{-rT}$. With $d_1=[\log(S/K)+(r-q+\sigma^2/2)T]/(\sigma\sqrt{T})$ and $d_2=d_1-\sigma\sqrt{T}$, the call value equals $S e^{-qT}N(d_1)-K e^{-rT}N(d_2)$. Convert both quote and fair value to the same currency unit before comparing their difference to the fee.

### From signal timing to a Sharpe ratio

At time $t$, use only signals published before the period starts. For a signal published at the end of $t-1$, the position is $x_t=s_{t-1}$, with zero exposure at the start. Net return equals $x_t r_t-c|x_t-x_{t-1}|$, where $c$ is the decimal one-way cost. Compounded return is the product of $1+r_t^{\text{net}}$ minus one. The annualized Sharpe ratio is the sample mean of net excess returns divided by their sample standard deviation, times the square root of annual periods.

For market returns of 2%, 4% and −3% and end-of-period signals +1, −1 and 0, a flat start produces positions 0, +1 and −1. With zero fees the net returns are 0%, 4%, and 3%, for a compounded 7.12%. With a 10 bps one-way cost the latter two returns become 3.9% and 2.8%, yielding 6.8092%.

### From two experiments to a familywise decision

Welch's statistic divides the difference in means by $\sqrt{s_1^2/n_1+s_2^2/n_2}$. The degrees of freedom depend on each sample size and variance. This is why a pooled-variance calculation can disagree even when the data are transcribed correctly. With raw p-values 0.018 and 0.043 and familywise alpha 0.05, Bonferroni rejects only the first. Holm compares 0.018 with 0.025, then 0.043 with 0.05 and rejects both.

## Read the training code

Supervised fine-tuning interleaves final answers and checked calculator transcripts. Teacher forcing feeds the model the whole token sequence and uses a causal mask. The loss mask additionally decides which next-token positions train the model. Tool output is visible conditioning context but carries no loss. The trainer should learn how to respond to a number without being trained to generate the tool observation. For a weight matrix $W$, LoRA trains two low-rank factors $A$ and $B$ with effective weights $W + (\alpha/r)BA$, where $r$ is the adapter rank. Only the query and value projections get these factors. The released V2 SFT adapter has 1,146,880 parameters over a 596,049,920-parameter checkpoint, about 0.19% of the base parameter count. [LoRA paper](https://arxiv.org/abs/2106.09685)

A useful debugging order is to print the templated prompt, inspect token IDs at the assistant boundary, verify the expected labels, and compare adapter parameters before and after an optimizer step. The [training integration test](../../tests/test_study_training.py) does this against a small transformer with an actual optimizer. It also compares logits after a saved adapter reload and after interrupt-and-resume from a real checkpoint.

For GRPO, sample several completions for the same task. The reward identifies correct fields and correct completed tasks. A group-relative advantage subtracts the group's mean reward and, in the group-scaled variant, divides by the group's reward standard deviation plus an epsilon. A uniform reward gives zero centered advantages. Adding rollouts can expose differences only if the policy has plausible alternative behaviors. Sampling more from a near-deterministic policy can still produce a uniform group. [DeepSeekMath](https://arxiv.org/abs/2402.03300), [DAPO](https://arxiv.org/abs/2503.14476)

The semantic arm extends reward for incomplete tasks using argument and step agreement with the reference call plan. The matching is one-to-one, so a duplicate invocation earns no additional credit. Keep reward, exact held-out accuracy and gradient statistics separate. Reward ties at one indicate easy prompts. Ties at zero could come from an impossible search problem, a bad policy, or a grading metric that cannot see useful intermediate work.

The policy loss uses an importance ratio between the current and sampled policies. Writing the ratio as $r$ and the group advantage as $A$, the clipped surrogate per model token is the smaller of $rA$ and $\operatorname{clip}(r,1-\epsilon,1+\epsilon)A$. The study uses the pinned trainer's default DAPO loss normalization across active model tokens. Tool observations are excluded from the loss. [TRL loss options](https://huggingface.co/docs/trl/v1.18.0/en/grpo_trainer), [DAPO](https://arxiv.org/abs/2503.14476)

The KL arm uses a frozen copy of the supervised adapter as the reference. This penalizes policy drift toward high-reward but unhelpful behavior. A uniform group still provides zero task advantage. Continued SFT gives a control for simply applying more updates from the same initialization.

Under a binary reward and independent draws, the probability of a tied group of size $K$ is $p^K + (1-p)^K$ for success probability $p$. More samples help most when the policy sometimes solves the task and sometimes fails. The monitored training policy is stochastic, and real rewards include partial credit, so the empirical tie rate is measured from the rollouts.

Consider a group with rewards 0.1, 0.1, 0.2 and 1.0. Its mean is 0.35. With sample-standard-deviation scaling, the advantages are approximately −0.57, −0.57, −0.34 and +1.49 before token and batch normalization. The four scores determine their meaning within this group. If all four get 0.1, the centered rewards and the policy-gradient contribution from those scores vanish.

## Interpret the comparisons

A strong tool transcript can teach interface use at inference time. A schema constraint can eliminate a missing-brace problem, but the fields can still contain wrong values. A correct supplied observation can remove extraction and tool-selection difficulties. It can also make the task easier by making answers explicit. Treat those conditions as complementary diagnostics. Prompting, formatting, and tool use can interact, so report each intervention's measured effect.

Use paired comparisons on identical tasks. If a variant improves 12 and worsens 8 of 100 tasks, its exact-accuracy improvement is four percentage points even if there are 80 ties. The bootstrap resamples pairs within each family and distribution. These intervals quantify task-sampling uncertainty under the frozen mixture. Compare independent training seeds to estimate training variation and report it alongside the task intervals. [Bootstrap methods](https://doi.org/10.1214/aos/1176344552)

Larger weights can improve accuracy but require more memory bandwidth per generated token. A model that generates a longer answer or takes additional tool turns can be slower even at the same per-token throughput. Compare the same hardware, budgets and prompt policies when making a scaling claim.

On the full V2 test panel, the small supervised model recovered all 32 quote feeds and matched every expected calculator call on 46 tasks. It solved zero tasks exactly. In the scale comparison, 4B solved 13 of the same 32 tasks that produced four solves at 1.7B and one for supervised 0.6B. These results give concrete examples of tool recovery, whole-task accuracy, and latency moving at different rates. Use the annotated traces to show where a valid observation stopped being useful. [Failure annotations](../../results/v2/failure-cases.json), [Scale results](../../results/v2/scale-summary.json)

## Interview questions and exercises

1. **Why were the two audit passes needed?** Describe the failure if tool and reference implementations share a sign bug. Then change a saved transcript and confirm the independent regrader detects the new verdict. Work on a scratch copy.
2. **How can format improve while task accuracy stays flat?** Calculate this from the V1 benchmark audit and the validation schema arm. Then inspect a well-formed wrong answer and name the smallest semantic change that would fix it.
3. **When is more rollout diversity counterproductive?** Compare two sets of eight samples with the same mean reward. In one, variation comes from different correct steps. In the other it comes from malformed outputs. Explain what the advantage would promote in each set.
4. **What causes a hidden test leak with few-shot prompting?** Modify demonstration selection to exclude an entire workflow rather than only the current task ID. Verify the exclusion by printing training and demonstration IDs. Use validation for the experiment.
5. **Can the same Sharpe statistic have correct arithmetic and be invalid financially?** Extend the three-period example with a delayed signal, nonzero per-period cash and a 10 bps cost. Show why a signal release timestamp matters even if input lengths match.
6. **Why retain continued SFT and a no-KL arm?** Propose a comparison that changes one training variable and list quantities to match or report. Include base initialization, sampled task IDs, rollout tokens, optimizer steps and wall time.
7. **What exactly did the deterministic solver prove?** Explain its access to typed inputs and workflow routing. Design a stronger text-only rules baseline for one family, then test it against two layout variants and one changed workflow.
8. **How would you reproduce one fixture end to end?** Generate the V2 corpus into a scratch directory, compare its manifest hash, load the local JSONL via Hugging Face Datasets, run the call procedure, and verify the canonical grade.
9. **What do four wins on 256 paired tasks establish?** Calculate the empirical accuracy gain and the exact two-sided binomial probability when all four disagreements favor one model. Explain why the remaining 252 ties and the sampling procedure matter when interpreting a bootstrap interval.
