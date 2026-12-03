# V2 experiment protocol

This follow-up asks which parts of supervised fine-tuning improve tool-augmented reasoning, and when group-relative updates add value after supervision. The V1 comparisons and weights are historical inputs. Diagnostic work on V1 is retrospective.

## Data and selection

Generate 500 training tasks and 50 validation tasks in each of eight families. Generate two disjoint sets of 50 test tasks per family. The in-distribution test uses the training workflow with fresh data and wording. The out-of-distribution test changes both the input or presentation regime and a workflow rule. Each final test set contains 400 items. Record the seed, split hashes, group labels and frozen reference answers. The task text alone reaches the model. References and reference call plans stay on the scoring side of the runner.

Use training-only demonstrations. Only training and validation may guide prompting, reward design, hyperparameters, run length and model selection. Freeze the test data before fitting. The test runner reads references for scoring after inference. The training entry points accept only training tasks. Record the selected settings and task IDs before each held-out run. An infrastructure retry uses the identical settings. Explore unexpected test failures after the final run, without replacing the reported scores.

## Baselines and attribution

Measure exact task and field accuracy, strict output conformance, tool uptake, semantic steps, generated tokens and wall-clock time. Compare matched conditions on identical task IDs. Use the same generation budget for thinking and non-thinking within each comparison, and report budget exhaustion. Evaluate a deterministic typed-input solver as a benchmark check. It receives the intended workflow and computes using the public tools. Models infer the workflow from the task text.

Use the V1 six-arm comparison as the starting point. Reconstruct the submitted answers from raw turns and independently verify the stored verdicts. On validation, compare explicit units and instructions, a verified tool transcript, the thinking switch and grammar-constrained answer generation. A relaxed parse of existing responses estimates recoverable formatting failures. Supplying correct tool observations estimates what the model can extract and conclude given correct inputs. A prompt change can affect several behaviors, so interpret each intervention separately.

Evaluate the available untuned Qwen3 variants with exactly the same prompts and budgets as the matching 0.6B baseline. Report model revision, weight precision, hardware, successful solutions, per-task latency and output tokens. Report valid tool arguments separately from schema validity. Use native checkpoint precision for the primary model-size comparison when it fits in memory.

## GRPO diagnosis

Reconstruct V1 reward/gradient statistics before designing the follow-up. Probe the same training prompts from the same SFT initialization with shared draws for comparing four versus eight rollouts. Compare default versus wider sampling on the same prompts. Score each rollout with the original grade-based reward and with partial semantic credit from the independent call plan. Track exact duplicate trajectories, reward ties, all-correct and all-incorrect groups, semantic credit and clipping. An increase in variance is useful only if it identifies meaningful improvements in behavior.

Include continued supervision from the same initialization. Expose learning rate, rollout count, sampling, curriculum, KL coefficient and training duration. Advance configurations using validation evidence and record the unrun arms. Pilot on the M2 Pro and run additional seeds and longer arms when feasible. Report actual optimizer steps, rollouts, token counts, checkpoint hashes, and wall time. A single training seed supports a comparison of the resulting checkpoints. Independent fits estimate seed-to-seed variability.

## Analysis and publication

Resample paired tasks within family and distribution buckets for 95% intervals on accuracy differences. Report the denominator and all failed attempts. Use the same task panel for a comparison and report full-split and preselected-panel results separately. Archive traces, settings, data fingerprints, and released checkpoint weights. Independently regrade from raw turns and check that any grading mismatch is explained. Report discrepancies and negative experiments. Use local hardware and standard free public runners.

## Checkpoint selection and compute limits

The validation panel samples four training-workflow tasks per family using the fixed panel seed. Prompt baselines share seed 42 and a 640-token V2 limit. The SFT duration comparison trains the same 128-example pool from the V1 supervised checkpoint. It checks the 24-step version and one complete pass. The short fit uses seeds 42 and 77. Select the GRPO initializer from the two seed-42 runs by validation exact solutions, then correct fields, then fewer updates. Seed 77 estimates variability for the short fit.

The first controlled V2 GRPO arms use the same eight training tasks, four samples per task, seed 42, and the same supervised initialization. Compare grade-only and semantic credit, then measure a KL term of 0.02 and an easy-to-hard schedule with semantic credit. The schedule sorts tasks by the number of steps in their checked procedure. It changes their presentation order while retaining the task set. A longer semantic arm repeats the task set and saves an intermediate checkpoint. The continued-SFT control uses the same training task IDs and update count as the eight-step GRPO arms. Each optimizer update receives four supervised examples. Count actual rollout and supervised tokens separately.

The fixed-policy probes vary eight versus four samples and default versus wider sampling. Compare them on paired prompts with identical inputs and inspect whether score differences represent correct arguments. Run wider or eight-rollout optimization only if the pilot can fit it without sustained memory pressure. Train a replicate of the selected GRPO profile at another seed when its cost permits. Choose the GRPO checkpoint for test by validation exact solutions, correct fields and then shorter training.

All primary test arms share the frozen 256-task panel, with 128 tasks from each regime. Lower-cost exploratory tests use prespecified nested or validation-only panels and report their exact denominator. Compare local model sizes at bfloat16 on the same Mac when they fit. The CPU dynamic INT8 experiment is a separate matched comparison with the same PyTorch checkpoint in float32.

The V2 short-SFT validation showed successful feed retries followed by invalid nulls and
misread final observations. A separate validation arm applies the public answer grammar
once the third observation has exhausted the tool budget. Earlier turns keep the same
tools and decoding. This condition tests final response formatting under the existing budget.

The model-size comparison also has a nested 64-task panel, saved before held-out inference.
The 1.7B pilot's latency motivated this compute limit. If 4B fits but would exceed the
run budget on that panel, use its frozen 32-task subset and compare the same subset of
the smaller models. Report which panel each paired interval uses.

## Execution after local memory pressure

The continued-SFT control may run in float32 on Linux CPU after the Metal attempt stalls. Keep its training schedule and initialization fixed. Record the device and preserve the failed attempt. For policy selection, use the first complete validation matrix from one device and precision. Keep any matching second-device trials as a sensitivity check.

The Linux CPU pilots ran close to their time limits and the Mac resumed inference at its earlier pace after a restart. Use bfloat16 on the same Mac for the fixed 256-task primary panel and the nested model-size comparison. Complete the nested panel first, retain its saved trials, and extend it with the remaining fixed task IDs. The Linux vLLM throughput run is a separate workload. Its first V2 API smoke used `test-revision-050`, which is outside all three comparison panels. The published workflow uses `validation-revision-000` for that check.
