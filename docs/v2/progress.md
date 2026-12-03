# Study v2 progress

The original code, benchmark and results are available at the [v1 study release](https://github.com/karthikkallam/llm-reasoning/releases/tag/v0.2.0). The immutable reference commit is `3dfe5a9519babc3c34f432cec2ca3999cc090550`. New data, adapters and results have their own paths.

| Workstream | Completion check | State |
| --- | --- | --- |
| V1 audit | Reconstruct each answer from saved turns and calls, independently regrade, and explain zero-variance groups | Started |
| V2 benchmark | 4,000 train, 400 validation, 400 ID test, 400 OOD test, checksummed; validate a second solver against every reference | Pending |
| Baselines | Paired plain, stronger, few-shot tools, thinking and schema-constrained comparisons with costs | Pending |
| Attribution | Separate format, actual tool use, correct arguments and interpretation of correct observations | Pending |
| Training | Train a V2 SFT adapter and a matched continued-SFT control; check updates, masks and checkpoint resumption | Pending |
| RL | Hold prompts fixed for variance probes; train selected arms and account for seed, compute and KL | Pending |
| Scale | Pin, pilot and evaluate Qwen3-1.7B; check the local memory and runtime budget for 4B | Started |
| Interfaces | Verify dataset/adapter Hugging Face loading, training CI, FastAPI, MCP, Docker, Harbor and Linux vLLM | Pending |
| Publication | Execute notebook, verify report and learning guide, clean-clone reproduction, publish release and follow CI | Pending |

## Session notes

- 2026-12-03. Created the `study-v2` branch from the published V1 source and verified that GitHub reports write access. This Mac has an M2 Pro and 16 GiB of unified memory. PyTorch 2.15.0 can execute on MPS when launched with hardware access. CUDA is unavailable on this machine.
- The public Qwen3-1.7B snapshot download is in progress under the workspace cache. Hugging Face Hub reports no authenticated session. Local Hub loaders and packaging can be verified without an account.
- For an interrupted run, recover the exact command and output path from this log. Preserve the run directory and resume from its latest complete checkpoint. Held-out evaluation must use the same settings and task IDs when resumed.
- Audited all 960 V1 trials against their references. Independent grading matched every saved verdict. Of 50 GRPO steps, 34 had both tied rewards and a zero gradient norm. The tied rewards were 24 at 1.0, 4 at 0.1, and 6 at 0.0. All 88 analytical calls to the Sharpe calculator in the trained conditions were syntactically valid; none matched the full expected argument record on the weekly Sharpe tasks. Details are in `results/v2/v1-audit.json`.
