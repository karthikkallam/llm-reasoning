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
- Froze the V2 corpus at commit `d177467` and checked 5,200 independent calculator solutions and saved call procedures. Each family has 500 training examples, 50 validation examples and 50 examples in each test regime. The 256-task paired comparison panel is saved in `configs/study/test-panel.json`.
- Completed the seven-arm V1 validation prompt pilot with 32 cases per arm. The base model's constrained arm returned the requested schema on 32/32 cases and solved 1/32. A verified tool shot solved 6/32. The initial JSON grammar integration imported an obsolete Transformers symbol. The study now uses the grammar library's tokenizer-independent API and a local Qwen token adapter.
- The first V2 SFT pilot exhausted MPS memory with batch size 2 and checkpointing disabled. The batch-one retry initially rejected the Metal memory watermark configuration. A checkpointed repeat with high/low watermarks 1.05/0.9 passed two steps in 10.66 seconds and wrote both checkpoints. Current run: `runs/v2/sft-42`, one epoch over 320 balanced examples, initialized from `adapters/sft`, batch 1, accumulation 4, seed 42. Command: `python -m llm_reasoning.study.train --model-path ../cache/qwen3 --device mps --initializer adapters/sft --output runs/v2/sft-42 --examples-per-family 40 --save-steps 10 --batch 1 --accumulation 4`. Use checkpointing and the successful Metal watermarks when resuming.
- Stopped `runs/v2/sft-42` before its first saved checkpoint when the host began sustained swapping. Reran with frequent cache clearing and MPS high/low watermarks 0.74/0.62. `runs/v2/sft-bounded-42` saved six checkpoints and finished 24 updates in 319.38 seconds. It trained on 48 draws from a 128-task candidate pool. Adapter SHA-256 `e5966f6242b7d8a2460031af05c9b005c593f933143faf7615b9d539a99befc8`. Command: `python -m llm_reasoning.study.train --model-path ../cache/qwen3 --device mps --initializer adapters/sft --output runs/v2/sft-bounded-42 --examples-per-family 16 --steps 24 --save-steps 4 --batch 1 --accumulation 2`.
- The first KL pilot stopped at trainer construction: TRL 1.18 already creates the frozen reference adapter. Removed the duplicate load and added an equality and gradient check for the trainer-created reference. The retry is `runs/v2/grpo-pilot-kl`, initialized from `runs/v2/sft-bounded-42/adapter`, with 2 steps, 4 rollouts, 640 completion tokens, semantic rewards and beta 0.02.
- The offline integration tests fit and reload a small Qwen model using the study path. Tool observations were masked, LoRA tensors updated, and a resumed run reproduced the final logits. The V2 fixtures also passed local Hugging Face Datasets loading, the FastAPI recovery test and a separate MCP stdio client check.
