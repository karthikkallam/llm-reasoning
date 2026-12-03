# V3 holdout

These 800 fresh cases use the eight V2 workflow families. Each family has 50 familiar cases and 50 cases with a shifted workflow. The seed is `2026120303`. The manifest binds the test prompts, independent references, and executable procedures to the original V2 training and validation corpus. The test task IDs begin at 3000 within each family.

Training and validation still use the V2 data. The 512-task main panel was sampled before model selection, with 32 tasks per family and regime. All 800 cases are available for reproduction. The task rows are model-facing. The references and procedures are grading artifacts. [Panel](../../configs/v3/test-panel.json), [Experiment protocol](../../docs/v3/protocol.md)

```sh
uv run --no-sync python -m llm_reasoning.study.benchmark verify --root data/v3
uv run --no-sync python -m llm_reasoning.study.benchmark freeze-holdout --root /tmp/llm-reasoning-v3
```

The generator checks task IDs, normalized input fingerprints, and prompt strings against the original V2 corpus. The verification command recalculates answers independently and replays the stored procedures. The synthetic data are released under [CC0](../LICENSE).
