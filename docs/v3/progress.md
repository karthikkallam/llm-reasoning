# V3 progress

| Workstream | Completion check | State |
| --- | --- | --- |
| Hardware | Fit the pinned 1.7B checkpoint, save and restore an adapter, and record resource use | Two MPS updates and an eight-task adapter reload checked |
| Holdout | Independently verify 800 fresh cases and fix the 512-task paired panel | Frozen and checked |
| Supervision | Check masked targets and compare original and grounded trajectories on validation | In progress |
| Scale | Fit the selected recipe on substantially more of the 4,000 training cases | Pending the trajectory pilot |
| Policy | Probe reward variation and compare with continued supervision using matched tasks | Pending the selected SFT adapter |
| Evidence | Evaluate the matched panel and independently regrade the raw traces | Pending checkpoint and decoding selection |
| Release | Reproduce from a clean checkout, verify CI, and publish the data and adapters | Pending results |

## Runs and decisions

- Started from the published V2 commit and used fresh `runs/v3` and `results/v3` directories. The cached 1.7B and 4B weights are pinned by revision and per-shard hash. The local M2 Pro has 16 GiB of unified memory and MPS support.
- The first 1.7B hardware pilot ran two rank-eight LoRA updates with one example per batch, activation checkpointing, and bf16 base weights. It processed 4,578 input tokens in 26.18 training seconds, with a 10,275,606,536-byte peak process footprint. Both gradient norms were nonzero. The completed adapter hash is `8030beb777e407d547b932d670ca269c8dc93bb8bbbbafee65bd2a859b8d22b2`. [Pilot record](../../results/v3/hardware-17b)
- Reloaded the hardware pilot adapter and independently checked all eight recorded validation episodes. [Validation traces](../../results/v3/validation/hardware-17b/tools)
- Froze the fresh holdout with manifest SHA-256 `ce60c386c94d2d1148a4edd1ab41ff63e9592c08687bebb8570a9fad7f796193`. It reuses the exact V2 development splits and introduces 800 disjoint test tasks. The independent solver verified all 5,200 combined cases. [Data and manifest](../../data/v3)
- The matched 64-case pilots use the same rank-16 all-linear LoRA profile, one example per update, seed 42, and learning rate 0.0001. The unannotated encoding contains 147,427 input tokens and 13,710 labels. The grounded encoding contains 151,359 input tokens and 13,765 labels, including 16 final-only episodes. The longest grounded example is 2,618 tokens.

## Resume

Check the most recent saved checkpoint and its `trainer_state.json` in the recorded run directory. Reuse its command with `--resume` and the exact original configuration. Resume an evaluation in the existing output directory so completed individual trials can be reused.
