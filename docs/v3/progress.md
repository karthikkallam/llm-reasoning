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
- The unannotated 1.7B pilot finished its 64 updates in 901.8 training seconds on MPS at a peak process footprint of 10,844,426,416 bytes. The final adapter SHA-256 is `2b19036f54be8bd73323be45681e3106bd4ae2367ee0a4518d3f010c8e998e27`. This measures a fit and leaves model quality to matched validation. [Control training](../../results/v3/pilot-tools-42)
- The grounded MPS fit stopped at 10% battery after three updates, before its first checkpoint. It restarted from the same inputs and seed after charging resumed. [Interrupted attempt](../../results/v3/interrupted-grounded-42)
- A float32 Linux pilot on Intel Xeon 6975P-C completed two grounded updates in 219.9 seconds. Restoring the first checkpoint preserved its optimizer record and reproduced the exact final adapter hash. The resumed invocation took 121.4 seconds. Its precision and batch settings are in the record. [CPU training records](../../results/v3/cpu-hardware-17b), [CPU run](https://github.com/karthikkallam/llm-reasoning/actions/runs/47192700617)
- Replayed 104 archived validation episodes with the new workflow metrics, including static and dynamic tool calls. In the 32 archived upstream 1.7B tool-demonstration tasks, 30 of 32 expected handoffs executed in order and 25 were generated after the supplying observation. Of 66 fields with usable observations, 64 reflected the observations and 37 also agreed with the reference. [Validation audit](../../results/v3/workflow-validation-audit.json)
- The earlier CPU validation stopped when the workflow scorer assumed all look-ahead cases had two replays. A clean candidate uses one replay for both returns. The fix passed comparison against the scripted references on all 400 validation and 800 fresh test cases. [Initial runner failure](https://github.com/karthikkallam/llm-reasoning/actions/runs/47193391490), [Corrected run](https://github.com/karthikkallam/llm-reasoning/actions/runs/47194682358)

## Resume

Check the most recent saved checkpoint and its `trainer_state.json` in the recorded run directory. Reuse its command with `--resume` and the exact original configuration. Resume an evaluation in the existing output directory so completed individual trials can be reused.
