# Qwen3-1.7B supervised control

This adapter is the 64-case training control for a paired validation check. The fit uses rank-16 LoRA over the transformer's linear layers, one example per update, seed 42, and checked tool trajectories. The published V2 checkpoints remain separate. The workflow verifies the exact adapter hash before loading it.
