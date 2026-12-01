# Planned runs

| Phase | Checkpoint and data | Comparison or test |
|---|---|---|
| Calibration | Disposable Tiny-A2D, seeds disjoint from training | Time the same replay and optimizer path for symbols and ordinary text. Lock updates from timings. |
| Initial and first trained run | Symbols-only, cups, seed 17 | At initialization and final checkpoint evaluate intact, donor, independent random symbols and direct answer. Monitor validation during RL. |
| Alternative alphabet | Mixed, seed 17 | Unbiased sampling over ordinary plus new IDs. Record emitted share and probability mass. Test the symbols-only checkpoint with this alphabet opened. |
| Baselines | Text, pause, restricted 32 existing tokens; seed 17 | Match number of examples, steps, scratchpad slots and reveal rounds. The direct answer control measures a lower-compute route. |
| Warm-ups | Text demonstrations or demonstration-conditioned symbol distillation, then symbols-only RL | Train on verified training examples. Evaluate after warm-up and after RL. Distillation selects by gold-answer probability from a fresh reader. |
| Mechanism and length | Original model and a separately trained delayed-question model | Paired donors, same-state donor, individual symbol substitutions and solver-predicted hybrids. Evaluate longer programs. |
| Replication | Symbols-only and text, seeds 29 and 43 | Same data splits and training budgets. Publish every seed. |
| Math | Frozen cup-trained symbols, mixed, and text; separate copies for in-domain RL | Transfer first, then GSM8K train-only RL. Use identical public test questions and numeric decoding. |
| Easier tasks and return | Both prespecified ladders, seed 17 | Apply validation rule in the [preregistration](preregistration.md); fund before optional sensitivity sweeps. |

Checkpoints store model adapter/rows, optimizer and named random state. Release artifacts after training and evaluation. First seed targets 14 hours, and all training uses one local GPU week. Runtime projections will be updated from actual throughput.
