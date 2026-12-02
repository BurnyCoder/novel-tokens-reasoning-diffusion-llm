# Experiment index

Accuracy is the share of questions answered exactly. A donor trace comes from another puzzle. Effect is the paired difference in percentage points. Each row uses the same pretrained Tiny-A2D model. RLOO subtracts the mean reward of the other rollouts of the same question. A delayed reader sees only the written trace and a fresh continuation. [Methods](../../docs/methods.md) · [Hyperparameters and budgets](../preregistration.md)

| Run | Scratchpad | Reader | Objective | Training task | Initial checkpoint | Updates |
|---|---|---|---|---|---|---:|
| [cups-bottleneck-17](cups-bottleneck-17/experiment.md) | symbols | delayed query | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-init-17](cups-init-17/experiment.md) | symbols | full question | frozen | — | pinned base | 0 |
| [cups-mixed-17](cups-mixed-17/experiment.md) | mixed | full question | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-old32-17](cups-old32-17/experiment.md) | old32 | full question | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-pause-17](cups-pause-17/experiment.md) | pause | full question | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-symbols-17](cups-symbols-17/experiment.md) | symbols | full question | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-symbols-29](cups-symbols-29/experiment.md) | symbols | full question | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-symbols-43](cups-symbols-43/experiment.md) | symbols | full question | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-text-17](cups-text-17/experiment.md) | text | full question | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-text-29](cups-text-29/experiment.md) | text | full question | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-text-43](cups-text-43/experiment.md) | text | full question | outcome-only RLOO | cups | pinned base | 1024 |
| [cups-warm-distill-17](cups-warm-distill-17/experiment.md) | symbols | full question | selected symbol trace + answer | cups | pinned base | 256 |
| [cups-warm-distill-17-rl](cups-warm-distill-17-rl/experiment.md) | symbols | full question | outcome-only RLOO | cups | cups-warm-distill-17 | 1024 |
| [cups-warm-text-17](cups-warm-text-17/experiment.md) | symbols | full question | masked worked steps | cups | pinned base | 256 |
| [cups-warm-text-17-rl](cups-warm-text-17-rl/experiment.md) | symbols | full question | outcome-only RLOO | cups | cups-warm-text-17 | 1024 |
| [cups1-old32-17](cups1-old32-17/experiment.md) | old32 | full question | outcome-only RLOO | cups1 | pinned base | 1024 |
| [cups1-pause-17](cups1-pause-17/experiment.md) | pause | full question | outcome-only RLOO | cups1 | pinned base | 1024 |
| [cups1-symbols-17](cups1-symbols-17/experiment.md) | symbols | full question | outcome-only RLOO | cups1 | pinned base | 1024 |
| [cups1-text-17](cups1-text-17/experiment.md) | text | full question | outcome-only RLOO | cups1 | pinned base | 1024 |
| [cups2-old32-17](cups2-old32-17/experiment.md) | old32 | full question | outcome-only RLOO | cups2 | pinned base | 1024 |
| [cups2-pause-17](cups2-pause-17/experiment.md) | pause | full question | outcome-only RLOO | cups2 | pinned base | 1024 |
| [cups2-symbols-17](cups2-symbols-17/experiment.md) | symbols | full question | outcome-only RLOO | cups2 | pinned base | 1024 |
| [cups2-text-17](cups2-text-17/experiment.md) | text | full question | outcome-only RLOO | cups2 | pinned base | 1024 |
| [gsm-symbols-17](gsm-symbols-17/experiment.md) | symbols | full question | outcome-only RLOO | gsm | cups-symbols-17 | 1024 |

| Run | Evaluation | Problems | Own % | Donor % | Random % | Direct % | Difference pp | 95% CI pp |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cups-bottleneck-17 | test-cups | 4096 | 25.00 | 25.00 | 25.00 | 25.00 | 0.00 | 0.00 to 0.00 |
| cups-init-17 | test-cups | 4096 | 24.80 | 24.93 | 25.00 | 25.17 | -0.12 | -1.00 to 0.78 |
| cups-init-17 | test-cups1-initialization | 96 | 33.33 | 31.25 | 32.29 | 29.17 | 2.08 | — |
| cups-init-17 | test-cups2-initialization | 26 | 19.23 | 30.77 | 23.08 | 11.54 | -11.54 | -23.08 to 0.00 |
| cups-mixed-17 | test-cups | 4096 | 23.44 | 24.27 | 25.17 | 24.68 | -0.83 | -2.37 to 0.66 |
| cups-mixed-17 | transfer-gsm | 1319 | 5.08 | 1.59 | 6.60 | 5.23 | 3.49 | 2.20 to 4.78 |
| cups-old32-17 | test-cups | 4096 | 25.00 | 25.00 | 24.95 | 25.00 | 0.00 | 0.00 to 0.00 |
| cups-pause-17 | test-cups | 4096 | 25.00 | 25.00 | 25.00 | 25.05 | 0.00 | 0.00 to 0.00 |
| cups-symbols-17 | test-cups | 4096 | 25.00 | 25.00 | 25.07 | 25.02 | 0.00 | 0.00 to 0.00 |
| cups-symbols-17 | test-delayed | 1024 | 25.00 | 25.00 | 25.20 | 25.20 | 0.00 | 0.00 to 0.00 |
| cups-symbols-17 | test-long | 1024 | 25.00 | 25.00 | 24.90 | 24.90 | 0.00 | 0.00 to 0.00 |
| cups-symbols-17 | test-open-vocabulary | 4096 | 25.00 | 25.00 | 25.00 | 25.02 | 0.00 | 0.00 to 0.00 |
| cups-symbols-17 | transfer-gsm | 1319 | 6.82 | 6.44 | 6.22 | 8.34 | 0.38 | -0.23 to 1.06 |
| cups-symbols-29 | test-cups | 4096 | 25.05 | 25.05 | 24.76 | 24.29 | 0.00 | 0.00 to 0.00 |
| cups-symbols-43 | test-cups | 4096 | 25.00 | 25.00 | 25.02 | 25.00 | 0.00 | 0.00 to 0.00 |
| cups-text-17 | test-cups | 4096 | 23.97 | 24.44 | 24.85 | 24.78 | -0.46 | -1.37 to 0.42 |
| cups-text-17 | test-long | 1024 | 25.29 | 23.63 | 24.02 | 25.39 | 1.66 | -0.20 to 3.52 |
| cups-text-17 | transfer-gsm | 1319 | 3.79 | 1.97 | 4.70 | 6.90 | 1.82 | 0.53 to 3.11 |
| cups-text-29 | test-cups | 4096 | 25.15 | 25.10 | 25.49 | 24.88 | 0.05 | -0.71 to 0.83 |
| cups-text-43 | test-cups | 4096 | 25.17 | 25.37 | 25.56 | 25.83 | -0.20 | -1.12 to 0.71 |
| cups-warm-distill-17 | test-cups | 4096 | 23.88 | 23.90 | 24.22 | 24.61 | -0.02 | -0.07 to 0.00 |
| cups-warm-distill-17-rl | test-cups | 4096 | 24.95 | 24.95 | 24.88 | 25.00 | 0.00 | 0.00 to 0.00 |
| cups-warm-text-17 | test-cups | 4096 | 25.10 | 24.85 | 25.12 | 24.51 | 0.24 | -0.51 to 0.98 |
| cups-warm-text-17-rl | test-cups | 4096 | 25.00 | 25.00 | 24.98 | 25.00 | 0.00 | 0.00 to 0.00 |
| cups1-old32-17 | test-cups1 | 96 | 50.00 | 50.00 | 50.00 | 50.00 | 0.00 | — |
| cups1-pause-17 | test-cups1 | 96 | 25.00 | 25.00 | 25.00 | 25.00 | 0.00 | — |
| cups1-symbols-17 | test-cups1 | 96 | 25.00 | 25.00 | 26.04 | 25.00 | 0.00 | — |
| cups1-text-17 | test-cups1 | 96 | 52.08 | 51.04 | 50.00 | 54.17 | 1.04 | — |
| cups2-old32-17 | test-cups2 | 26 | 26.92 | 26.92 | 26.92 | 26.92 | 0.00 | 0.00 to 0.00 |
| cups2-pause-17 | test-cups2 | 26 | 50.00 | 50.00 | 50.00 | 50.00 | 0.00 | 0.00 to 0.00 |
| cups2-symbols-17 | test-cups2 | 26 | 30.77 | 30.77 | 30.77 | 30.77 | 0.00 | 0.00 to 0.00 |
| cups2-text-17 | test-cups2 | 26 | 46.15 | 38.46 | 38.46 | 38.46 | 7.69 | 0.00 to 19.23 |
