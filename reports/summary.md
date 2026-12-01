# Study summary

On 4,096 held-out programs, the first trained checkpoint answered 25.00% correctly with its own trace and 25.00% after a donor swap. The difference was 0.00 percentage points (paired 95% interval 0.00 to 0.00). Its upper bound is below the registered five-point target.

| Run | Evaluation | Problems | Own % | Donor % | Random % | Direct % | Difference pp | 95% CI pp |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cups-init-17 | test-cups | 4096 | 24.80 | 24.93 | 25.00 | 25.17 | -0.12 | -1.00 to 0.78 |
| cups-symbols-17 | test-cups | 4096 | 25.00 | 25.00 | 25.07 | 25.02 | 0.00 | 0.00 to 0.00 |

## Secondary checkpoint comparisons

| First checkpoint | Comparison | Evaluation | Paired accuracy difference pp | 95% CI pp |
|---|---|---|---:|---|
| cups-symbols-17 | cups-init-17 | test-cups | 0.20 | -1.66 to 2.03 |

cups-init-17 on test-cups answered 24.80% correctly with its own trace and 24.93% after the donor swap. The paired difference was -0.12 percentage points. Interval classification: rules out material effect.

cups-symbols-17 on test-cups answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.
