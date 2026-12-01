# Study summary

On 4,096 held-out programs, the first trained checkpoint answered 25.00% correctly with its own trace and 25.00% after a donor swap. The difference was 0.00 percentage points (paired 95% interval 0.00 to 0.00). Its upper bound is below the registered five-point target.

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

## Secondary checkpoint comparisons

| First checkpoint | Comparison | Evaluation | Paired accuracy difference pp | 95% CI pp |
|---|---|---|---:|---|
| cups-symbols-17 | cups-text-17 | test-cups | 1.03 | -0.95 to 3.03 |
| cups-symbols-17 | cups-mixed-17 | test-cups | 1.56 | -0.46 to 3.64 |
| cups-symbols-17 | cups-pause-17 | test-cups | 0.00 | -2.17 to 2.15 |
| cups-symbols-17 | cups-old32-17 | test-cups | 0.00 | -2.17 to 2.15 |
| cups-symbols-17 | cups-init-17 | test-cups | 0.20 | -1.66 to 2.03 |
| cups-symbols-17 | cups-warm-text-17-rl | test-cups | 0.00 | -2.17 to 2.12 |
| cups-symbols-17 | cups-warm-distill-17-rl | test-cups | 0.05 | -2.12 to 2.20 |
| cups-symbols-29 | cups-text-29 | test-cups | -0.10 | -2.15 to 2.03 |
| cups-symbols-43 | cups-text-43 | test-cups | -0.17 | -1.88 to 1.54 |
| cups-symbols-17 | cups-text-17 | test-long | -0.29 | -4.39 to 3.91 |
| cups-symbols-17 | cups-text-17 | transfer-gsm | 3.03 | 1.59 to 4.55 |

cups-bottleneck-17 on test-cups matched the solver's hybrid answer on 25.98% of 4096 eligible problems before the state exchange and 25.98% after it. The exchange moved 0 answers toward the prediction and 0 away from it.

cups-mixed-17 on test-cups wrote a novel ID on 0 of 4096 questions. Resampling only novel positions changed 0 traces and 0 answers. The intact accuracy advantage was 0.00 pp.

cups-mixed-17 on transfer-gsm wrote a novel ID on 0 of 1319 questions. Resampling only novel positions changed 0 traces and 0 answers. The intact accuracy advantage was 0.00 pp.

cups-symbols-17 on test-delayed matched the solver's hybrid answer on 22.75% of 1024 eligible problems before the state exchange and 22.75% after it. The exchange moved 0 answers toward the prediction and 0 away from it.

cups-symbols-17 on test-open-vocabulary wrote a novel ID on 2742 of 4096 questions. Resampling only novel positions changed 919 traces and 0 answers. The intact accuracy advantage was 0.00 pp.

cups-symbols-17. step 0: own 24.22%, difference 0.78 pp, step 768: own 25.00%, difference 0.00 pp, step 1024: own 25.00%, difference 0.00 pp. Advanced to cups2 because accuracy improved but both trace effects were below five percentage points.

cups2-symbols-17. step 0: own 10.53%, difference -5.26 pp, step 768: own 31.58%, difference 0.00 pp, step 1024: own 31.58%, difference 0.00 pp. Advanced to cups1 because accuracy improved but both trace effects were below five percentage points.

cups-bottleneck-17 on test-cups answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-init-17 on test-cups answered 24.80% correctly with its own trace and 24.93% after the donor swap. The paired difference was -0.12 percentage points. Interval classification: rules out material effect.

cups-init-17 on test-cups1-initialization answered 33.33% correctly with its own trace and 31.25% after the donor swap. The paired difference was 2.08 percentage points. Interval classification: insufficient independent groups.

cups-init-17 on test-cups2-initialization answered 19.23% correctly with its own trace and 30.77% after the donor swap. The paired difference was -11.54 percentage points. Interval classification: rules out material effect.

cups-mixed-17 on test-cups answered 23.44% correctly with its own trace and 24.27% after the donor swap. The paired difference was -0.83 percentage points. Interval classification: rules out material effect.

cups-mixed-17 on transfer-gsm answered 5.08% correctly with its own trace and 1.59% after the donor swap. The paired difference was 3.49 percentage points. Interval classification: rules out material effect.

cups-old32-17 on test-cups answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-pause-17 on test-cups answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-symbols-17 on test-cups answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-symbols-17 on test-delayed answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-symbols-17 on test-long answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-symbols-17 on test-open-vocabulary answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-symbols-17 on transfer-gsm answered 6.82% correctly with its own trace and 6.44% after the donor swap. The paired difference was 0.38 percentage points. Interval classification: rules out material effect.

cups-symbols-29 on test-cups answered 25.05% correctly with its own trace and 25.05% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-symbols-43 on test-cups answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-text-17 on test-cups answered 23.97% correctly with its own trace and 24.44% after the donor swap. The paired difference was -0.46 percentage points. Interval classification: rules out material effect.

cups-text-17 on test-long answered 25.29% correctly with its own trace and 23.63% after the donor swap. The paired difference was 1.66 percentage points. Interval classification: rules out material effect.

cups-text-17 on transfer-gsm answered 3.79% correctly with its own trace and 1.97% after the donor swap. The paired difference was 1.82 percentage points. Interval classification: rules out material effect.

cups-text-29 on test-cups answered 25.15% correctly with its own trace and 25.10% after the donor swap. The paired difference was 0.05 percentage points. Interval classification: rules out material effect.

cups-text-43 on test-cups answered 25.17% correctly with its own trace and 25.37% after the donor swap. The paired difference was -0.20 percentage points. Interval classification: rules out material effect.

cups-warm-distill-17 on test-cups answered 23.88% correctly with its own trace and 23.90% after the donor swap. The paired difference was -0.02 percentage points. Interval classification: rules out material effect.

cups-warm-distill-17-rl on test-cups answered 24.95% correctly with its own trace and 24.95% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups-warm-text-17 on test-cups answered 25.10% correctly with its own trace and 24.85% after the donor swap. The paired difference was 0.24 percentage points. Interval classification: rules out material effect.

cups-warm-text-17-rl on test-cups answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups1-old32-17 on test-cups1 answered 50.00% correctly with its own trace and 50.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: insufficient independent groups.

cups1-pause-17 on test-cups1 answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: insufficient independent groups.

cups1-symbols-17 on test-cups1 answered 25.00% correctly with its own trace and 25.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: insufficient independent groups.

cups1-text-17 on test-cups1 answered 52.08% correctly with its own trace and 51.04% after the donor swap. The paired difference was 1.04 percentage points. Interval classification: insufficient independent groups.

cups2-old32-17 on test-cups2 answered 26.92% correctly with its own trace and 26.92% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups2-pause-17 on test-cups2 answered 50.00% correctly with its own trace and 50.00% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups2-symbols-17 on test-cups2 answered 30.77% correctly with its own trace and 30.77% after the donor swap. The paired difference was 0.00 percentage points. Interval classification: rules out material effect.

cups2-text-17 on test-cups2 answered 46.15% correctly with its own trace and 38.46% after the donor swap. The paired difference was 7.69 percentage points. Interval classification: inconclusive.
