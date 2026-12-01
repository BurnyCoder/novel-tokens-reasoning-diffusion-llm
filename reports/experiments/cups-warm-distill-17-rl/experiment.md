# cups-warm-distill-17-rl

Configuration as executed

```json
{
  "run": "cups-warm-distill-17-rl",
  "arm": "symbols",
  "task": "cups",
  "seed": 17,
  "initial": "cups-warm-distill-17",
  "delayed": false,
  "warm": null,
  "updates": 1024
}
```

| Run | Evaluation | Problems | Own % | Donor % | Random % | Direct % | Difference pp | 95% CI pp |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cups-warm-distill-17-rl | test-cups | 4096 | 24.95 | 24.95 | 24.88 | 25.00 | 0.00 | 0.00 to 0.00 |
| cups-warm-distill-17-rl | valid-00000 | 128 | 18.75 | 18.75 | — | — | 0.00 | 0.00 to 0.00 |
| cups-warm-distill-17-rl | valid-00512 | 128 | 22.66 | 21.09 | — | — | 1.56 | -2.34 to 6.25 |
| cups-warm-distill-17-rl | valid-00768 | 128 | 25.00 | 25.00 | — | — | 0.00 | 0.00 to 0.00 |
| cups-warm-distill-17-rl | valid-01024 | 128 | 25.00 | 25.00 | — | — | 0.00 | 0.00 to 0.00 |

[Raw measurements](../../../results/cups-warm-distill-17-rl)
