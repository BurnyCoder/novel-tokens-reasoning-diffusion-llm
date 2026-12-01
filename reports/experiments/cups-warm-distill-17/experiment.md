# cups-warm-distill-17

Configuration as executed

```json
{
  "run": "cups-warm-distill-17",
  "arm": "symbols",
  "task": "cups",
  "seed": 17,
  "initial": null,
  "delayed": false,
  "warm": "distill",
  "updates": 256
}
```

| Run | Evaluation | Problems | Own % | Donor % | Random % | Direct % | Difference pp | 95% CI pp |
|---|---|---:|---:|---:|---:|---:|---:|---|
| cups-warm-distill-17 | test-cups | 4096 | 23.88 | 23.90 | 24.22 | 24.61 | -0.02 | -0.07 to 0.00 |
| cups-warm-distill-17 | valid-00000 | 128 | 24.22 | 23.44 | — | — | 0.78 | -3.91 to 6.25 |
| cups-warm-distill-17 | valid-00128 | 128 | 23.44 | 23.44 | — | — | 0.00 | 0.00 to 0.00 |
| cups-warm-distill-17 | valid-00192 | 128 | 21.88 | 21.88 | — | — | 0.00 | 0.00 to 0.00 |
| cups-warm-distill-17 | valid-00256 | 128 | 18.75 | 18.75 | — | — | 0.00 | 0.00 to 0.00 |

[Raw measurements](../../../results/cups-warm-distill-17)
