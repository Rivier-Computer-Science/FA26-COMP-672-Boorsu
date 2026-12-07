# Test results

Macro F1. Neural networks show the mean ± standard deviation over 5 seeds.

| Subset | n | Positive | Negative | unigram_lr | bigram_lr | unigram_mlp | svd_lr | svd_mlp |
|---|---|---|---|---|---|---|---|---|
| all | 1821 | 909 | 912 | 0.804 | 0.803 | 0.813 ± 0.003 | 0.618 | 0.625 ± 0.005 |
| negated | 322 | 120 | 202 | 0.695 | 0.756 | 0.723 ± 0.011 | 0.566 | 0.578 ± 0.017 |
| not_negated | 1499 | 789 | 710 | 0.819 | 0.807 | 0.825 ± 0.003 | 0.612 | 0.620 ± 0.009 |
| adjacent | 52 | 19 | 33 | 0.727 | 0.710 | 0.714 ± 0.021 | 0.528 | 0.563 ± 0.024 |
| farther | 153 | 70 | 83 | 0.681 | 0.749 | 0.730 ± 0.014 | 0.577 | 0.586 ± 0.024 |
| no_target | 117 | 31 | 86 | 0.685 | 0.780 | 0.702 ± 0.009 | 0.548 | 0.545 ± 0.014 |

## Bigram minus unigram: paired difference in macro F1

| Subset | n | Positive | Negative | Difference | 95% interval | Fixed | Broken |
|---|---|---|---|---|---|---|---|
| all | 1821 | 909 | 912 | -0.001 | [-0.013, +0.011] | 63 | 65 |
| negated | 322 | 120 | 202 | +0.061 | [+0.029, +0.096] | 21 | 4 |
| not_negated | 1499 | 789 | 710 | -0.013 | [-0.026, +0.000] | 42 | 61 |
| adjacent | 52 | 19 | 33 | -0.018 | [-0.096, +0.058] | 1 | 2 |
| farther | 153 | 70 | 83 | +0.068 | [+0.020, +0.119] | 12 | 2 |
| no_target | 117 | 31 | 86 | +0.095 | [+0.037, +0.162] | 8 | 0 |

Adjacent gain minus farther gain: -0.086, 95% interval [-0.178, +0.003]

Success criterion met: **yes** (gain of at least 0.03: True; interval excludes zero: True)

## Cost

| System | Features | Training time (s) |
|---|---|---|
| unigram_lr | 7,178 | 0.30 |
| bigram_lr | 19,292 | 0.37 |
| unigram_mlp | 7,178 | 1.13 |
| svd_lr | 16 | 0.03 |
| svd_mlp | 16 | 0.35 |
