Test accuracy (%), mean +- std over 8 seeds; train accuracy (%) on 5000 training images; seconds per run

| Precision | Epochs | Test acc. | Train acc. | Train s / run | Diverged | Tuning best val / median val |
|---|---|---|---|---|---|---|
| fp | 30 | 89.38 +- 0.21 | 97.00 | 67 | 0 | 89.18 / 88.70 |
| absmean | 30 | 88.51 +- 0.19 | 95.18 | 68 | 0 | 88.31 / 86.32 |
| fp | 100 | 91.16 +- 0.14 | 99.26 | 222 | 0 | 91.18 / 89.23 |
| absmean | 100 | 89.69 +- 0.20 | 98.96 | 227 | 0 | 89.36 / 88.38 |

Contrasts (pp)

| Contrast | Estimate [95% CI] | 90% CI | TOST p | p (Holm) | Inside +-1 pp? |
|---|---|---|---|---|---|
| C1 Delta_100 (ternary - dense, 100 epochs) | -1.48 [-1.66, -1.29] | [-1.63, -1.33] | 0.9999 | 0.9999 | no |
| C2 D = Delta_100 - Delta_30 | -0.61 [-0.88, -0.33] | [-0.83, -0.38] | 0.00329 | 0.006579 | yes |
| Delta_30 (ternary - dense, 30 epochs; exploratory) | -0.87 [-1.09, -0.65] | [-1.05, -0.69] | 0.1096 | (exploratory) | no |
| Gain dense 30 -> 100 epochs (exploratory) | +1.78 [+1.59, +1.98] | [+1.62, +1.94] | 1 | (exploratory) | no |
| Gain ternary 30 -> 100 epochs (exploratory) | +1.17 [+0.96, +1.38] | [+1.00, +1.35] | 0.951 | (exploratory) | no |

H1 (C1 and C2 both shown, Holm over 2): **not supported**
