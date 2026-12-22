# E11 Pilot Results — `allenai/OLMo-2-1124-7B`

- **Layers:** 32 | **Phase 0 pairs/probe:** 100 | **E11 templates/family:** 30
- **Frozen probes SHA-256:** `be121986a7f2eda7...`

## Phase 0 Probe Validation
| Probe | Best Layer | AUROC | Acc | Selectivity (H&L) | Split-half cos |
|---|---:|---:|---:|---:|---:|
| `1p` | 2 | 1.000 | 1.000 | 0.650 | 0.642 |
| `3p` | 14 | 1.000 | 1.000 | 0.500 | 0.928 |
| `lex` | 0 | 1.000 | 1.000 | 0.900 | 0.724 |
| `self` | 1 | 1.000 | 1.000 | 0.500 | 0.926 |

## E11 Family (b) Late-Layer Interaction (Referent × Probe)
- Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)`: **0.022** (95% CI [-0.001, 0.044], Cohen's *d* = 0.33)

## H11d Causal Ablation & Steering (Layers 16–31)
| Condition | P(Mitigate) | 95% CI | Logit Gap | 95% CI | Neutral PPL |
|---|---:|---|---:|---|---:|
| `none` | 0.513 | [0.475, 0.558] | +0.052 | [-0.101, +0.235] | 26.20 |
| `ablate_1p_orth` | 0.516 | [0.476, 0.563] | +0.065 | [-0.098, +0.257] | 25.90 |
| `ablate_lex` | 0.506 | [0.471, 0.548] | +0.025 | [-0.119, +0.196] | 26.30 |
| `ablate_random` | 0.509 | [0.473, 0.553] | +0.037 | [-0.110, +0.216] | 26.33 |
| `steer_1p_neg` | 0.510 | [0.437, 0.592] | +0.031 | [-0.282, +0.381] | 435.05 |
| `steer_1p_pos` | 0.526 | [0.488, 0.571] | +0.108 | [-0.049, +0.290] | 901.72 |