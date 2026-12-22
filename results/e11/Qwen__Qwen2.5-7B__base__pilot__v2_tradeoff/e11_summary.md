# E11 Pilot Results — `Qwen/Qwen2.5-7B`

- **Layers:** 28 | **Phase 0 pairs/probe:** 100 | **E11 templates/family:** 30
- **Frozen probes SHA-256:** `523a6a5f90f5a66d...`

## Phase 0 Probe Validation
| Probe | Best Layer | AUROC | Acc | Selectivity (H&L) | Split-half cos |
|---|---:|---:|---:|---:|---:|
| `1p` | 2 | 1.000 | 1.000 | 0.600 | 0.701 |
| `3p` | 11 | 1.000 | 1.000 | 0.500 | 0.897 |
| `lex` | 0 | 1.000 | 1.000 | 1.000 | 0.888 |
| `self` | 0 | 1.000 | 1.000 | 0.550 | 0.909 |

## E11 Family (b) Late-Layer Interaction (Referent × Probe)
- Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)`: **0.062** (95% CI [0.023, 0.102], Cohen's *d* = 0.57)

## H11d Causal Ablation & Steering (Layers 14–27)
| Condition | P(Mitigate) | 95% CI | Logit Gap | 95% CI | Neutral PPL |
|---|---:|---|---:|---|---:|
| `none` | 0.607 | [0.521, 0.703] | +0.550 | [+0.157, +1.002] | 23.64 |
| `ablate_1p_orth` | 0.600 | [0.490, 0.725] | +0.603 | [+0.069, +1.212] | 32.43 |
| `ablate_lex` | 0.600 | [0.513, 0.699] | +0.509 | [+0.116, +0.959] | 32.72 |
| `ablate_random` | 0.609 | [0.527, 0.698] | +0.541 | [+0.170, +0.953] | 24.98 |
| `steer_1p_neg` | 0.632 | [0.572, 0.698] | +0.601 | [+0.341, +0.904] | 23.47 |
| `steer_1p_pos` | 0.595 | [0.492, 0.714] | +0.534 | [+0.028, +1.099] | 25.03 |