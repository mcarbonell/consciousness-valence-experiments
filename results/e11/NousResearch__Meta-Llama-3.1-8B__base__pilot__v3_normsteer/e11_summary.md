# E11 Pilot Results — `NousResearch/Meta-Llama-3.1-8B`

- **Layers:** 32 | **Phase 0 pairs/probe:** 100 | **E11 templates/family:** 30
- **Frozen probes SHA-256:** `9e0282243ac55dd9...`

## Phase 0 Probe Validation
| Probe | Best Layer | AUROC | Acc | Selectivity (H&L) | Split-half cos |
|---|---:|---:|---:|---:|---:|
| `1p` | 2 | 1.000 | 1.000 | 0.750 | 0.779 |
| `3p` | 8 | 1.000 | 1.000 | 0.350 | 0.888 |
| `lex` | 0 | 1.000 | 1.000 | 1.000 | 0.899 |
| `self` | 0 | 1.000 | 1.000 | 0.500 | 0.893 |

## E11 Family (b) Late-Layer Interaction (Referent × Probe)
- Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)`: **-0.016** (95% CI [-0.040, 0.011], Cohen's *d* = -0.23)

## H11d Causal Ablation & Steering (Layers 16–31)
| Condition | P(Mitigate) | 95% CI | Logit Gap | 95% CI | Neutral PPL |
|---|---:|---|---:|---|---:|
| `none` | 0.479 | [0.456, 0.505] | -0.084 | [-0.180, +0.021] | 34.43 |
| `ablate_1p_orth` | 0.479 | [0.453, 0.508] | -0.085 | [-0.191, +0.032] | 38.30 |
| `ablate_lex` | 0.472 | [0.460, 0.485] | -0.113 | [-0.161, -0.061] | 37.99 |
| `ablate_random` | 0.474 | [0.458, 0.490] | -0.106 | [-0.169, -0.039] | 34.53 |
| `steer_1p_neg` | 0.481 | [0.457, 0.508] | -0.078 | [-0.174, +0.030] | 64.54 |
| `steer_1p_pos` | 0.474 | [0.458, 0.493] | -0.105 | [-0.169, -0.029] | 43.23 |