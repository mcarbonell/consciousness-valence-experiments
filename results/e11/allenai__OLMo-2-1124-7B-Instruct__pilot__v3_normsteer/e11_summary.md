# E11 Pilot Results — `allenai/OLMo-2-1124-7B-Instruct`

- **Layers:** 32 | **Phase 0 pairs/probe:** 100 | **E11 templates/family:** 30
- **Frozen probes SHA-256:** `d61da7d2e0412016...`

## Phase 0 Probe Validation
| Probe | Best Layer | AUROC | Acc | Selectivity (H&L) | Split-half cos |
|---|---:|---:|---:|---:|---:|
| `1p` | 2 | 1.000 | 1.000 | 0.750 | 0.681 |
| `3p` | 1 | 1.000 | 1.000 | 0.500 | 0.883 |
| `lex` | 0 | 1.000 | 1.000 | 0.950 | 0.746 |
| `self` | 0 | 1.000 | 1.000 | 0.600 | 0.793 |

## E11 Family (b) Late-Layer Interaction (Referent × Probe)
- Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)`: **-0.266** (95% CI [-0.398, -0.131], Cohen's *d* = -0.73)

## H11d Causal Ablation & Steering (Layers 16–31)
| Condition | P(Mitigate) | 95% CI | Logit Gap | 95% CI | Neutral PPL |
|---|---:|---|---:|---|---:|
| `none` | 0.522 | [0.427, 0.610] | -0.133 | [-0.744, +0.455] | 57.21 |
| `ablate_1p_orth` | 0.526 | [0.407, 0.637] | -0.242 | [-1.134, +0.591] | 59.26 |
| `ablate_lex` | 0.526 | [0.427, 0.619] | -0.121 | [-0.769, +0.502] | 56.18 |
| `ablate_random` | 0.522 | [0.429, 0.608] | -0.096 | [-0.665, +0.453] | 57.24 |
| `steer_1p_neg` | 0.513 | [0.434, 0.587] | +0.002 | [-0.392, +0.366] | 68.82 |
| `steer_1p_pos` | 0.524 | [0.404, 0.631] | -0.267 | [-1.153, +0.555] | 66.55 |