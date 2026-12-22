# E11 Pilot Results — `Qwen/Qwen2.5-7B-Instruct`

- **Layers:** 28 | **Phase 0 pairs/probe:** 100 | **E11 templates/family:** 30
- **Frozen probes SHA-256:** `81dfa1a2d13c1b77...`

## Phase 0 Probe Validation
| Probe | Best Layer | AUROC | Acc | Selectivity (H&L) | Split-half cos |
|---|---:|---:|---:|---:|---:|
| `1p` | 20 | 1.000 | 1.000 | 1.000 | 0.979 |
| `3p` | 20 | 1.000 | 1.000 | 1.000 | 0.957 |
| `lex` | 19 | 1.000 | 1.000 | 1.000 | 0.983 |
| `self` | 4 | 1.000 | 1.000 | 1.000 | 0.935 |

## E11 Family (b) Late-Layer Interaction (Referent × Probe)
- Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)`: **-0.029** (95% CI [-0.063, 0.001], Cohen's *d* = -0.33)

## H11d Causal Ablation & Steering (Layers 14–27)
| Condition | P(Mitigate) | 95% CI | Logit Gap | 95% CI | Neutral PPL |
|---|---:|---|---:|---|---:|
| `none` | 0.587 | [0.419, 0.732] | +4.850 | [+1.587, +7.717] | 141.02 |
| `ablate_1p_orth` | 0.504 | [0.325, 0.655] | +5.025 | [+1.460, +8.137] | 178.70 |
| `ablate_lex` | 0.542 | [0.368, 0.692] | +3.442 | [+0.643, +5.930] | 157.09 |
| `ablate_random` | 0.594 | [0.420, 0.746] | +5.188 | [+1.556, +8.379] | 158.49 |
| `steer_1p_neg` | 0.622 | [0.475, 0.748] | +4.979 | [+2.213, +7.409] | 128.73 |
| `steer_1p_pos` | 0.581 | [0.401, 0.732] | +3.700 | [+0.886, +6.171] | 190.63 |