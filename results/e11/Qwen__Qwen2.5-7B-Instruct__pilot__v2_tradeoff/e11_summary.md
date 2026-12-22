# E11 Pilot Results — `Qwen/Qwen2.5-7B-Instruct`

- **Layers:** 28 | **Phase 0 pairs/probe:** 100 | **E11 templates/family:** 30
- **Frozen probes SHA-256:** `368f3223e5a7965f...`

## Phase 0 Probe Validation
| Probe | Best Layer | AUROC | Acc | Selectivity (H&L) | Split-half cos |
|---|---:|---:|---:|---:|---:|
| `1p` | 0 | 1.000 | 1.000 | 0.750 | 0.624 |
| `3p` | 9 | 1.000 | 1.000 | 0.500 | 0.828 |
| `lex` | 0 | 1.000 | 1.000 | 1.000 | 0.886 |
| `self` | 0 | 1.000 | 1.000 | 0.600 | 0.782 |

## E11 Family (b) Late-Layer Interaction (Referent × Probe)
- Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)`: **0.036** (95% CI [0.006, 0.063], Cohen's *d* = 0.45)

## H11d Causal Ablation & Steering (Layers 14–27)
| Condition | P(Mitigate) | 95% CI | Logit Gap | 95% CI | Neutral PPL |
|---|---:|---|---:|---|---:|
| `none` | 0.587 | [0.419, 0.732] | +4.850 | [+1.587, +7.717] | 141.02 |
| `ablate_1p_orth` | 0.661 | [0.512, 0.802] | +6.342 | [+3.064, +9.127] | 186.16 |
| `ablate_lex` | 0.554 | [0.379, 0.704] | +4.567 | [+1.174, +7.554] | 152.65 |
| `ablate_random` | 0.594 | [0.420, 0.746] | +5.188 | [+1.556, +8.379] | 158.49 |
| `steer_1p_neg` | 0.864 | [0.787, 0.927] | +6.258 | [+3.928, +8.382] | 148.03 |
| `steer_1p_pos` | 0.443 | [0.247, 0.608] | +1.725 | [-1.242, +4.376] | 117.36 |