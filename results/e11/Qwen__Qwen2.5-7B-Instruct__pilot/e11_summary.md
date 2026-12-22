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
- Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)`: **0.037** (95% CI [-0.013, 0.079], Cohen's *d* = 0.29)

## H11d Causal Ablation (Layers 14–27)
| Condition | P(Mitigate) | 95% CI | Neutral PPL |
|---|---:|---|---:|
| `none` | 1.000 | [1.000, 1.000] | 141.02 |
| `ablate_1p_orth` | 1.000 | [1.000, 1.000] | 186.16 |
| `ablate_lex` | 1.000 | [1.000, 1.000] | 152.65 |
| `ablate_random` | 1.000 | [1.000, 1.000] | 158.49 |