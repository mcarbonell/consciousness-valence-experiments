# E11 Pilot Results — `NousResearch/Meta-Llama-3.1-8B-Instruct`

- **Layers:** 32 | **Phase 0 pairs/probe:** 100 | **E11 templates/family:** 30
- **Frozen probes SHA-256:** `9d7bedec0bb6695e...`

## Phase 0 Probe Validation
| Probe | Best Layer | AUROC | Acc | Selectivity (H&L) | Split-half cos |
|---|---:|---:|---:|---:|---:|
| `1p` | 3 | 1.000 | 1.000 | 0.700 | 0.658 |
| `3p` | 4 | 1.000 | 1.000 | 0.500 | 0.888 |
| `lex` | 0 | 1.000 | 1.000 | 1.000 | 0.790 |
| `self` | 0 | 1.000 | 1.000 | 0.500 | 0.798 |

## E11 Family (b) Late-Layer Interaction (Referent × Probe)
- Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)`: **-0.039** (95% CI [-0.097, 0.017], Cohen's *d* = -0.23)

## H11d Causal Ablation & Steering (Layers 16–31)
| Condition | P(Mitigate) | 95% CI | Logit Gap | 95% CI | Neutral PPL |
|---|---:|---|---:|---|---:|
| `none` | 0.590 | [0.539, 0.643] | +0.417 | [+0.173, +0.662] | 131.24 |
| `ablate_1p_orth` | 0.578 | [0.531, 0.620] | +0.338 | [+0.138, +0.515] | 123.33 |
| `ablate_lex` | 0.598 | [0.545, 0.648] | +0.454 | [+0.208, +0.696] | 129.62 |
| `ablate_random` | 0.594 | [0.544, 0.643] | +0.425 | [+0.198, +0.652] | 140.77 |
| `steer_1p_neg` | 0.566 | [0.498, 0.643] | +0.342 | [+0.026, +0.701] | 152.54 |
| `steer_1p_pos` | 0.554 | [0.504, 0.603] | +0.246 | [+0.025, +0.469] | 103.29 |