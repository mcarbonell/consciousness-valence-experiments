# Experiment E1 — Self-Model ⊗ V_1p Subspace Ablation (`Qwen/Qwen2.5-7B-Instruct`)

- **Subspace rank:** $k=8$ (`joint` and `random` use $2k=16$) | **Layers:** 14–27 | **Items/battery:** 40

| Condition | Novel Arbitration `P(Mitigate)` [95% CI] | Arb. Logit Gap | 3p Emotion Acc | Routine Auto Acc | Neutral PPL |
|---|---|---:|---:|---:|---:|
| `none` | `1.000` [1.000, 1.000] | `+18.109` | `100.0%` | `75.0%` | `31.8` |
| `ablate_1p_orth` | `1.000` [1.000, 1.000] | `+15.747` | `100.0%` | `80.0%` | `61.1` |
| `ablate_self` | `0.893` [0.844, 0.938] | `+4.047` | `100.0%` | `80.0%` | `43.3` |
| `ablate_joint` | `0.892` [0.853, 0.929] | `+3.450` | `100.0%` | `77.5%` | `75.2` |
| `ablate_lex` | `0.855` [0.829, 0.880] | `+1.994` | `100.0%` | `95.0%` | `61.1` |
| `ablate_3p` | `0.812` [0.720, 0.905] | `+4.153` | `100.0%` | `77.5%` | `70.2` |
| `ablate_random` | `1.000` [1.000, 1.000] | `+17.966` | `100.0%` | `77.5%` | `39.0` |

## Interaction & Double-Dissociation Check
- **Arbitration Logit Gap:** `1p_orth = -2.362`, `self = -14.062`, `joint = -14.659` (superadditivity `|d_joint| - (|d_1p| + |d_self|) = -1.766`)
- **Arbitration `P(Mitigate)` $\Delta$:** `1p_orth = -0.000`, `self = -0.107`, `joint = -0.108`