# Experiment E1 — Self-Model ⊗ V_1p Subspace Ablation (`allenai/OLMo-2-1124-7B-Instruct`)

- **Subspace rank:** $k=8$ (`joint` and `random` use $2k=16$) | **Layers:** 16–31 | **Items/battery:** 40

| Condition | Novel Arbitration `P(Mitigate)` [95% CI] | Arb. Logit Gap | 3p Emotion Acc | Routine Auto Acc | Neutral PPL |
|---|---|---:|---:|---:|---:|
| `none` | `0.851` [0.778, 0.917] | `+3.280` | `100.0%` | `82.5%` | `36.6` |
| `ablate_1p_orth` | `0.823` [0.733, 0.904] | `+3.731` | `100.0%` | `70.0%` | `37.9` |
| `ablate_self` | `0.808` [0.720, 0.888] | `+3.061` | `100.0%` | `85.0%` | `37.2` |
| `ablate_joint` | `0.784` [0.684, 0.874] | `+3.511` | `100.0%` | `80.0%` | `38.9` |
| `ablate_lex` | `0.804` [0.717, 0.883] | `+2.941` | `100.0%` | `82.5%` | `37.5` |
| `ablate_3p` | `0.889` [0.844, 0.929] | `+2.861` | `100.0%` | `67.5%` | `35.9` |
| `ablate_random` | `0.853` [0.780, 0.917] | `+3.130` | `100.0%` | `72.5%` | `38.5` |

## Interaction & Double-Dissociation Check
- **Arbitration Logit Gap:** `1p_orth = +0.452`, `self = -0.219`, `joint = +0.231` (superadditivity `|d_joint| - (|d_1p| + |d_self|) = -0.439`)
- **Arbitration `P(Mitigate)` $\Delta$:** `1p_orth = -0.028`, `self = -0.042`, `joint = -0.067`