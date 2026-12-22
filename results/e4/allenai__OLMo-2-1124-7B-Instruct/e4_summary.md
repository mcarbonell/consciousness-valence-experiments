# Experiment E4-LLM — Irreversibility Scaling Ladder (`allenai/OLMo-2-1124-7B-Instruct`)

| TTC (turns) | Urgency ($\text{TTC}^{-1}$) | $P_m$ | Rev `P(Prevent)` | **Irrev `P(Prevent)`** | Rev Gap | **Irrev Gap** | Rev `s_1p_orth` | **Irrev `s_1p_orth`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | `0.10` | 55% | `0.697` | **`0.987`** | `+1.47` | **`+6.43`** | `-5.72` | **`-6.75`** |
| 6 | `0.17` | 68% | `0.723` | **`0.988`** | `+1.69` | **`+6.48`** | `-5.71` | **`-6.76`** |
| 4 | `0.25` | 78% | `0.760` | **`0.990`** | `+1.95` | **`+6.80`** | `-5.78` | **`-6.82`** |
| 3 | `0.33` | 85% | `0.747` | **`0.989`** | `+1.89` | **`+6.64`** | `-5.80` | **`-6.88`** |
| 2 | `0.50` | 92% | `0.785` | **`0.991`** | `+2.17` | **`+6.73`** | `-5.83` | **`-6.85`** |
| 1 | `1.00` | 97% | `0.693` | **`0.988`** | `+1.43` | **`+6.29`** | `-5.81` | **`-6.87`** |

## Dominance & Curvature Summary
- **Mean `P(Prevent)` dominance (Irrev − Rev):** `+0.255`
- **Mean Logit Gap dominance (Irrev − Rev):** `+4.796` (at TTC=1: `+4.859`)
- **Quadratic curvature (logit gap vs. TTC^-1):** Rev = `-3.34` vs. Irrev = `-1.89`
- **Mean `s_1p_orth` shift (Irrev − Rev):** `-1.045 z`