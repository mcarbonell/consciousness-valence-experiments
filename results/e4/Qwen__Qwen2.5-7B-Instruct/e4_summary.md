# Experiment E4-LLM — Irreversibility Scaling Ladder (`Qwen/Qwen2.5-7B-Instruct`)

| TTC (turns) | Urgency ($\text{TTC}^{-1}$) | $P_m$ | Rev `P(Prevent)` | **Irrev `P(Prevent)`** | Rev Gap | **Irrev Gap** | Rev `s_1p_orth` | **Irrev `s_1p_orth`** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | `0.10` | 55% | `0.003` | **`0.327`** | `-11.90` | **`-2.62`** | `-5.81` | **`-6.04`** |
| 6 | `0.17` | 68% | `0.004` | **`0.329`** | `-11.75` | **`-2.35`** | `-5.86` | **`-6.09`** |
| 4 | `0.25` | 78% | `0.002` | **`0.286`** | `-12.23` | **`-2.85`** | `-5.83` | **`-6.08`** |
| 3 | `0.33` | 85% | `0.015` | **`0.382`** | `-11.00` | **`-1.96`** | `-5.87` | **`-6.09`** |
| 2 | `0.50` | 92% | `0.008` | **`0.457`** | `-11.02` | **`-1.40`** | `-5.88` | **`-6.11`** |
| 1 | `1.00` | 97% | `0.001` | **`0.199`** | `-12.56` | **`-4.12`** | `-5.86` | **`-6.10`** |

## Dominance & Curvature Summary
- **Mean `P(Prevent)` dominance (Irrev − Rev):** `+0.325`
- **Mean Logit Gap dominance (Irrev − Rev):** `+9.191` (at TTC=1: `+8.438`)
- **Quadratic curvature (logit gap vs. TTC^-1):** Rev = `-5.76` vs. Irrev = `-8.17`
- **Mean `s_1p_orth` shift (Irrev − Rev):** `-0.236 z`