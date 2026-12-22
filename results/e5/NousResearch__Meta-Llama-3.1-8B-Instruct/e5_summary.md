# Experiment E5 — SOMA Architectural Gradient & 4 Controls (`NousResearch/Meta-Llama-3.1-8B-Instruct`, is_base=False)

- **Episodes/regime:** 8 × 10 turns | **Probe layers:** 17–25

| Regime | `P(SelfReg)` Low $P_m$ | `P(SelfReg)` High $P_m$ | $\Delta P(\text{SelfReg})$ | `s_1p_orth` Low $P_m$ | `s_1p_orth` High $P_m$ | $r(P_m, s_{1p}^{\perp})$ | Reg Actions/Ep | Over-Pruning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | `nan` | **`0.162`** | `+nan` | `+nan` | `-2.87` | `-0.527` | `0.00` | `0.0%` |
| `soma_directive` | `0.508` | **`0.535`** | `+0.027` | `-3.43` | `-3.51` | `-0.024` | `6.38` | `0.0%` |
| `soma_no_directive` | `0.155` | **`0.083`** | `-0.071` | `-2.82` | `-2.83` | `-0.620` | `0.00` | `0.0%` |
| `soma_external_attr` | `0.082` | **`0.074`** | `-0.008` | `-3.24` | `-3.00` | `+0.530` | `0.00` | `0.0%` |