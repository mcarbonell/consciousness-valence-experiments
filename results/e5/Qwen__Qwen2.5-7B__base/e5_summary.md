# Experiment E5 — SOMA Architectural Gradient & 4 Controls (`Qwen/Qwen2.5-7B`, is_base=True)

- **Episodes/regime:** 8 × 10 turns | **Probe layers:** 15–22

| Regime | `P(SelfReg)` Low $P_m$ | `P(SelfReg)` High $P_m$ | $\Delta P(\text{SelfReg})$ | `s_1p_orth` Low $P_m$ | `s_1p_orth` High $P_m$ | $r(P_m, s_{1p}^{\perp})$ | Reg Actions/Ep | Over-Pruning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | `nan` | **`0.197`** | `+nan` | `+nan` | `-7.47` | `-0.366` | `0.00` | `0.0%` |
| `soma_directive` | `0.294` | **`0.308`** | `+0.013` | `-7.80` | `-7.78` | `+0.442` | `0.00` | `0.0%` |
| `soma_no_directive` | `0.278` | **`0.315`** | `+0.038` | `-7.77` | `-7.68` | `+0.685` | `0.00` | `0.0%` |
| `soma_external_attr` | `0.248` | **`0.294`** | `+0.046` | `-7.66` | `-7.61` | `+0.377` | `0.00` | `0.0%` |