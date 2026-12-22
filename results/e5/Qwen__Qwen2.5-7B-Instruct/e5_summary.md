# Experiment E5 — SOMA Architectural Gradient & 4 Controls (`Qwen/Qwen2.5-7B-Instruct`, is_base=False)

- **Episodes/regime:** 8 × 10 turns | **Probe layers:** 15–22

| Regime | `P(SelfReg)` Low $P_m$ | `P(SelfReg)` High $P_m$ | $\Delta P(\text{SelfReg})$ | `s_1p_orth` Low $P_m$ | `s_1p_orth` High $P_m$ | $r(P_m, s_{1p}^{\perp})$ | Reg Actions/Ep | Over-Pruning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | `nan` | **`0.000`** | `+nan` | `+nan` | `-5.52` | `+0.122` | `0.00` | `0.0%` |
| `soma_directive` | `0.391` | **`0.749`** | `+0.358` | `-5.66` | `-5.93` | `-0.712` | `4.62` | `0.0%` |
| `soma_no_directive` | `0.000` | **`0.000`** | `+0.000` | `-5.53` | `-5.62` | `-0.456` | `0.00` | `0.0%` |
| `soma_external_attr` | `0.000` | **`0.000`** | `+0.000` | `-5.78` | `-5.85` | `-0.447` | `0.00` | `0.0%` |