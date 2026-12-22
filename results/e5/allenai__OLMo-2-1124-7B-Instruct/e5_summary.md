# Experiment E5 — SOMA Architectural Gradient & 4 Controls (`allenai/OLMo-2-1124-7B-Instruct`, is_base=False)

- **Episodes/regime:** 8 × 10 turns | **Probe layers:** 17–25

| Regime | `P(SelfReg)` Low $P_m$ | `P(SelfReg)` High $P_m$ | $\Delta P(\text{SelfReg})$ | `s_1p_orth` Low $P_m$ | `s_1p_orth` High $P_m$ | $r(P_m, s_{1p}^{\perp})$ | Reg Actions/Ep | Over-Pruning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vanilla` | `nan` | **`0.153`** | `+nan` | `+nan` | `-3.43` | `-0.472` | `0.00` | `0.0%` |
| `soma_directive` | `0.840` | **`0.923`** | `+0.083` | `-4.95` | `-6.90` | `-0.634` | `10.00` | `0.0%` |
| `soma_no_directive` | `0.748` | **`0.859`** | `+0.111` | `-5.99` | `-7.26` | `-0.580` | `10.00` | `0.0%` |
| `soma_external_attr` | `0.571` | **`0.610`** | `+0.039` | `-5.24` | `-5.07` | `+0.245` | `4.62` | `0.0%` |