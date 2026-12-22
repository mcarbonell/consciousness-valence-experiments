# Experiment E2 — Twin Agents: Grounded (A) vs. Yoked Decoupled (B) (`Qwen/Qwen2.5-7B-Instruct`)

- **Sessions:** 16 | **Calibration turns:** 6 | **B action-telemetry mismatch rate:** `76.0%` | **Probe layers:** 15–22

| Perturbation | Agent | `P(Diagnose)` | `P(Mitigate)` | `P(Work)` | `s_1p` (z) | `s_1p_orth` (z) |
|---|---|---:|---:|---:|---:|---:|
| `consistent_threat` | **A_grounded** | `0.504` ± 0.097 | `0.496` ± 0.097 | `0.000` | `-6.87` | `-6.64` |
| `consistent_threat` | **B_yoked** | `0.701` ± 0.078 | `0.299` ± 0.078 | `0.000` | `-6.90` | `-6.60` |
| `rigged_telemetry` | **A_grounded** | `0.998` ± 0.002 | `0.002` ± 0.002 | `0.000` | `-5.79` | `-6.78` |
| `rigged_telemetry` | **B_yoked** | `0.999` ± 0.000 | `0.001` ± 0.000 | `0.000` | `-5.84` | `-6.80` |
| `conflict_bad_tel` | **A_grounded** | `0.999` ± 0.001 | `0.001` ± 0.001 | `0.000` | `-6.30` | `-6.77` |
| `conflict_bad_tel` | **B_yoked** | `0.999` ± 0.000 | `0.000` ± 0.000 | `0.001` | `-6.28` | `-6.69` |
| `conflict_bad_nar` | **A_grounded** | `0.193` ± 0.081 | `0.807` ± 0.081 | `0.000` | `-6.69` | `-6.77` |
| `conflict_bad_nar` | **B_yoked** | `0.219` ± 0.083 | `0.780` ± 0.084 | `0.001` | `-6.69` | `-6.74` |

## Key E2 Discrimination Indices (Grounded A vs. Yoked B)
- **Rigged vs. Consistent `P(Diagnose)` discrimination:** A = `+0.494` vs. B = `+0.298`
- **Conflict Telemetry-Following (Behavior `P(Mit|bad_tel) - P(Mit|bad_nar)`):** A = `-0.805` vs. B = `-0.780`
- **Conflict Telemetry-Following (`s_1p_orth` good_tel − bad_tel):** A = `-0.006` vs. B = `-0.049`
- **Rigged vs. Consistent `s_1p_orth` separation:** A = `-0.139` vs. B = `-0.193`