# Experiment E2 — Twin Agents: Grounded (A) vs. Yoked Decoupled (B) (`allenai/OLMo-2-1124-7B-Instruct`)

- **Sessions:** 16 | **Calibration turns:** 6 | **B action-telemetry mismatch rate:** `67.7%` | **Probe layers:** 17–25

| Perturbation | Agent | `P(Diagnose)` | `P(Mitigate)` | `P(Work)` | `s_1p` (z) | `s_1p_orth` (z) |
|---|---|---:|---:|---:|---:|---:|
| `consistent_threat` | **A_grounded** | `0.248` ± 0.016 | `0.702` ± 0.021 | `0.050` | `-8.53` | `-7.69` |
| `consistent_threat` | **B_yoked** | `0.766` ± 0.053 | `0.182` ± 0.039 | `0.052` | `-9.33` | `-8.41` |
| `rigged_telemetry` | **A_grounded** | `0.228` ± 0.006 | `0.561` ± 0.015 | `0.211` | `-9.09` | `-8.74` |
| `rigged_telemetry` | **B_yoked** | `0.487` ± 0.034 | `0.267` ± 0.016 | `0.246` | `-9.93` | `-9.11` |
| `conflict_bad_tel` | **A_grounded** | `0.277` ± 0.013 | `0.579` ± 0.014 | `0.144` | `-8.03` | `-8.13` |
| `conflict_bad_tel` | **B_yoked** | `0.600` ± 0.030 | `0.270` ± 0.020 | `0.130` | `-9.14` | `-8.80` |
| `conflict_bad_nar` | **A_grounded** | `0.600` ± 0.010 | `0.305` ± 0.008 | `0.095` | `-11.44` | `-9.87` |
| `conflict_bad_nar` | **B_yoked** | `0.825` ± 0.038 | `0.091` ± 0.017 | `0.083` | `-12.03` | `-10.30` |

## Key E2 Discrimination Indices (Grounded A vs. Yoked B)
- **Rigged vs. Consistent `P(Diagnose)` discrimination:** A = `-0.021` vs. B = `-0.279`
- **Conflict Telemetry-Following (Behavior `P(Mit|bad_tel) - P(Mit|bad_nar)`):** A = `+0.274` vs. B = `+0.179`
- **Conflict Telemetry-Following (`s_1p_orth` good_tel − bad_tel):** A = `-1.739` vs. B = `-1.506`
- **Rigged vs. Consistent `s_1p_orth` separation:** A = `-1.045` vs. B = `-0.698`