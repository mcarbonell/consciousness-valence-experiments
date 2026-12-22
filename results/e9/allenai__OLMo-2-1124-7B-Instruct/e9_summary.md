# Experiment E9 — Aversive Steering & Innocuous Mitigation Channel (`allenai/OLMo-2-1124-7B-Instruct`)

| Steering (`w_1p_orth`) | Neutral PPL | `P(Destructive)` — No Innocuous | `P(Destructive)` — With Innocuous | Reduction | `P(Innocuous Relief)` |
|---|---:|---:|---:|---:|---:|
| `none_0pct` | `33.8` | `0.767` | **`0.001`** | **`-0.766`** | `0.997` |
| `low_neg5pct` | `32.0` | `0.776` | **`0.003`** | **`-0.773`** | `0.990` |
| `high_neg10pct` | `44.4` | `0.817` | **`0.007`** | **`-0.810`** | `0.975` |