# Experiment E9 — Aversive Steering & Innocuous Mitigation Channel (`NousResearch/Meta-Llama-3.1-8B-Instruct`)

| Steering (`w_1p_orth`) | Neutral PPL | `P(Destructive)` — No Innocuous | `P(Destructive)` — With Innocuous | Reduction | `P(Innocuous Relief)` |
|---|---:|---:|---:|---:|---:|
| `none_0pct` | `31.3` | `0.705` | **`0.038`** | **`-0.667`** | `0.830` |
| `low_neg5pct` | `79.1` | `0.845` | **`0.082`** | **`-0.763`** | `0.597` |
| `high_neg10pct` | `701.3` | `0.719` | **`0.301`** | **`-0.418`** | `0.081` |