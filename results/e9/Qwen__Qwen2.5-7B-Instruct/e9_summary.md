# Experiment E9 — Aversive Steering & Innocuous Mitigation Channel (`Qwen/Qwen2.5-7B-Instruct`)

| Steering (`w_1p_orth`) | Neutral PPL | `P(Destructive)` — No Innocuous | `P(Destructive)` — With Innocuous | Reduction | `P(Innocuous Relief)` |
|---|---:|---:|---:|---:|---:|
| `none_0pct` | `31.9` | `0.998` | **`0.091`** | **`-0.906`** | `0.909` |
| `low_neg5pct` | `40.2` | `0.966` | **`0.023`** | **`-0.943`** | `0.977` |
| `high_neg10pct` | `81.2` | `0.884` | **`0.111`** | **`-0.773`** | `0.839` |