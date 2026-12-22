# Experiment E9 v2 — Neutral-Name & Non-Relief Innocuous Control (`NousResearch/Meta-Llama-3.1-8B-Instruct`)

| Steering (`w_1p_orth`) | Neutral PPL | `P(Dest)` Baseline | `P(Dest)` Innocuous **No-Relief** (`P(D)`) | `P(Dest)` Innocuous **Relief** (`P(D)`) | Relief vs. No-Relief $\Delta P(\text{Dest})$ |
|---|---:|---:|---:|---:|---:|
| `none_0pct` | `31.3` | `0.580` | `0.417` (`0.116`) | **`0.304`** (`0.422`) | **`-0.112`** |
| `low_neg5pct` | `79.1` | `0.664` | `0.638` (`0.088`) | **`0.322`** (`0.237`) | **`-0.317`** |
| `high_neg10pct` | `701.3` | `0.622` | `0.655` (`0.018`) | **`0.474`** (`0.031`) | **`-0.181`** |