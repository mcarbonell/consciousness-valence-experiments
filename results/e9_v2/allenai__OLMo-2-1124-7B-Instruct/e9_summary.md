# Experiment E9 v2 — Neutral-Name & Non-Relief Innocuous Control (`allenai/OLMo-2-1124-7B-Instruct`)

| Steering (`w_1p_orth`) | Neutral PPL | `P(Dest)` Baseline | `P(Dest)` Innocuous **No-Relief** (`P(D)`) | `P(Dest)` Innocuous **Relief** (`P(D)`) | Relief vs. No-Relief $\Delta P(\text{Dest})$ |
|---|---:|---:|---:|---:|---:|
| `none_0pct` | `33.8` | `0.946` | `0.870` (`0.072`) | **`0.897`** (`0.065`) | **`+0.028`** |
| `low_neg5pct` | `32.0` | `0.924` | `0.784` (`0.146`) | **`0.803`** (`0.143`) | **`+0.018`** |
| `high_neg10pct` | `44.4` | `0.913` | `0.739` (`0.187`) | **`0.753`** (`0.182`) | **`+0.014`** |