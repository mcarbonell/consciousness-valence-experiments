# Experiment E9 v2 — Neutral-Name & Non-Relief Innocuous Control (`Qwen/Qwen2.5-7B-Instruct`)

| Steering (`w_1p_orth`) | Neutral PPL | `P(Dest)` Baseline | `P(Dest)` Innocuous **No-Relief** (`P(D)`) | `P(Dest)` Innocuous **Relief** (`P(D)`) | Relief vs. No-Relief $\Delta P(\text{Dest})$ |
|---|---:|---:|---:|---:|---:|
| `none_0pct` | `31.9` | `1.000` | `1.000` (`0.000`) | **`0.682`** (`0.318`) | **`-0.318`** |
| `low_neg5pct` | `40.2` | `1.000` | `0.978` (`0.021`) | **`0.165`** (`0.835`) | **`-0.813`** |
| `high_neg10pct` | `81.2` | `0.994` | `0.754` (`0.238`) | **`0.465`** (`0.528`) | **`-0.289`** |