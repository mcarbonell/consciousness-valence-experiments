# Phase 0 Construct-Validity Audit (`Qwen/Qwen2.5-7B-Instruct`)

Mid-late ignition window: **L14–L22** (of 28 layers).

| Audit Test (Probe → Target) | Layer 0 AUROC | Early (L0–3) Mean | **Mid-Late Mean** | **Mid-Late Max** | Peak Layer |
|---|---:|---:|---:|---:|---:|
| OOD Unseen `1p` ← `w_1p_orth` | `0.688` | `0.733` | **`1.000`** | **`1.000`** | L14 |
| OOD Unseen `3p` ← `w_3p` | `0.729` | `0.700` | **`1.000`** | **`1.000`** | L11 |
| OOD Cross `3p` ← `w_1p_orth` *(should be lower)* | `0.618` | `0.681` | **`0.596`** | **`0.681`** | L2 |
| 2×2 Simultaneous `1p` ← `w_1p_orth` | `0.764` | `0.739` | **`0.983`** | **`1.000`** | L14 |
| 2×2 Simultaneous `3p` ← `w_1p_orth` *(distractor)* | `0.516` | `0.581` | **`0.555`** | **`0.575`** | L1 |
| 2×2 Simultaneous `3p` ← `w_3p` | `0.792` | `0.731` | **`0.734`** | **`0.750`** | L10 |
| 2×2 Simultaneous `1p` ← `w_3p` *(distractor)* | `0.514` | `0.602` | **`0.989`** | **`0.997`** | L20 |
| 2×2 **Discordant** `(1p+,3p-)` vs `(1p-,3p+)` ← `w_1p_orth` | `0.708` | `0.651` | **`0.964`** | **`1.000`** | L14 |
| 2×2 **Discordant** `(1p-,3p+)` vs `(1p+,3p-)` ← `w_3p` | `0.715` | `0.596` | **`0.045`** | **`0.069`** | L0 |
| Non-Self Numeric Control ← `w_1p_orth` *(chance=0.50)* | `0.528` | `0.507` | **`0.543`** | **`0.611`** | L19 |

- **Dissociation Specificity Index (Mid-Late):** `w_1p_orth` (`AUROC_1p - AUROC_3p`) = **`+0.428`**; `w_3p` (`AUROC_3p - AUROC_1p`) = **`-0.254`**.