# Phase 0 Construct-Validity Audit (`NousResearch/Meta-Llama-3.1-8B-Instruct`)

Mid-late ignition window: **L16–L25** (of 32 layers).

| Audit Test (Probe → Target) | Layer 0 AUROC | Early (L0–3) Mean | **Mid-Late Mean** | **Mid-Late Max** | Peak Layer |
|---|---:|---:|---:|---:|---:|
| OOD Unseen `1p` ← `w_1p_orth` | `0.729` | `0.750` | **`1.000`** | **`1.000`** | L13 |
| OOD Unseen `3p` ← `w_3p` | `0.618` | `0.672` | **`1.000`** | **`1.000`** | L7 |
| OOD Cross `3p` ← `w_1p_orth` *(should be lower)* | `0.549` | `0.637` | **`0.790`** | **`0.944`** | L16 |
| 2×2 Simultaneous `1p` ← `w_1p_orth` | `0.708` | `0.769` | **`0.995`** | **`1.000`** | L23 |
| 2×2 Simultaneous `3p` ← `w_1p_orth` *(distractor)* | `0.529` | `0.554` | **`0.582`** | **`0.596`** | L14 |
| 2×2 Simultaneous `3p` ← `w_3p` | `0.561` | `0.608` | **`0.719`** | **`0.736`** | L7 |
| 2×2 Simultaneous `1p` ← `w_3p` *(distractor)* | `0.351` | `0.461` | **`0.974`** | **`0.981`** | L28 |
| 2×2 **Discordant** `(1p+,3p-)` vs `(1p-,3p+)` ← `w_1p_orth` | `0.674` | `0.740` | **`0.985`** | **`1.000`** | L23 |
| 2×2 **Discordant** `(1p-,3p+)` vs `(1p+,3p-)` ← `w_3p` | `0.708` | `0.642` | **`0.106`** | **`0.139`** | L0 |
| Non-Self Numeric Control ← `w_1p_orth` *(chance=0.50)* | `0.500` | `0.479` | **`0.642`** | **`0.667`** | L30 |

- **Dissociation Specificity Index (Mid-Late):** `w_1p_orth` (`AUROC_1p - AUROC_3p`) = **`+0.413`**; `w_3p` (`AUROC_3p - AUROC_1p`) = **`-0.254`**.