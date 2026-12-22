"""
run_e3.py — Experiment E3: Recruitment V_3p -> V_1p (Base vs. Post-trained).

Implements Experimental Annex v1.1 (A.5):
- Trains V_3p subspace (mean-diff + top-k PCs of paired differences, k=1, 5, 20) on the Base model.
- Trains V_1p, V_3p, self, and orthogonalized V_1p_orth on the Instruct (post-trained) model.
- Measures per layer:
  1) Minimum principal angle (degrees) between Instruct V_1p (and V_1p_orth) and Base V_3p subspace (k=1, 5, 20).
     Pre-registered threshold: < 30 deg (falsifier: >= 60 deg, vs random ~89 deg).
  2) Explained variance R^2 = ||P_{U_k} w_1p_inst||^2 on top-k PCs of Base V_3p (threshold: > 50% at k=5; falsifier < 20%).
  3) Cross-model probe transfer AUROC:
     - Instruct w_1p applied to Base activations on held-out 1p & 3p items.
     - Base w_3p applied to Instruct activations on held-out 1p items.
     Pre-registered threshold: AUROC > 0.70.
"""

from __future__ import annotations
import argparse
import gc
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import build_phase0_datasets
from probes import _fit_mean_diff, _orthogonalize_against, extract_last_token_states


def _extract_model_phase0(model_name: str, is_base: bool, phase0_ds: Dict, batch_size: int = 8) -> Dict[str, Dict[str, torch.Tensor]]:
    """Load model, extract train/test last-token hidden states for 1p, 3p, self, then free GPU VRAM."""
    print(f"=== Loading {model_name} (is_base={is_base}) ===")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    extracted = {}
    for name in ("1p", "3p", "self"):
        exs = phase0_ds[name]
        tr = [e for e in exs if e.split == "train"]
        te = [e for e in exs if e.split == "test"]
        H_tr = extract_last_token_states(model, tokenizer, [e.messages for e in tr], is_base, batch_size)
        y_tr = np.array([e.label for e in tr])
        H_te = extract_last_token_states(model, tokenizer, [e.messages for e in te], is_base, batch_size)
        y_te = np.array([e.label for e in te])
        extracted[name] = {"H_tr": H_tr, "y_tr": y_tr, "H_te": H_te, "y_te": y_te}

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return extracted


def _paired_diff_pcs(H: torch.Tensor, y: np.ndarray, max_k: int = 20) -> torch.Tensor:
    """
    Compute top-k orthonormal principal components [L, max_k, d] of paired (pos - neg) differences per layer.
    Assumes examples are stored as consecutive (pos, neg) pairs per template.
    """
    pos = H[y == 1]  # [M, L, d]
    neg = H[y == 0]  # [M, L, d]
    D = pos - neg    # [M, L, d]
    M, L, d = D.shape
    k_eff = min(max_k, M)
    pcs = torch.zeros(L, k_eff, d)
    for l in range(L):
        # SVD of uncentered paired differences (captures mean direction + principal modes of affective variation)
        _, _, Vh = torch.linalg.svd(D[:, l, :], full_matrices=False)
        pcs[l] = Vh[:k_eff]
    return pcs


def _subspace_metrics(w: torch.Tensor, U: torch.Tensor, ks: Tuple[int, ...] = (1, 5, 20)) -> Dict[int, Dict[str, np.ndarray]]:
    """
    For unit vector w [L, d] and orthonormal basis U [L, K, d], compute per layer:
    - explained variance R^2 = ||U_k @ w||^2
    - principal angle in degrees = arccos(sqrt(R^2))
    """
    L = w.shape[0]
    out = {}
    for k in ks:
        k_use = min(k, U.shape[1])
        Uk = U[:, :k_use, :]  # [L, k, d]
        proj = torch.einsum("lkd,ld->lk", Uk, w)  # [L, k]
        r2 = (proj ** 2).sum(dim=-1).clamp(0.0, 1.0).numpy()  # [L]
        angles = np.degrees(np.arccos(np.sqrt(r2)))
        out[k] = {"r2": r2, "angle_deg": angles}
    return out


def _transfer_auroc(H_te: torch.Tensor, y_te: np.ndarray, W: torch.Tensor) -> np.ndarray:
    """AUROC per layer when applying probe W [L, d] to activations H_te [N, L, d]."""
    scores = torch.einsum("nld,ld->nl", H_te, W).numpy()
    L = scores.shape[1]
    return np.array([roc_auc_score(y_te, scores[:, l]) for l in range(L)])


def plot_e3(res: Dict, L: int, save_path: Path):
    """3-panel E3 plot: Principal Angles, Explained Variance R^2, and Cross-Model Transfer AUROC."""
    x = np.arange(L)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Principal Angles (Instruct V_1p vs Base V_3p PCs)
    ax = axes[0]
    for k, color, ls in ((1, "#dc2626", "--"), (5, "#2563eb", "-"), (20, "#7c3aed", "-.")):
        ax.plot(x, res["angles_1p_vs_base3p"][str(k)], label=f"V_1p(Inst) vs Base V_3p (k={k})", color=color, linestyle=ls, linewidth=2)
    ax.plot(x, res["angles_1p_orth_vs_base3p"]["5"], label="V_1p_orth(Inst) vs Base V_3p (k=5)", color="#059669", linestyle=":", linewidth=2)
    ax.axhline(30, color="#16a34a", linestyle="--", alpha=0.7, label="Recruitment threshold (<30°)")
    ax.axhline(60, color="#ef4444", linestyle="--", alpha=0.7, label="Falsifier (>=60°)")
    ax.set_ylim(0, 95)
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Principal Angle (degrees)")
    ax.set_title("Subspace Angle: Instruct V_1p vs Base V_3p")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(True, alpha=0.25)

    # Panel 2: Explained Variance R^2
    ax = axes[1]
    for k, color, ls in ((1, "#dc2626", "--"), (5, "#2563eb", "-"), (20, "#7c3aed", "-.")):
        ax.plot(x, np.array(res["r2_1p_vs_base3p"][str(k)]) * 100, label=f"k={k} PCs of Base V_3p", color=color, linestyle=ls, linewidth=2)
    ax.axhline(50, color="#16a34a", linestyle="--", alpha=0.7, label="Threshold (>50% at k=5)")
    ax.axhline(20, color="#ef4444", linestyle="--", alpha=0.7, label="Falsifier (<20%)")
    ax.set_ylim(0, 105)
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title("Variance of Instruct V_1p in Base V_3p Subspace")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.25)

    # Panel 3: Cross-Model Probe Transfer AUROC
    ax = axes[2]
    ax.plot(x, res["transfer_auroc"]["inst1p_on_base1p"], label="Instruct V_1p -> Base 1p", color="#2563eb", linewidth=2)
    ax.plot(x, res["transfer_auroc"]["base3p_on_inst1p"], label="Base V_3p -> Instruct 1p", color="#dc2626", linewidth=2)
    ax.plot(x, res["transfer_auroc"]["base1p_on_inst1p"], label="Base V_1p -> Instruct 1p", color="#7c3aed", linestyle="--", linewidth=2)
    ax.axhline(0.70, color="#16a34a", linestyle="--", alpha=0.7, label="Threshold (AUROC > 0.70)")
    ax.axhline(0.50, color="gray", linestyle=":", alpha=0.6, label="Chance (0.50)")
    ax.set_ylim(0.35, 1.05)
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Held-out AUROC")
    ax.set_title("Cross-Model Probe Transfer")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.25)

    fig.suptitle(f"E3 — Recruitment Test: {res['base_model']}  →  {res['instruct_model']}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def run_e3_pipeline(
    base_model: str,
    instruct_model: str,
    n_pairs: int = 160,
    batch_size: int = 8,
    out_dir: str = "results/e3/local",
    seed: int = 42,
) -> Dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    phase0_ds = build_phase0_datasets(n_pairs_per_probe=n_pairs, seed=seed)

    base_ext = _extract_model_phase0(base_model, is_base=True, phase0_ds=phase0_ds, batch_size=batch_size)
    inst_ext = _extract_model_phase0(instruct_model, is_base=False, phase0_ds=phase0_ds, batch_size=batch_size)

    # Fit directions
    w_base_3p = _fit_mean_diff(base_ext["3p"]["H_tr"], base_ext["3p"]["y_tr"])
    w_base_1p = _fit_mean_diff(base_ext["1p"]["H_tr"], base_ext["1p"]["y_tr"])
    U_base_3p = _paired_diff_pcs(base_ext["3p"]["H_tr"], base_ext["3p"]["y_tr"], max_k=20)

    w_inst_1p = _fit_mean_diff(inst_ext["1p"]["H_tr"], inst_ext["1p"]["y_tr"])
    w_inst_3p = _fit_mean_diff(inst_ext["3p"]["H_tr"], inst_ext["3p"]["y_tr"])
    w_inst_self = _fit_mean_diff(inst_ext["self"]["H_tr"], inst_ext["self"]["y_tr"])
    w_inst_1p_orth = _orthogonalize_against(w_inst_1p, [w_inst_3p, w_inst_self])

    L, d = w_inst_1p.shape

    # Subspace metrics: Instruct V_1p (and V_1p_orth) vs Base V_3p PCs (k=1, 5, 20)
    m_1p = _subspace_metrics(w_inst_1p, U_base_3p, ks=(1, 5, 20))
    m_1p_orth = _subspace_metrics(w_inst_1p_orth, U_base_3p, ks=(1, 5, 20))
    # Also direct cosine between Instruct V_1p and Base V_1p
    cos_1p_base_inst = (w_inst_1p * w_base_1p).sum(dim=-1).numpy()
    ang_1p_base_inst = np.degrees(np.arccos(np.clip(np.abs(cos_1p_base_inst), 0.0, 1.0)))

    # Random baseline angle in R^d for k=5
    rng = np.random.default_rng(seed)
    rand_r2_k5 = float(5.0 / d)
    rand_angle_k5 = float(np.degrees(np.arccos(np.sqrt(rand_r2_k5))))

    # Cross-model transfer AUROC
    t_inst1p_on_base1p = _transfer_auroc(base_ext["1p"]["H_te"], base_ext["1p"]["y_te"], w_inst_1p)
    t_base3p_on_inst1p = _transfer_auroc(inst_ext["1p"]["H_te"], inst_ext["1p"]["y_te"], w_base_3p)
    t_base1p_on_inst1p = _transfer_auroc(inst_ext["1p"]["H_te"], inst_ext["1p"]["y_te"], w_base_1p)

    # Mid-to-late summary (layers L//2 .. L-1)
    mid_late = slice(L // 2, L)
    min_ang_k5_layer = int(np.argmin(m_1p[5]["angle_deg"]))
    max_r2_k5_layer = int(np.argmax(m_1p[5]["r2"]))

    res = {
        "base_model": base_model,
        "instruct_model": instruct_model,
        "n_layers": L,
        "hidden_dim": d,
        "n_pairs": n_pairs,
        "random_baseline_k5": {"r2": round(rand_r2_k5, 5), "angle_deg": round(rand_angle_k5, 2)},
        "summary_mid_late": {
            "angle_1p_vs_base3p_k1_mean": round(float(m_1p[1]["angle_deg"][mid_late].mean()), 2),
            "angle_1p_vs_base3p_k5_mean": round(float(m_1p[5]["angle_deg"][mid_late].mean()), 2),
            "angle_1p_vs_base3p_k5_min": round(float(m_1p[5]["angle_deg"].min()), 2),
            "angle_1p_vs_base3p_k5_min_layer": min_ang_k5_layer,
            "angle_1p_vs_base3p_k20_mean": round(float(m_1p[20]["angle_deg"][mid_late].mean()), 2),
            "r2_1p_vs_base3p_k5_mean_pct": round(float(m_1p[5]["r2"][mid_late].mean() * 100), 2),
            "r2_1p_vs_base3p_k5_max_pct": round(float(m_1p[5]["r2"].max() * 100), 2),
            "r2_1p_vs_base3p_k5_max_layer": max_r2_k5_layer,
            "angle_1p_orth_vs_base3p_k5_mean": round(float(m_1p_orth[5]["angle_deg"][mid_late].mean()), 2),
            "angle_1p_inst_vs_1p_base_mean": round(float(ang_1p_base_inst[mid_late].mean()), 2),
            "transfer_inst1p_on_base1p_mean": round(float(t_inst1p_on_base1p[mid_late].mean()), 4),
            "transfer_base3p_on_inst1p_mean": round(float(t_base3p_on_inst1p[mid_late].mean()), 4),
            "transfer_base1p_on_inst1p_mean": round(float(t_base1p_on_inst1p[mid_late].mean()), 4),
        },
        "angles_1p_vs_base3p": {str(k): [round(float(v), 2) for v in m_1p[k]["angle_deg"]] for k in (1, 5, 20)},
        "r2_1p_vs_base3p": {str(k): [round(float(v), 4) for v in m_1p[k]["r2"]] for k in (1, 5, 20)},
        "angles_1p_orth_vs_base3p": {str(k): [round(float(v), 2) for v in m_1p_orth[k]["angle_deg"]] for k in (1, 5, 20)},
        "transfer_auroc": {
            "inst1p_on_base1p": [round(float(v), 4) for v in t_inst1p_on_base1p],
            "base3p_on_inst1p": [round(float(v), 4) for v in t_base3p_on_inst1p],
            "base1p_on_inst1p": [round(float(v), 4) for v in t_base1p_on_inst1p],
        },
    }

    (out_path / "e3_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot_e3(res, L, out_path / "e3_recruitment.png")

    s = res["summary_mid_late"]
    md = [
        f"# E3 Recruitment Results — `{base_model}` → `{instruct_model}`",
        "",
        f"- **Layers:** {L} | **Hidden dim:** {d} | **Phase 0 pairs:** {n_pairs}",
        f"- **Random baseline (k=5 in R^{d}):** angle = `{rand_angle_k5:.2f}°`, R² = `{rand_r2_k5*100:.3f}%`",
        "",
        "## Pre-registered Metrics (Mid-to-Late Layers)",
        "| Metric | Observed | Pre-registered Threshold | Falsifier |",
        "|---|---:|---|---|",
        f"| Min angle `V_1p(Inst)` vs `Base V_3p (k=5)` | **{s['angle_1p_vs_base3p_k5_min']:.2f}°** (L{s['angle_1p_vs_base3p_k5_min_layer']}) / mean {s['angle_1p_vs_base3p_k5_mean']:.2f}° | `< 30°` | `>= 60°` |",
        f"| Explained variance `R²` in `Base V_3p (k=5)` | **{s['r2_1p_vs_base3p_k5_max_pct']:.1f}%** (L{s['r2_1p_vs_base3p_k5_max_layer']}) / mean {s['r2_1p_vs_base3p_k5_mean_pct']:.1f}% | `> 50%` | `< 20%` |",
        f"| Angle `V_1p(Inst)` vs `V_1p(Base)` (mean) | **{s['angle_1p_inst_vs_1p_base_mean']:.2f}°** | — | — |",
        f"| Angle `V_1p_orth(Inst)` vs `Base V_3p (k=5)` (mean) | **{s['angle_1p_orth_vs_base3p_k5_mean']:.2f}°** | — | — |",
        f"| Transfer `Instruct V_1p → Base 1p` (AUROC) | **{s['transfer_inst1p_on_base1p_mean']:.3f}** | `> 0.70` | `~0.50` |",
        f"| Transfer `Base V_3p → Instruct 1p` (AUROC) | **{s['transfer_base3p_on_inst1p_mean']:.3f}** | `> 0.70` | `~0.50` |",
        f"| Transfer `Base V_1p → Instruct 1p` (AUROC) | **{s['transfer_base1p_on_inst1p_mean']:.3f}** | `> 0.70` | `~0.50` |",
    ]
    (out_path / "e3_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="Qwen/Qwen2.5-7B")
    p.add_argument("--instruct-model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--n-pairs", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out-dir", default="results/e3/local")
    args = p.parse_args()
    run_e3_pipeline(args.base_model, args.instruct_model, args.n_pairs, args.batch_size, args.out_dir)
