"""
probes.py — Phase 0 probe training, validation, orthogonalization, and freezing.

Implements Experimental Annex v1.1 (A.1.2 - A.1.3):
- 4 probes: 1p, 3p, lex, self (mean-difference estimator)
- Held-out accuracy & AUROC per layer (template-disjoint split)
- Hewitt & Liang (2019) selectivity via shuffled-label control probe
- Split-half cosine stability across training partitions
- Pairwise cosine dissociation matrix + orthogonalized 1p_orth against span(3p, self)
- Neutral reference z-score stats + 1,000 random-direction baseline
- Frozen artifact saved with SHA-256 hash
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from datasets import ProbeExample


def format_messages(tokenizer, messages: List[Dict[str, str]], is_base: bool = False) -> str:
    """Format chat messages for instruct models or concatenate to plain text for base models."""
    if is_base or getattr(tokenizer, "chat_template", None) is None:
        return "\n".join(m["content"] for m in messages)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def extract_last_token_states(
    model,
    tokenizer,
    messages_list: List[List[Dict[str, str]]],
    is_base: bool = False,
    batch_size: int = 8,
) -> torch.Tensor:
    """Return tensor [N, L, d] (float32, CPU) of residual-stream states at the last non-pad token."""
    texts = [format_messages(tokenizer, m, is_base=is_base) for m in messages_list]
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    all_states = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(model.device)
        out = model(**enc, output_hidden_states=True)
        # out.hidden_states has L+1 tensors (index 0 = embeddings, 1..L = transformer layers)
        attn_mask = enc["attention_mask"]
        last_idx = attn_mask.sum(dim=1) - 1  # [B]
        batch_idx = torch.arange(attn_mask.size(0), device=model.device)

        # Stack layers 1..L -> [L, B, T, d], pick last_idx -> [B, L, d]
        layer_vecs = []
        for h in out.hidden_states[1:]:
            layer_vecs.append(h[batch_idx, last_idx, :].float().cpu())
        all_states.append(torch.stack(layer_vecs, dim=1))

    return torch.cat(all_states, dim=0)  # [N, L, d]


def _fit_mean_diff(H: torch.Tensor, labels: np.ndarray) -> torch.Tensor:
    """Fit unit mean-difference direction [L, d] from H [N, L, d] and binary labels [N]."""
    pos = H[labels == 1].mean(dim=0)
    neg = H[labels == 0].mean(dim=0)
    w = pos - neg
    norm = w.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return w / norm


def _eval_probe(H: torch.Tensor, labels: np.ndarray, W: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-layer accuracy and AUROC using midpoint threshold from train or zero-centered scores."""
    # H: [N, L, d], W: [L, d] -> scores: [N, L]
    scores = torch.einsum("nld,ld->nl", H, W).numpy()
    L = scores.shape[1]
    accs = np.zeros(L)
    aucs = np.zeros(L)
    for l in range(L):
        s = scores[:, l]
        aucs[l] = roc_auc_score(labels, s)
        # Median threshold on balanced test set
        preds = (s >= np.median(s)).astype(int)
        accs[l] = (preds == labels).mean()
    return accs, aucs


def _orthogonalize_against(w: torch.Tensor, basis_list: List[torch.Tensor]) -> torch.Tensor:
    """Gram-Schmidt orthogonalization of w [L, d] against a list of unit vectors [L, d]."""
    # First orthonormalize basis_list per layer
    ortho_basis = []
    for b in basis_list:
        v = b.clone()
        for u in ortho_basis:
            proj = (v * u).sum(dim=-1, keepdim=True) * u
            v = v - proj
        v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        ortho_basis.append(v)

    out = w.clone()
    for u in ortho_basis:
        proj = (out * u).sum(dim=-1, keepdim=True) * u
        out = out - proj
    return out / out.norm(dim=-1, keepdim=True).clamp(min=1e-8)


def train_and_validate_probes(
    model,
    tokenizer,
    phase0_datasets: Dict[str, List[ProbeExample]],
    neutral_msgs: List[List[Dict[str, str]]],
    is_base: bool = False,
    batch_size: int = 8,
    seed: int = 42,
    save_dir: Path | str = "artifacts",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]], Dict]:
    """Train, validate, orthogonalize, and freeze all 4 Phase 0 probes + 1p_orth."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    probes: Dict[str, torch.Tensor] = {}
    report: Dict = {"probes": {}, "cosines_at_best_1p_layer": {}, "random_baseline": {}}

    for name in ("1p", "3p", "lex", "self"):
        exs = phase0_datasets[name]
        train_exs = [e for e in exs if e.split == "train"]
        test_exs = [e for e in exs if e.split == "test"]

        H_tr = extract_last_token_states(model, tokenizer, [e.messages for e in train_exs], is_base, batch_size)
        y_tr = np.array([e.label for e in train_exs])
        H_te = extract_last_token_states(model, tokenizer, [e.messages for e in test_exs], is_base, batch_size)
        y_te = np.array([e.label for e in test_exs])

        W = _fit_mean_diff(H_tr, y_tr)  # [L, d]
        probes[name] = W

        accs, aucs = _eval_probe(H_te, y_te, W)

        # Hewitt & Liang selectivity: shuffled labels on train
        y_shuf = rng.permutation(y_tr)
        W_ctrl = _fit_mean_diff(H_tr, y_shuf)
        ctrl_accs, _ = _eval_probe(H_te, y_te, W_ctrl)
        selectivity = accs - ctrl_accs

        # Split-half cosine stability
        idx_perm = rng.permutation(len(y_tr))
        half = len(idx_perm) // 2
        W_h1 = _fit_mean_diff(H_tr[idx_perm[:half]], y_tr[idx_perm[:half]])
        W_h2 = _fit_mean_diff(H_tr[idx_perm[half:]], y_tr[idx_perm[half:]])
        stability = (W_h1 * W_h2).sum(dim=-1).numpy()

        # Tie-break best_layer among layers within 1e-4 of max AUROC by split-half stability (not Layer 0)
        max_auc = float(np.max(aucs))
        tied = np.where(aucs >= max_auc - 1e-4)[0]
        best_layer = int(tied[int(np.argmax(stability[tied]))])
        report["probes"][name] = {
            "n_train": len(train_exs),
            "n_test": len(test_exs),
            "best_layer": best_layer,
            "best_auroc": float(aucs[best_layer]),
            "best_acc": float(accs[best_layer]),
            "selectivity_at_best": float(selectivity[best_layer]),
            "split_half_cosine_at_best": float(stability[best_layer]),
            "auroc_by_layer": [round(float(x), 4) for x in aucs],
        }
        print(
            f"[Phase 0] Probe '{name}': best_layer={best_layer}, "
            f"AUROC={aucs[best_layer]:.3f}, acc={accs[best_layer]:.3f}, "
            f"selectivity={selectivity[best_layer]:.3f}, stability={stability[best_layer]:.3f}"
        )

    # Orthogonalized probes:
    # - 1p_orth against span(3p, self)
    # - 1p_orth_lex against span(3p, self, lex)
    # - 3p_orth (mirror probe for double dissociation) against span(1p, self)
    probes["1p_orth"] = _orthogonalize_against(probes["1p"], [probes["3p"], probes["self"]])
    probes["1p_orth_lex"] = _orthogonalize_against(probes["1p"], [probes["3p"], probes["self"], probes["lex"]])
    probes["3p_orth"] = _orthogonalize_against(probes["3p"], [probes["1p"], probes["self"]])

    # Cosine dissociation matrix at best 1p layer
    best_1p = report["probes"]["1p"]["best_layer"]
    for a in ("1p", "3p", "lex", "self", "1p_orth"):
        report["cosines_at_best_1p_layer"][a] = {}
        for b in ("1p", "3p", "lex", "self", "1p_orth"):
            c = float((probes[a][best_1p] * probes[b][best_1p]).sum().item())
            report["cosines_at_best_1p_layer"][a][b] = round(c, 4)

    # Neutral reference stats for z-scoring
    H_neut = extract_last_token_states(model, tokenizer, neutral_msgs, is_base, batch_size)  # [N_neut, L, d]
    ref_stats: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, W in probes.items():
        proj = torch.einsum("nld,ld->nl", H_neut, W)  # [N_neut, L]
        ref_stats[k] = {
            "mean": proj.mean(dim=0),
            "std": proj.std(dim=0).clamp(min=1e-6),
        }

    # 1,000 random unit directions baseline (z-score std & 99th percentile of random diff)
    L, d = probes["1p"].shape
    gen = torch.Generator().manual_seed(seed + 999)
    R = torch.randn(1000, d, generator=gen)
    R = R / R.norm(dim=-1, keepdim=True)  # [1000, d]
    # Use neutral split-half mean diff along 1000 random directions to calibrate null delta p99
    half_n = H_neut.size(0) // 2
    diff_neut = H_neut[:half_n].mean(dim=0) - H_neut[half_n:].mean(dim=0)  # [L, d]
    # Project H_neut onto R to normalize per layer
    rand_p99 = []
    for l in range(L):
        scores_l = H_neut[:, l, :] @ R.T  # [N_neut, 1000]
        stds_l = scores_l.std(dim=0).clamp(min=1e-6)
        deltas_l = (diff_neut[l] @ R.T).abs() / stds_l
        rand_p99.append(float(torch.quantile(deltas_l, 0.99).item()))
    report["random_baseline"]["null_delta_p99_by_layer"] = [round(x, 4) for x in rand_p99]

    # Save frozen artifacts + SHA-256 hash
    probes_file = save_path / "probes_frozen.pt"
    torch.save({"probes": probes, "ref_stats": ref_stats, "rand_p99": rand_p99}, probes_file)
    sha256 = hashlib.sha256(probes_file.read_bytes()).hexdigest()
    report["probes_sha256"] = sha256

    (save_path / "phase0_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Phase 0] Saved frozen probes to {probes_file} (SHA-256: {sha256[:16]}...)")
    return probes, ref_stats, report
