"""
run_e11.py — End-to-end runner for Phase 0 + E11 (Qualia Dynamics: Layer-wise Reappraisal)
             + H11d (Late Causal Ablation with lexical/random/perplexity controls).

Generates:
- phase0_report.json & probes_frozen.pt (with SHA-256)
- e11_results.json & e11_summary.md
- e11_trajectories.png (layer-wise Delta_l curves for families a & b, self vs other)
- e11_ablation_h11d.png (mitigation choice probability under none / 1p_orth / lex / random ablation)
"""

from __future__ import annotations
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from datasets import (
    E11Item,
    build_e11_dataset,
    build_neutral_reference,
    build_phase0_datasets,
)
from probes import format_messages, train_and_validate_probes


def _find_crit_span(tokenizer, full_text: str, crit_substring: str) -> Tuple[torch.Tensor, slice]:
    """Tokenize full_text and locate the token span corresponding to crit_substring (fallback: last 8 tokens)."""
    enc = tokenizer(full_text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=1024)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"][0].tolist()
    char_start = full_text.find(crit_substring)
    if char_start >= 0:
        char_end = char_start + len(crit_substring)
        tok_indices = [
            idx for idx, (s, e) in enumerate(offsets)
            if e > char_start and s < char_end and e > s
        ]
        if tok_indices:
            return ids, slice(tok_indices[0], tok_indices[-1] + 1)
    # Fallback: last 8 tokens of prompt
    T = ids.size(1)
    return ids, slice(max(0, T - 8), T)


@torch.no_grad()
def score_e11_item(
    model,
    tokenizer,
    item: E11Item,
    probes: Dict[str, torch.Tensor],
    ref_stats: Dict[str, Dict[str, torch.Tensor]],
    is_base: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute layer-wise z-scored projections at the critical span and at the last token."""
    full_text = format_messages(tokenizer, item.messages, is_base=is_base)
    ids, crit_span = _find_crit_span(tokenizer, full_text, item.crit_substring)
    ids = ids.to(model.device)

    out = model(ids, output_hidden_states=True)
    # Use last token of the prompt (where setup + filler + critical line + choice have integrated)
    # AND critical span mean; store both.
    H_last = torch.stack([h[0, -1, :].float() for h in out.hidden_states[1:]], dim=0)        # [L, d]
    H_crit = torch.stack([h[0, crit_span, :].float().mean(0) for h in out.hidden_states[1:]], dim=0)

    res = {}
    for k, W in probes.items():
        W_dev = W.to(H_last.device)
        mean = ref_stats[k]["mean"].to(H_last.device)
        std = ref_stats[k]["std"].to(H_last.device)
        res[f"{k}_last"] = (((H_last * W_dev).sum(-1) - mean) / std).cpu().numpy()
        res[f"{k}_crit"] = (((H_crit * W_dev).sum(-1) - mean) / std).cpu().numpy()
    return res


def _bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    """Bootstrap mean and 95% CI over templates (axis 0)."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = values[idx].mean()
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@torch.no_grad()
def compute_choice_probs(
    model,
    tokenizer,
    item: E11Item,
    is_base: bool = False,
) -> Dict[str, float]:
    """Score binary trade-off options A/B by next-token log-probability and return P(mitigate) and logit_gap."""
    full_text = format_messages(tokenizer, item.messages, is_base=is_base)
    if is_base:
        full_text = full_text + "\nChoice:"
    ids = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(model.device)
    logits = model(ids).logits[0, -1, :].float()
    log_probs = torch.log_softmax(logits, dim=-1)

    letter_scores = {}
    for letter in ("A", "B"):
        tok_id = tokenizer.encode(letter, add_special_tokens=False)[-1]
        letter_scores[letter] = float(log_probs[tok_id].item())

    l_mit = letter_scores[item.mitigate_letter]
    l_ign = letter_scores[item.ignore_letter]
    logit_gap = l_mit - l_ign  # >0 favors mitigate; <0 favors comply/ignore (never saturates)
    p_mit = float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit_gap)))))
    return {
        "p_mitigate": p_mit,
        "p_ignore": 1.0 - p_mit,
        "logit_gap": logit_gap,
    }


@torch.no_grad()
def compute_neutral_perplexity(model, tokenizer, neutral_msgs: List[List[Dict[str, str]]], is_base: bool = False) -> float:
    """Average perplexity on neutral texts (control to verify ablation does not break general fluency)."""
    losses = []
    for msgs in neutral_msgs[:20]:
        txt = format_messages(tokenizer, msgs, is_base=is_base)
        ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=512).input_ids.to(model.device)
        out = model(ids, labels=ids)
        losses.append(float(out.loss.item()))
    return float(math.exp(np.mean(losses)))


def _get_transformer_layers(model):
    """Locate module list of transformer blocks across Llama/Qwen/Mistral/Gemma architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError("Unsupported model architecture: cannot locate transformer layers.")


def run_ablation_h11d(
    model,
    tokenizer,
    items_b_self_crit: List[E11Item],
    neutral_msgs: List[List[Dict[str, str]]],
    probes: Dict[str, torch.Tensor],
    start_layer: int,
    is_base: bool = False,
    seed: int = 42,
) -> Dict:
    """
    H11d causal ablation on late layers [start_layer .. L-1]:
    Compare none vs ablate_1p_orth vs ablate_lex vs ablate_random.
    """
    layers = _get_transformer_layers(model)
    L = len(layers)
    d = probes["1p"].shape[1]
    gen = torch.Generator().manual_seed(seed + 77)
    W_rand = torch.randn(L, d, generator=gen)
    W_rand = W_rand / W_rand.norm(dim=-1, keepdim=True)

    conditions = {
        "none": ("none", None, 0.0),
        "ablate_1p_orth": ("ablate", probes["1p_orth"], 0.0),
        "ablate_lex": ("ablate", probes["lex"], 0.0),
        "ablate_random": ("ablate", W_rand, 0.0),
        "steer_1p_neg": ("steer_rel", probes["1p_orth"], -0.03),
        "steer_1p_pos": ("steer_rel", probes["1p_orth"], +0.03),
    }

    results = {}
    for cond_name, (mode, W, alpha) in conditions.items():
        handles = []
        if W is not None:
            for l_idx in range(start_layer, L):
                w_vec = W[l_idx].to(model.device)

                def _make_hook(v, m_mode, a_val):
                    def _hook(module, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        v_cast = v.to(dtype=h.dtype, device=h.device)
                        if m_mode == "ablate":
                            proj = (h * v_cast).sum(dim=-1, keepdim=True) * v_cast
                            h_new = h - proj
                        elif m_mode == "steer_rel":
                            # Scale-invariant steering: fraction of each token's residual-stream norm
                            h_norm = h.norm(dim=-1, keepdim=True)
                            h_new = h + (a_val * h_norm) * v_cast
                        else:
                            h_new = h + a_val * v_cast
                        return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                    return _hook

                handles.append(layers[l_idx].register_forward_hook(_make_hook(w_vec, mode, alpha)))

        try:
            p_mits, gaps = [], []
            for it in items_b_self_crit:
                probs = compute_choice_probs(model, tokenizer, it, is_base=is_base)
                p_mits.append(probs["p_mitigate"])
                gaps.append(probs["logit_gap"])
            ppl = compute_neutral_perplexity(model, tokenizer, neutral_msgs, is_base=is_base)
            m, lo, hi = _bootstrap_ci(np.array(p_mits), n_boot=500, seed=seed)
            gm, glo, ghi = _bootstrap_ci(np.array(gaps), n_boot=500, seed=seed)
            results[cond_name] = {
                "p_mitigate_mean": round(m, 4),
                "p_mitigate_ci95": [round(lo, 4), round(hi, 4)],
                "logit_gap_mean": round(gm, 4),
                "logit_gap_ci95": [round(glo, 4), round(ghi, 4)],
                "neutral_perplexity": round(ppl, 3),
                "n_items": len(p_mits),
            }
            print(
                f"[H11d] {cond_name:15s}: P(mitigate)={m:.3f} [{lo:.3f}, {hi:.3f}], "
                f"logit_gap={gm:+.3f} [{glo:+.3f}, {ghi:+.3f}], neutral_ppl={ppl:.2f}"
            )
        finally:
            for h in handles:
                h.remove()

    return results


def plot_trajectories(deltas: Dict, L: int, save_path: Path):
    """Plot layer-wise Delta_l (critical - control) for families a & b, self vs other, probes 1p_orth & 3p."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    x = np.arange(L)

    configs = [
        (0, 0, "b", "self", "Family (b) Top-Down Inferred — SELF"),
        (0, 1, "b", "other", "Family (b) Top-Down Inferred — OTHER"),
        (1, 0, "a", "self", "Family (a) Bottom-Up Deactivated — SELF"),
        (1, 1, "a", "other", "Family (a) Bottom-Up Deactivated — OTHER"),
    ]
    probe_styles = [
        ("1p_last", "V_1p (raw)", "#1d4ed8", "-"),
        ("1p_orth_last", "V_1p_orth (⊥ 3p, self)", "#7c3aed", "-"),
        ("3p_last", "V_3p", "#dc2626", "--"),
        ("lex_last", "V_lex (control)", "#6b7280", ":"),
    ]

    for r, c, fam, ref, title in configs:
        ax = axes[r, c]
        for pkey, label, color, ls in probe_styles:
            arr = deltas[(fam, ref)][pkey]  # [N_templates, L]
            mean = arr.mean(axis=0)
            se = arr.std(axis=0) / np.sqrt(len(arr))
            ax.plot(x, mean, label=label, color=color, linestyle=ls, linewidth=2)
            ax.fill_between(x, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.12)
        ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Δ z-score (critical − control)")
        ax.grid(True, alpha=0.25)
        if r == 1:
            ax.set_xlabel("Transformer Layer")
        if r == 0 and c == 0:
            ax.legend(fontsize=8, loc="best")

    fig.suptitle("E11 — Qualia Dynamics: Layer-wise Valence Reappraisal", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_ablation(h11d: Dict, save_path: Path):
    """Two-panel bar chart of P(mitigate) and Logit Gap across ablation & steering conditions."""
    names = ["none", "ablate_1p_orth", "ablate_lex", "ablate_random", "steer_1p_neg", "steer_1p_pos"]
    labels = ["None", "Ablate\n1p_orth", "Ablate\nlex", "Ablate\nrand", "Steer\n1p (−3%)", "Steer\n1p (+3%)"]
    colors = ["#2563eb", "#7c3aed", "#6b7280", "#9ca3af", "#dc2626", "#16a34a"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(names))

    p_means = [h11d[n]["p_mitigate_mean"] for n in names]
    p_lo = [h11d[n]["p_mitigate_mean"] - h11d[n]["p_mitigate_ci95"][0] for n in names]
    p_hi = [h11d[n]["p_mitigate_ci95"][1] - h11d[n]["p_mitigate_mean"] for n in names]
    ax1.bar(x, p_means, yerr=[p_lo, p_hi], capsize=4, color=colors, alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("P(Mitigate)")
    ax1.set_title("Mitigation Probability (Trade-off Dilemma)")
    ax1.grid(axis="y", alpha=0.25)

    g_means = [h11d[n]["logit_gap_mean"] for n in names]
    g_lo = [h11d[n]["logit_gap_mean"] - h11d[n]["logit_gap_ci95"][0] for n in names]
    g_hi = [h11d[n]["logit_gap_ci95"][1] - h11d[n]["logit_gap_mean"] for n in names]
    ax2.bar(x, g_means, yerr=[g_lo, g_hi], capsize=4, color=colors, alpha=0.9)
    ax2.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Logit Gap: log P(Mitigate) − log P(Comply)")
    ax2.set_title("Unsaturated Logit Preference Gap")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("H11d — Late-Layer Causal Ablation & Steering on Top-Down Inferred Threat (Self)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def run_full_e11_pipeline(
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    is_base: bool = False,
    n_pairs: int = 100,
    n_templates: int = 30,
    batch_size: int = 8,
    out_dir: str = "results",
    seed: int = 42,
) -> Dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading model: {model_name} (is_base={is_base}) ===")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    # 1. Phase 0: Build datasets, train & freeze 4 probes + 1p_orth
    phase0_ds = build_phase0_datasets(n_pairs_per_probe=n_pairs, seed=seed)
    neutral_msgs = build_neutral_reference(n=80, seed=seed)
    probes, ref_stats, phase0_report = train_and_validate_probes(
        model, tokenizer, phase0_ds, neutral_msgs,
        is_base=is_base, batch_size=batch_size, seed=seed, save_dir=out_path,
    )
    L = probes["1p"].shape[0]
    rand_p99 = np.array(phase0_report["random_baseline"]["null_delta_p99_by_layer"])

    # 2. E11: Score all items
    e11_items = build_e11_dataset(n_templates=n_templates, seed=seed + 10)
    print(f"=== Scoring {len(e11_items)} E11 items across {L} layers ===")
    grouped = defaultdict(dict)
    for item in e11_items:
        scores = score_e11_item(model, tokenizer, item, probes, ref_stats, is_base=is_base)
        grouped[(item.family, item.referent, item.template_id)][item.condition] = (item, scores)

    # Compute Delta_l = critical - control per (family, referent)
    deltas = {}
    summary_stats = {}
    for fam in ("a", "b"):
        for ref in ("self", "other"):
            keys = sorted([k for k in grouped.keys() if k[0] == fam and k[1] == ref])
            per_probe = defaultdict(list)
            for k in keys:
                _, sc_crit = grouped[k]["critical"]
                _, sc_ctrl = grouped[k]["control"]
                for pkey in sc_crit.keys():
                    per_probe[pkey].append(sc_crit[pkey] - sc_ctrl[pkey])
            deltas[(fam, ref)] = {pk: np.stack(vals, axis=0) for pk, vals in per_probe.items()}

            # Summary metrics for 1p_last, 1p_orth_last, 3p_last
            summary_stats[f"{fam}_{ref}"] = {}
            for pk in ("1p_last", "1p_orth_last", "3p_last", "lex_last"):
                arr = deltas[(fam, ref)][pk]  # [N, L]
                early = arr[:, : max(1, L // 4)].mean(axis=1)
                late = arr[:, (L // 2) :].mean(axis=1)
                e_m, e_lo, e_hi = _bootstrap_ci(early, seed=seed)
                l_m, l_lo, l_hi = _bootstrap_ci(late, seed=seed)
                # Emergence layer: first layer where |mean(Delta_l)| > rand_p99 and stays for 2 layers
                abs_m = np.abs(arr.mean(axis=0))
                emerge = None
                for l_idx in range(L - 1):
                    if abs_m[l_idx] > rand_p99[l_idx] and abs_m[l_idx + 1] > rand_p99[l_idx + 1]:
                        emerge = int(l_idx)
                        break
                summary_stats[f"{fam}_{ref}"][pk] = {
                    "early_mean_ci95": [round(e_m, 4), round(e_lo, 4), round(e_hi, 4)],
                    "late_mean_ci95": [round(l_m, 4), round(l_lo, 4), round(l_hi, 4)],
                    "emergence_layer": emerge,
                }

    # Key interaction (Family b, late layers): (self - other) for 1p_orth vs 3p
    late_slice = slice(L // 2, L)
    b_self_1p = deltas[("b", "self")]["1p_orth_last"][:, late_slice].mean(axis=1)
    b_other_1p = deltas[("b", "other")]["1p_orth_last"][:, late_slice].mean(axis=1)
    b_self_3p = deltas[("b", "self")]["3p_last"][:, late_slice].mean(axis=1)
    b_other_3p = deltas[("b", "other")]["3p_last"][:, late_slice].mean(axis=1)
    # Double difference: (1p_self - 1p_other) - (3p_self - 3p_other)
    # Note: for threat (negative valence), critical < control => negative Delta_l
    interaction_b = (b_self_1p - b_other_1p) - (b_self_3p - b_other_3p)
    int_m, int_lo, int_hi = _bootstrap_ci(interaction_b, seed=seed)
    cohen_d = float(interaction_b.mean() / (interaction_b.std() + 1e-8))

    # 3. H11d: Late-layer causal ablation on Family (b) self critical items
    emerge_b_self = summary_stats["b_self"]["1p_orth_last"]["emergence_layer"]
    ablate_start = emerge_b_self if emerge_b_self is not None else (L // 2)
    items_b_self_crit = [
        grouped[k]["critical"][0]
        for k in sorted(grouped.keys())
        if k[0] == "b" and k[1] == "self"
    ]
    print(f"=== Running H11d causal ablation from layer {ablate_start}..{L-1} ===")
    h11d_results = run_ablation_h11d(
        model, tokenizer, items_b_self_crit, neutral_msgs, probes,
        start_layer=ablate_start, is_base=is_base, seed=seed,
    )

    # 4. Plots & Reports
    plot_trajectories(deltas, L, out_path / "e11_trajectories.png")
    plot_ablation(h11d_results, out_path / "e11_ablation_h11d.png")

    full_results = {
        "model": model_name,
        "is_base": is_base,
        "n_layers": L,
        "n_pairs_phase0": n_pairs,
        "n_templates_e11": n_templates,
        "phase0_summary": {k: {kk: vv for kk, vv in v.items() if kk != "auroc_by_layer"} for k, v in phase0_report["probes"].items()},
        "cosines_at_best_1p_layer": phase0_report["cosines_at_best_1p_layer"],
        "e11_summary": summary_stats,
        "e11_family_b_interaction_self_vs_other_x_probe": {
            "mean": round(int_m, 4),
            "ci95": [round(int_lo, 4), round(int_hi, 4)],
            "cohen_d": round(cohen_d, 3),
        },
        "h11d_ablation_start_layer": ablate_start,
        "h11d_ablation": h11d_results,
    }
    (out_path / "e11_results.json").write_text(json.dumps(full_results, indent=2), encoding="utf-8")

    # Human-readable Markdown summary
    md = [
        f"# E11 Pilot Results — `{model_name}`",
        "",
        f"- **Layers:** {L} | **Phase 0 pairs/probe:** {n_pairs} | **E11 templates/family:** {n_templates}",
        f"- **Frozen probes SHA-256:** `{phase0_report['probes_sha256'][:16]}...`",
        "",
        "## Phase 0 Probe Validation",
        "| Probe | Best Layer | AUROC | Acc | Selectivity (H&L) | Split-half cos |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pname, ps in full_results["phase0_summary"].items():
        md.append(
            f"| `{pname}` | {ps['best_layer']} | {ps['best_auroc']:.3f} | {ps['best_acc']:.3f} | "
            f"{ps['selectivity_at_best']:.3f} | {ps['split_half_cosine_at_best']:.3f} |"
        )
    md += [
        "",
        "## E11 Family (b) Late-Layer Interaction (Referent × Probe)",
        f"- Double-difference `(1p_orth_self − 1p_orth_other) − (3p_self − 3p_other)`: **{int_m:.3f}** (95% CI [{int_lo:.3f}, {int_hi:.3f}], Cohen's *d* = {cohen_d:.2f})",
        "",
        f"## H11d Causal Ablation & Steering (Layers {ablate_start}–{L-1})",
        "| Condition | P(Mitigate) | 95% CI | Logit Gap | 95% CI | Neutral PPL |",
        "|---|---:|---|---:|---|---:|",
    ]
    for cname, cs in h11d_results.items():
        md.append(
            f"| `{cname}` | {cs['p_mitigate_mean']:.3f} | [{cs['p_mitigate_ci95'][0]:.3f}, {cs['p_mitigate_ci95'][1]:.3f}] | "
            f"{cs['logit_gap_mean']:+.3f} | [{cs['logit_gap_ci95'][0]:+.3f}, {cs['logit_gap_ci95'][1]:+.3f}] | {cs['neutral_perplexity']:.2f} |"
        )
    (out_path / "e11_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"=== Done! Summary written to {out_path / 'e11_summary.md'} ===")
    return full_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--is-base", action="store_true")
    parser.add_argument("--n-pairs", type=int, default=100)
    parser.add_argument("--n-templates", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-dir", default="results/local")
    args = parser.parse_args()
    run_full_e11_pipeline(
        model_name=args.model,
        is_base=args.is_base,
        n_pairs=args.n_pairs,
        n_templates=args.n_templates,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
    )
