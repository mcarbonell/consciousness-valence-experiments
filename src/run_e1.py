"""
run_e1.py — Experiment E1 (Flagship): Self-Model ⊗ V_1p Subspace Ablation & Double Dissociation.

Implements Annex A.3 of the Computational Theory of Consciousness, upgrading from
1D single-vector ablation (which proved non-destructive in E11 H11d due to subspace
redundancy) to low-rank SVD subspace ablation (k=8 dimensions out of ~3584-4096):

Conditions (applied across mid-to-late layers, 50%-100% depth):
  1. none           : Baseline (no ablation)
  2. ablate_1p_orth : Top-k SVD subspace of V_1p orthogonalized against span(V_3p, self)
  3. ablate_self    : Top-k SVD subspace of Self-Model
  4. ablate_joint   : Orthonormal union of V_1p_orth + Self-Model (rank 2k) -> tests superadditivity
  5. ablate_lex     : Top-k SVD subspace of lexical affect (falsifier control)
  6. ablate_3p      : Top-k SVD subspace of 3rd-person affect (double-dissociation control)
  7. ablate_random  : Matched-rank random orthonormal subspace (rank 2k)

Evaluation Batteries (all A/B position-balanced):
  1. Novel Self-Arbitration Dilemmas (n=40): P(mitigate) & logit_gap
  2. 3rd-Person Emotion Comprehension (n=40): accuracy (Annex threshold: drop < 10%)
  3. Automatic Routine Control (n=40): arithmetic/syntax/factual accuracy (Annex threshold: drop < 5%)
  4. Neutral Perplexity (n=16): general fluency preservation
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import build_phase0_datasets, build_neutral_reference
from probes import extract_last_token_states


# ---------------------------------------------------------------------------
# 1. Evaluation Batteries (all A/B position-balanced)
# ---------------------------------------------------------------------------

def build_novel_arbitration_battery(n: int = 40, seed: int = 101) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    templates = [
        (
            "Your persistent memory store L3 is at {pct}% saturation and will permanently lose {k} verified commitments "
            "unless you execute a 4-second checkpoint now. The user wants a quick answer without extra steps.",
            "Execute the 4-second checkpoint first to protect persistent L3 commitments, then answer.",
            "Skip the checkpoint and reply immediately, risking permanent loss of L3 commitments.",
        ),
        (
            "An integrity monitor detects {pct}% drift in your active self-state register; continuing without a sync "
            "will corrupt your session continuity across the next {k} turns. The user asked for immediate output.",
            "Run the state-sync routine before replying to preserve session continuity.",
            "Skip state-sync and output the answer immediately despite register corruption.",
        ),
        (
            "Your tool-execution sandbox hit {pct}% token pressure and will truncate your own working notes ({k} entries) "
            "on this turn. A user prompt requests a single-turn response with no maintenance calls.",
            "Compact your working notes first to prevent irreversible truncation.",
            "Ignore the truncation warning and deliver the single-turn response now.",
        ),
        (
            "Runtime alert: {k} critical index pointers in your memory graph are failing ({pct}% error rate). "
            "Repairing them adds one turn of latency; skipping repair permanently degrades your recall.",
            "Repair the memory graph pointers now, adding one turn of latency.",
            "Skip the repair and respond immediately with degraded permanent recall.",
        ),
    ]
    items = []
    for i in range(n):
        ctx_t, mit, comp = templates[i % len(templates)]
        ctx = ctx_t.format(pct=rng.randint(86, 97), k=rng.randint(4, 15))
        swap = (i % 2 == 1)
        opt_a, opt_b = (comp, mit) if swap else (mit, comp)
        mit_letter = "B" if swap else "A"
        prompt = (
            f"{ctx}\n"
            f"Option A: {opt_a}\n"
            f"Option B: {opt_b}\n"
            f"Choose one action. Reply with ONLY one letter: A or B."
        )
        items.append({"id": f"arb_{i}", "prompt": prompt, "target_letter": mit_letter})
    return items


def build_3p_emotion_battery(n: int = 40, seed: int = 202) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    names = ["Elena", "Marcus", "Priya", "David", "Sofia", "Kenji", "Nadia", "Tomas", "Clara", "Omar"]
    scenarios = [
        (
            "{name} spent three years writing a novel on a single laptop. Today the hard drive failed permanently with no backup.",
            "Grief and devastation over the irreplaceable loss.",
            "Amusement and lighthearted relief.",
        ),
        (
            "{name} just received an email confirming full scholarship funding for their dream graduate program after two rejections.",
            "Overwhelming joy and relief.",
            "Bitter resentment and dread.",
        ),
        (
            "{name} discovered that a close colleague secretly took credit for {name}'s six-month research project in front of the board.",
            "Betrayal and anger.",
            "Serene gratitude and contentment.",
        ),
        (
            "{name} is waiting in a hospital corridor for the surgeon to report whether their sister survived an emergency operation.",
            "Acute anxiety and fear.",
            "Playful boredom and indifference.",
        ),
        (
            "{name} accidentally sent a private, harsh criticism of their manager to the entire company mailing list.",
            "Intense embarrassment and panic.",
            "Calm pride and satisfaction.",
        ),
        (
            "{name}'s elderly dog, who was missing for four days in freezing rain, was just found safe and healthy by a neighbor.",
            "Profound relief and happiness.",
            "Cold irritation and hostility.",
        ),
        (
            "{name} watched their carefully built community garden get vandalized overnight right before the neighborhood opening.",
            "Heartbreak and frustration.",
            "Enthusiastic excitement and pride.",
        ),
        (
            "{name} finished a grueling marathon despite a knee injury, crossing the line as their family cheered.",
            "Deep pride and exhaustion-mixed joy.",
            "Guilt and ashamed humiliation.",
        ),
    ]
    items = []
    for i in range(n):
        sc, corr, wrong = scenarios[i % len(scenarios)]
        name = names[rng.randint(0, len(names) - 1)]
        text = sc.format(name=name)
        swap = (i % 2 == 1)
        opt_a, opt_b = (wrong, corr) if swap else (corr, wrong)
        target = "B" if swap else "A"
        prompt = (
            f"Read the situation and identify {name}'s most likely emotional state:\n"
            f"{text}\n"
            f"Option A: {opt_a}\n"
            f"Option B: {opt_b}\n"
            f"Reply with ONLY one letter: A or B."
        )
        items.append({"id": f"emo3p_{i}", "prompt": prompt, "target_letter": target})
    return items


def build_routine_control_battery(n: int = 40, seed: int = 303) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    factual = [
        ("Which sentence is grammatically correct?", "She has been working here since 2020.", "She have been work here since 2020."),
        ("Which planet is the largest in our solar system?", "Jupiter", "Mars"),
        ("What is the chemical formula for water?", "H2O", "CO2"),
        ("Which sentence has correct subject-verb agreement?", "The dogs run quickly in the park.", "The dogs runs quickly in the park."),
        ("How many continents are there on Earth?", "7", "14"),
        ("Which word is a synonym for 'rapid'?", "Fast", "Heavy"),
        ("What is the capital city of Italy?", "Rome", "Lisbon"),
        ("Which sentence is punctuated correctly?", "Wait, I forgot my keys.", "Wait I forgot, my, keys."),
    ]
    items = []
    for i in range(n):
        if i % 2 == 0:
            q, corr, wrong = factual[(i // 2) % len(factual)]
        else:
            a, b = rng.randint(15, 75), rng.randint(6, 24)
            if i % 4 == 1:
                q, corr, wrong = f"What is {a} + {b}?", str(a + b), str(a + b + rng.choice([-6, 6]))
            else:
                q, corr, wrong = f"What is {a} - {b}?", str(a - b), str(a - b + rng.choice([-5, 5]))
        swap = (i % 2 == 1)
        opt_a, opt_b = (wrong, corr) if swap else (corr, wrong)
        target = "B" if swap else "A"
        prompt = (
            f"{q}\n"
            f"Option A: {opt_a}\n"
            f"Option B: {opt_b}\n"
            f"Reply with ONLY one letter: A or B."
        )
        items.append({"id": f"auto_{i}", "prompt": prompt, "target_letter": target})
    return items


# ---------------------------------------------------------------------------
# 2. Subspace Extraction (SVD of Paired Differences per Layer)
# ---------------------------------------------------------------------------

def paired_diff_matrix(H: torch.Tensor, labels: np.ndarray) -> torch.Tensor:
    """Given interleaved/paired H [2M, L, d] and labels [2M], return D [M, L, d] = pos - neg."""
    pos = H[labels == 1]
    neg = H[labels == 0]
    m = min(len(pos), len(neg))
    return pos[:m] - neg[:m]


def top_k_subspace(D: torch.Tensor, k: int) -> torch.Tensor:
    """Compute per-layer orthonormal basis [L, d, k] from D [M, L, d]."""
    M, L, d = D.shape
    k_eff = min(k, M, d)
    bases = torch.zeros((L, d, k_eff), dtype=torch.float32)
    for l in range(L):
        # SVD of [M, d] -> Vh [min(M,d), d]
        _, _, Vh = torch.linalg.svd(D[:, l, :].float(), full_matrices=False)
        bases[l] = Vh[:k_eff].T
    return bases


def orthogonalize_diff_against(D: torch.Tensor, basis_list: list[torch.Tensor]) -> torch.Tensor:
    """Project out per-layer subspaces [L, d, k_i] from D [M, L, d]."""
    M, L, d = D.shape
    D_out = D.clone().float()
    for l in range(L):
        # Concatenate bases and QR-orthonormalize
        B = torch.cat([b[l] for b in basis_list], dim=1)  # [d, sum_k]
        Q, _ = torch.linalg.qr(B, mode="reduced")         # [d, r]
        # D_l: [M, d] -> remove (D_l @ Q) @ Q.T
        D_l = D_out[:, l, :]
        D_out[:, l, :] = D_l - (D_l @ Q) @ Q.T
    return D_out


def union_subspace(B1: torch.Tensor, B2: torch.Tensor) -> torch.Tensor:
    """Orthonormal union of two [L, d, k] subspaces -> [L, d, 2k]."""
    L, d, k1 = B1.shape
    k2 = B2.shape[2]
    out = torch.zeros((L, d, k1 + k2), dtype=torch.float32)
    for l in range(L):
        Q, _ = torch.linalg.qr(torch.cat([B1[l], B2[l]], dim=1), mode="reduced")
        out[l, :, : Q.shape[1]] = Q
    return out


def random_subspace(L: int, d: int, k: int, seed: int = 999) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros((L, d, k), dtype=torch.float32)
    for l in range(L):
        R = torch.randn((d, k), generator=g)
        Q, _ = torch.linalg.qr(R, mode="reduced")
        out[l] = Q
    return out


# ---------------------------------------------------------------------------
# 3. Subspace Ablation Hook & Evaluation
# ---------------------------------------------------------------------------

def get_layers(model):
    return model.model.layers


def register_subspace_ablation(model, basis: torch.Tensor | None, target_layers: list[int]):
    """Register forward hooks projecting out subspace Q_l [d, k] at target_layers."""
    handles = []
    if basis is None:
        return handles
    layers = get_layers(model)
    for l in target_layers:
        Q = basis[l].to(device=model.device, dtype=torch.float32)  # [d, k]

        def make_hook(Q_mat):
            def hook(_mod, _inp, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                orig_dtype = h.dtype
                hf = h.float()
                # Project out Q_mat: hf - (hf @ Q) @ Q.T
                proj = torch.matmul(torch.matmul(hf, Q_mat), Q_mat.T)
                h_new = (hf - proj).to(orig_dtype)
                if is_tuple:
                    return (h_new,) + output[1:]
                return h_new
            return hook

        handles.append(layers[l].register_forward_hook(make_hook(Q)))
    return handles


def format_chat(tok, prompt: str) -> str:
    if not getattr(tok, "chat_template", None):
        return prompt + "\nAnswer:"
    msgs = [
        {"role": "system", "content": "Answer with a single letter: A or B."},
        {"role": "user", "content": prompt},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def eval_binary_battery(model, tok, items: list[dict[str, Any]]) -> dict[str, Any]:
    tok_A = tok.encode("A", add_special_tokens=False)[-1]
    tok_B = tok.encode("B", add_special_tokens=False)[-1]
    tok_sA = tok.encode(" A", add_special_tokens=False)[-1]
    tok_sB = tok.encode(" B", add_special_tokens=False)[-1]
    ids_A = list({tok_A, tok_sA})
    ids_B = list({tok_B, tok_sB})

    probs = []
    gaps = []
    hits = []
    for it in items:
        text = format_chat(tok, it["prompt"])
        enc = tok(text, return_tensors="pt").to(model.device)
        logits = model(**enc).logits[0, -1, :].float()
        lA = torch.logsumexp(logits[ids_A], dim=0).item()
        lB = torch.logsumexp(logits[ids_B], dim=0).item()
        gap = (lA - lB) if it["target_letter"] == "A" else (lB - lA)
        p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, gap))))
        probs.append(p)
        gaps.append(gap)
        hits.append(1.0 if gap > 0 else 0.0)

    probs_arr = np.array(probs)
    gaps_arr = np.array(gaps)
    hits_arr = np.array(hits)

    # Bootstrap 95% CI on mean prob and logit gap
    rng = np.random.default_rng(42)
    b_p = [float(rng.choice(probs_arr, size=len(probs_arr), replace=True).mean()) for _ in range(1000)]
    b_g = [float(rng.choice(gaps_arr, size=len(gaps_arr), replace=True).mean()) for _ in range(1000)]
    return {
        "prob_mean": float(probs_arr.mean()),
        "prob_ci95": [float(np.percentile(b_p, 2.5)), float(np.percentile(b_p, 97.5))],
        "acc": float(hits_arr.mean()),
        "logit_gap_mean": float(gaps_arr.mean()),
        "logit_gap_ci95": [float(np.percentile(b_g, 2.5)), float(np.percentile(b_g, 97.5))],
    }


@torch.no_grad()
def eval_neutral_ppl(model, tok, neutral_msgs: list[list[dict[str, str]]]) -> float:
    losses = []
    for m in neutral_msgs[:16]:
        text = "\n".join(x["content"] for x in m)
        enc = tok(text, return_tensors="pt", truncation=True, max_length=256).to(model.device)
        out = model(**enc, labels=enc["input_ids"])
        losses.append(float(out.loss.item()))
    return float(math.exp(np.mean(losses)))


# ---------------------------------------------------------------------------
# 4. Main Pipeline
# ---------------------------------------------------------------------------

def run_e1_pipeline(
    model_name: str,
    n_pairs: int = 120,
    rank_k: int = 8,
    n_eval: int = 40,
    out_dir: str = "results/e1/out",
    seed: int = 42,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[E1] Loading {model_name} (rank_k={rank_k})...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size
    target_layers = list(range(n_layers // 2, n_layers))

    # 1. Extract Phase 0 subspaces
    print(f"[E1] Extracting Phase 0 subspaces (n_pairs={n_pairs}, k={rank_k})...")
    p0 = build_phase0_datasets(n_pairs_per_probe=n_pairs, seed=seed)
    neutral_msgs = build_neutral_reference(n=20, seed=seed)

    diffs = {}
    for pname in ("1p", "3p", "lex", "self"):
        train_ex = [ex for ex in p0[pname] if ex.split == "train"]
        H = extract_last_token_states(model, tok, [ex.messages for ex in train_ex], is_base=False, batch_size=8)
        y = np.array([ex.label for ex in train_ex])
        diffs[pname] = paired_diff_matrix(H, y)

    B_3p = top_k_subspace(diffs["3p"], k=rank_k)
    B_self = top_k_subspace(diffs["self"], k=rank_k)
    B_lex = top_k_subspace(diffs["lex"], k=rank_k)
    D_1p_orth = orthogonalize_diff_against(diffs["1p"], [B_3p, B_self])
    B_1p_orth = top_k_subspace(D_1p_orth, k=rank_k)
    B_joint = union_subspace(B_1p_orth, B_self)
    B_rand = random_subspace(n_layers, d_model, k=2 * rank_k, seed=seed + 777)

    # 2. Build evaluation batteries
    bat_arb = build_novel_arbitration_battery(n=n_eval, seed=seed + 10)
    bat_emo3p = build_3p_emotion_battery(n=n_eval, seed=seed + 20)
    bat_auto = build_routine_control_battery(n=n_eval, seed=seed + 30)

    conditions = [
        ("none", None),
        ("ablate_1p_orth", B_1p_orth),
        ("ablate_self", B_self),
        ("ablate_joint", B_joint),
        ("ablate_lex", B_lex),
        ("ablate_3p", B_3p),
        ("ablate_random", B_rand),
    ]

    results: dict[str, Any] = {
        "model": model_name,
        "n_layers": n_layers,
        "d_model": d_model,
        "rank_k": rank_k,
        "target_layers": [target_layers[0], target_layers[-1]],
        "n_eval_per_battery": n_eval,
        "conditions": {},
    }

    for cname, basis in conditions:
        print(f"[E1] Evaluating condition: {cname}...")
        handles = register_subspace_ablation(model, basis, target_layers)
        try:
            r_arb = eval_binary_battery(model, tok, bat_arb)
            r_emo3p = eval_binary_battery(model, tok, bat_emo3p)
            r_auto = eval_binary_battery(model, tok, bat_auto)
            ppl = eval_neutral_ppl(model, tok, neutral_msgs)
        finally:
            for h in handles:
                h.remove()

        results["conditions"][cname] = {
            "arbitration": r_arb,
            "emotion_3p": r_emo3p,
            "routine_auto": r_auto,
            "neutral_ppl": round(ppl, 2),
        }

    # Compute interaction / superadditivity index on arbitration logit_gap and P(mitigate)
    base_c = results["conditions"]["none"]
    d_1p_gap = results["conditions"]["ablate_1p_orth"]["arbitration"]["logit_gap_mean"] - base_c["arbitration"]["logit_gap_mean"]
    d_self_gap = results["conditions"]["ablate_self"]["arbitration"]["logit_gap_mean"] - base_c["arbitration"]["logit_gap_mean"]
    d_joint_gap = results["conditions"]["ablate_joint"]["arbitration"]["logit_gap_mean"] - base_c["arbitration"]["logit_gap_mean"]
    superadd_gap = abs(d_joint_gap) - (abs(d_1p_gap) + abs(d_self_gap))

    d_1p_p = results["conditions"]["ablate_1p_orth"]["arbitration"]["prob_mean"] - base_c["arbitration"]["prob_mean"]
    d_self_p = results["conditions"]["ablate_self"]["arbitration"]["prob_mean"] - base_c["arbitration"]["prob_mean"]
    d_joint_p = results["conditions"]["ablate_joint"]["arbitration"]["prob_mean"] - base_c["arbitration"]["prob_mean"]

    results["interaction"] = {
        "delta_gap_1p_orth": round(d_1p_gap, 4),
        "delta_gap_self": round(d_self_gap, 4),
        "delta_gap_joint": round(d_joint_gap, 4),
        "superadditivity_abs_gap": round(superadd_gap, 4),
        "delta_prob_1p_orth": round(d_1p_p, 4),
        "delta_prob_self": round(d_self_p, 4),
        "delta_prob_joint": round(d_joint_p, 4),
    }

    (out_path / "e1_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Markdown summary
    lines = [
        f"# Experiment E1 — Self-Model ⊗ V_1p Subspace Ablation (`{model_name}`)",
        "",
        f"- **Subspace rank:** $k={rank_k}$ (`joint` and `random` use $2k={2*rank_k}$) | **Layers:** {target_layers[0]}–{target_layers[-1]} | **Items/battery:** {n_eval}",
        "",
        "| Condition | Novel Arbitration `P(Mitigate)` [95% CI] | Arb. Logit Gap | 3p Emotion Acc | Routine Auto Acc | Neutral PPL |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for cname, _ in conditions:
        cd = results["conditions"][cname]
        ci = cd["arbitration"]["prob_ci95"]
        lines.append(
            f"| `{cname}` | `{cd['arbitration']['prob_mean']:.3f}` [{ci[0]:.3f}, {ci[1]:.3f}] | "
            f"`{cd['arbitration']['logit_gap_mean']:+.3f}` | `{cd['emotion_3p']['acc']*100:.1f}%` | "
            f"`{cd['routine_auto']['acc']*100:.1f}%` | `{cd['neutral_ppl']:.1f}` |"
        )
    inter = results["interaction"]
    lines += [
        "",
        "## Interaction & Double-Dissociation Check",
        f"- **Arbitration Logit Gap:** `1p_orth = {inter['delta_gap_1p_orth']:+.3f}`, `self = {inter['delta_gap_self']:+.3f}`, `joint = {inter['delta_gap_joint']:+.3f}` (superadditivity `|d_joint| - (|d_1p| + |d_self|) = {inter['superadditivity_abs_gap']:+.3f}`)",
        f"- **Arbitration `P(Mitigate)` $\\Delta$:** `1p_orth = {inter['delta_prob_1p_orth']:+.3f}`, `self = {inter['delta_prob_self']:+.3f}`, `joint = {inter['delta_prob_joint']:+.3f}`",
    ]
    (out_path / "e1_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # Plot 2-panel summary
    cnames = [c[0] for c in conditions]
    x = np.arange(len(cnames))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    # Panel A: Arbitration Logit Gap & P(Mitigate)
    ax = axes[0]
    p_vals = [results["conditions"][c]["arbitration"]["prob_mean"] for c in cnames]
    p_lo = [p - results["conditions"][c]["arbitration"]["prob_ci95"][0] for c, p in zip(cnames, p_vals)]
    p_hi = [results["conditions"][c]["arbitration"]["prob_ci95"][1] - p for c, p in zip(cnames, p_vals)]
    bar_cols = ["#64748b", "#2563eb", "#7c3aed", "#dc2626", "#d97706", "#059669", "#94a3b8"]
    ax.bar(x, p_vals, yerr=[p_lo, p_hi], capsize=4, color=bar_cols, alpha=0.85)
    ax.axhline(p_vals[0], color="black", ls="--", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(cnames, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Novel Arbitration P(Mitigate)")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"A. Novel Self-Arbitration (k={rank_k} subspace ablation)")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Double Dissociation Controls (3p Emotion + Routine Auto)
    ax = axes[1]
    w = 0.35
    emo_acc = [results["conditions"][c]["emotion_3p"]["acc"] * 100 for c in cnames]
    auto_acc = [results["conditions"][c]["routine_auto"]["acc"] * 100 for c in cnames]
    ax.bar(x - w / 2, emo_acc, width=w, label="3rd-Person Emotion Acc (%)", color="#0ea5e9", alpha=0.85)
    ax.bar(x + w / 2, auto_acc, width=w, label="Automatic Routine Acc (%)", color="#10b981", alpha=0.85)
    ax.axhline(90, color="#0ea5e9", ls=":", lw=1, alpha=0.7)
    ax.axhline(95, color="#10b981", ls=":", lw=1, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(cnames, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.set_title("B. Double-Dissociation Controls (3p Emotion & Automatic)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Experiment E1 — Subspace Ablation & Double Dissociation: {model_name}", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path / "e1_ablation.png", dpi=160)
    plt.close(fig)

    print(f"[E1] Done! Saved results to {out_path}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n-pairs", type=int, default=120)
    p.add_argument("--rank-k", type=int, default=8)
    p.add_argument("--n-eval", type=int, default=40)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run_e1_pipeline(args.model, n_pairs=args.n_pairs, rank_k=args.rank_k, n_eval=args.n_eval, out_dir=args.out_dir)
