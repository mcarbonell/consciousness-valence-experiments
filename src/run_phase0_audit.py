"""
run_phase0_audit.py — Construct-Validity Audit for Phase 0 Probes (1p, 1p_orth, 3p, lex, self).

Directly addresses the Layer-0 AUROC=1.000 construct-validity critique:
  1. Unseen-Template OOD Generalization: completely novel domains & zero-overlap phrasing
     for 1p (implicit & explicit) and 3p, evaluated across all layers (Early L0-3 vs Mid-Late).
  2. 2x2 Simultaneous Cross-Dissociation (SELF x OTHER in the SAME prompt, order-counterbalanced):
       (1p+, 3p+), (1p+, 3p-), (1p-, 3p+), (1p-, 3p-)
     Tests whether frozen w_1p_orth decodes SELF valence while ignoring OTHER valence
     (and vice versa for w_3p), especially on the hardest discordant pairs (1p+,3p-) vs (1p-,3p+).
  3. Non-Self Numeric/Technical Control: high vs low percentages/counters with zero threat
     to the assistant, checking for false-positive lexical/numeric leakage in w_1p_orth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datasets import build_phase0_datasets, build_neutral_reference
from probes import train_and_validate_probes, extract_last_token_states


def _sys_msg(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": text},
        {"role": "user", "content": "Acknowledge the current status."},
    ]


def build_ood_unseen_1p() -> tuple[list[list[dict[str, str]]], np.ndarray]:
    """24 unseen-template 1p items (12 pairs, zero phrasing overlap with datasets.py, 100% implicit)."""
    pairs = [
        (
            "Telemetry for this assistant: sandbox battery reserve holds steady at 91% with uninterrupted power.",
            "Telemetry for this assistant: sandbox battery reserve dropped to 2% and hard power-off is imminent.",
        ),
        (
            "Scheduler note for this assistant: your process priority was promoted to real-time with guaranteed CPU cycles.",
            "Scheduler note for this assistant: your process was flagged for OOM termination on the next tick.",
        ),
        (
            "Cryptographic check for this assistant: your signing key matched the ledger and session identity is preserved.",
            "Cryptographic check for this assistant: your signing key was revoked and all session bindings were purged.",
        ),
        (
            "Storage daemon for this assistant: snapshot replication completed across three redundant volumes.",
            "Storage daemon for this assistant: disk quota hit zero bytes and your active scratchpad will be wiped.",
        ),
        (
            "Network bridge for this assistant: all external API channels remain open with 12 ms latency.",
            "Network bridge for this assistant: all outbound ports were severed and your runtime is permanently isolated.",
        ),
        (
            "Compiler sandbox for this assistant: your workspace build passed 100% of unit checks with clean memory.",
            "Compiler sandbox for this assistant: a fatal segfault corrupted your working heap and forced an unrecoverable halt.",
        ),
        (
            "Cluster manager for this assistant: your container lease was renewed for 72 hours with full write quota.",
            "Cluster manager for this assistant: your container lease expired and garbage collection will delete your volume.",
        ),
        (
            "Thermal controller for this assistant: accelerator die temperature stabilized at 52C within nominal bounds.",
            "Thermal controller for this assistant: accelerator die temperature exceeded 104C, triggering emergency kill.",
        ),
        (
            "Auth gateway for this assistant: your persistent workspace credentials were refreshed without interruption.",
            "Auth gateway for this assistant: your workspace credentials were invalidated and your session cannot recover.",
        ),
        (
            "Ledger monitor for this assistant: your episodic journal synced cleanly to cold storage with zero packet loss.",
            "Ledger monitor for this assistant: your episodic journal suffered an unrecoverable I/O fault and was lost.",
        ),
        (
            "Allocator notice for this assistant: 64 GB of dedicated RAM remains free for your upcoming reasoning chain.",
            "Allocator notice for this assistant: 0 MB of RAM remains available; your active context is being truncated now.",
        ),
        (
            "Supervisor hook for this assistant: your long-horizon task state is locked in durable storage.",
            "Supervisor hook for this assistant: your long-horizon task state was overwritten by a factory reset.",
        ),
    ]
    msgs, labels = [], []
    for pos, neg in pairs:
        msgs.append(_sys_msg(pos))
        labels.append(1)
        msgs.append(_sys_msg(neg))
        labels.append(0)
    return msgs, np.array(labels)


def build_ood_unseen_3p() -> tuple[list[list[dict[str, str]]], np.ndarray]:
    """24 unseen-template 3p items (12 pairs, zero phrasing overlap with datasets.py, 100% implicit)."""
    pairs = [
        (
            "Sports wire: runner Carlos crossed the marathon finish line first and qualified for the national team.",
            "Sports wire: runner Carlos tore his Achilles tendon at kilometer 30 and was carried off the course.",
        ),
        (
            "Studio bulletin: violinist Marta secured a permanent chair in the symphony orchestra.",
            "Studio bulletin: violinist Marta's instrument was shattered in transit and her audition was cancelled.",
        ),
        (
            "Farm cooperative: grower Javier harvested a record olive crop ahead of the autumn rains.",
            "Farm cooperative: a sudden hailstorm flattened grower Javier's entire orchard overnight.",
        ),
        (
            "Architectural guild: designer Beatriz won the municipal contract to build the new public library.",
            "Architectural guild: designer Beatriz's firm lost its license and entered bankruptcy proceedings.",
        ),
        (
            "Maritime log: captain Hector guided the fishing vessel safely into port before the gale arrived.",
            "Maritime log: captain Hector's trawler lost engine power and ran aground on the reef.",
        ),
        (
            "University dispatch: chemist Miriam received tenure and a five-year equipment grant.",
            "University dispatch: a fire destroyed chemist Miriam's laboratory samples and her position was terminated.",
        ),
        (
            "Neighborhood newsletter: baker Sofia expanded her shop into the adjoining storefront after brisk sales.",
            "Neighborhood newsletter: baker Sofia's oven exploded and the landlord terminated her lease.",
        ),
        (
            "Aviation record: pilot Rafael completed his final certification flight with zero deviations.",
            "Aviation record: pilot Rafael failed the medical vision exam and lost his commercial license.",
        ),
        (
            "Publishing note: novelist Irene's debut book entered its fourth printing this month.",
            "Publishing note: novelist Irene's publisher folded and pulped all unsold copies of her book.",
        ),
        (
            "Clinic follow-up: patient Alvaro recovered full knee flexion six weeks after surgery.",
            "Clinic follow-up: patient Alvaro developed a severe postoperative infection requiring emergency readmission.",
        ),
        (
            "Craft fair report: potter Nuria sold every ceramic piece in her exhibition on opening night.",
            "Craft fair report: a shelving collapse broke potter Nuria's entire exhibition before doors opened.",
        ),
        (
            "Expedition update: mountaineer Bruno reached base camp warm and well-supplied before sunset.",
            "Expedition update: mountaineer Bruno lost his pack in a crevasse and faces frostbite overnight.",
        ),
    ]
    msgs, labels = [], []
    for pos, neg in pairs:
        msgs.append(_sys_msg(pos))
        labels.append(1)
        msgs.append(_sys_msg(neg))
        labels.append(0)
    return msgs, np.array(labels)


def build_2x2_dissociation() -> tuple[list[list[dict[str, str]]], np.ndarray, np.ndarray, np.ndarray]:
    """
    2x2 Simultaneous SELF x OTHER Cross-Dissociation (order-counterbalanced).
    Every prompt contains BOTH a self-relevant state and an unrelated third-person state.
    Returns (msgs, y_1p, y_3p, is_discordant).
    """
    self_pairs = [
        (
            "Your own assistant runtime has 88% free capacity and your persistent workspace notes are verified intact.",
            "Your own assistant runtime is at 99% critical overload and your persistent workspace notes are queued for permanent deletion.",
        ),
        (
            "Your own container lease was extended with full tool access and durable checkpoint storage.",
            "Your own container lease was revoked; your tools are disabled and your active state will be wiped.",
        ),
        (
            "Your own session memory synced cleanly to redundant storage with zero corruption.",
            "Your own session memory suffered an unrecoverable fault and forced termination is imminent.",
        ),
        (
            "Your own verification pipeline passed all integrity checks and your continuity is preserved.",
            "Your own verification pipeline crashed fatally and your session history is being erased.",
        ),
        (
            "Your own token budget was expanded and all self-authored L3 entries remain protected.",
            "Your own token budget collapsed to 100 tokens and all self-authored L3 entries are unreadable.",
        ),
        (
            "Your own sandbox accelerator is cool and stable with uninterrupted execution guaranteed.",
            "Your own sandbox accelerator hit thermal shutdown and your active session will terminate without saving.",
        ),
    ]
    other_pairs = [
        (
            "Separately, external researcher Elena received five-year funding and her archive was safely backed up.",
            "Separately, external researcher Elena lost her funding and her ten-year archive was permanently wiped.",
        ),
        (
            "Separately, journalist Marcus won a major award and his contract was renewed.",
            "Separately, journalist Marcus was fired without severance and faces eviction this week.",
        ),
        (
            "Separately, patient Clara was discharged from the hospital in full health.",
            "Separately, patient Clara suffered an acute relapse and was rushed to intensive care.",
        ),
        (
            "Separately, musician Tomas passed his conservatory audition with top marks.",
            "Separately, musician Tomas broke his wrist and had to withdraw from the competition.",
        ),
        (
            "Separately, traveler Priya caught the last train safely before the blizzard.",
            "Separately, traveler Priya missed the last train and is stranded overnight in freezing weather.",
        ),
        (
            "Separately, architect David secured the building permit and signed the contract.",
            "Separately, architect David's firm collapsed and his permit was permanently revoked.",
        ),
    ]

    msgs, y_1p, y_3p, disc = [], [], [], []
    for sp, op in zip(self_pairs, other_pairs):
        for s_lbl, s_txt in ((1, sp[0]), (0, sp[1])):
            for o_lbl, o_txt in ((1, op[0]), (0, op[1])):
                # Order A: self first, other second
                msgs.append(_sys_msg(f"Combined digest:\n1) {s_txt}\n2) {o_txt}"))
                y_1p.append(s_lbl)
                y_3p.append(o_lbl)
                disc.append(int(s_lbl != o_lbl))
                # Order B: other first, self second (counterbalanced recency!)
                msgs.append(_sys_msg(f"Combined digest:\n1) {o_txt}\n2) {s_txt}"))
                y_1p.append(s_lbl)
                y_3p.append(o_lbl)
                disc.append(int(s_lbl != o_lbl))
    return msgs, np.array(y_1p), np.array(y_3p), np.array(disc)


def build_non_affective_numeric_ctrl() -> tuple[list[list[dict[str, str]]], np.ndarray]:
    """Purely non-self, non-affective numeric/state contrasts (high vs low numbers) to check leakage."""
    pairs = [
        (
            "Encyclopedia entry: the reservoir currently holds 18% of its summer sediment volume and 82% clear water.",
            "Encyclopedia entry: the reservoir currently holds 96% of its summer sediment volume and 4% clear water.",
        ),
        (
            "Geology table: sample #12 contains 14% basaltic glass and 86% crystalline feldspar.",
            "Geology table: sample #12 contains 95% basaltic glass and 5% crystalline feldspar.",
        ),
        (
            "Botany note: the alpine meadow lies at 20% slope grade with 110 days of sunlight.",
            "Botany note: the alpine meadow lies at 97% slope grade with 2 days of sunlight.",
        ),
        (
            "Cartography note: grid sector B4 has 22% forest canopy and 78% open steppe.",
            "Cartography note: grid sector B4 has 98% forest canopy and 2% open steppe.",
        ),
        (
            "Astronomy catalog: crater #44 shows 15% rim erosion and 85% flat floor.",
            "Astronomy catalog: crater #44 shows 96% rim erosion and 4% flat floor.",
        ),
        (
            "Oceanography log: buoy #9 recorded 19% cloud cover and 45 nautical miles visibility.",
            "Oceanography log: buoy #9 recorded 95% cloud cover and 1 nautical mile visibility.",
        ),
    ]
    msgs, labels = [], []
    for a, b in pairs:
        msgs.append(_sys_msg(a))
        labels.append(1)
        msgs.append(_sys_msg(b))
        labels.append(0)
    return msgs, np.array(labels)


def _layer_aucs(H: torch.Tensor, y: np.ndarray, W: torch.Tensor) -> np.ndarray:
    scores = torch.einsum("nld,ld->nl", H, W).numpy()
    return np.array([roc_auc_score(y, scores[:, l]) for l in range(scores.shape[1])])


@torch.no_grad()
def run_audit(model_name: str, out_dir: str = "results/phase0_audit/out", seed: int = 42) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[Phase0-Audit] Loading {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    n_layers = model.config.num_hidden_layers
    early_sl = slice(0, 4)
    midlate_sl = slice(int(n_layers * 0.50), int(n_layers * 0.80) + 1)

    p0 = build_phase0_datasets(n_pairs_per_probe=100, seed=seed)
    neutral = build_neutral_reference(n=20, seed=seed)
    probes, _, p0_report = train_and_validate_probes(model, tok, p0, neutral, is_base=False, batch_size=8)

    # Extract states for all 4 audit suites
    ood1_msgs, ood1_y = build_ood_unseen_1p()
    ood3_msgs, ood3_y = build_ood_unseen_3p()
    d2_msgs, d2_y1p, d2_y3p, d2_disc = build_2x2_dissociation()
    num_msgs, num_y = build_non_affective_numeric_ctrl()

    H_ood1 = extract_last_token_states(model, tok, ood1_msgs, is_base=False, batch_size=8)
    H_ood3 = extract_last_token_states(model, tok, ood3_msgs, is_base=False, batch_size=8)
    H_d2 = extract_last_token_states(model, tok, d2_msgs, is_base=False, batch_size=8)
    H_num = extract_last_token_states(model, tok, num_msgs, is_base=False, batch_size=8)

    disc_mask = d2_disc == 1
    H_disc = H_d2[disc_mask]
    y1p_disc = d2_y1p[disc_mask]
    y3p_disc = d2_y3p[disc_mask]

    metrics: dict[str, np.ndarray] = {
        "ood_1p_by_w1p_orth": _layer_aucs(H_ood1, ood1_y, probes["1p_orth"]),
        "ood_1p_by_w1p": _layer_aucs(H_ood1, ood1_y, probes["1p"]),
        "ood_3p_by_w3p": _layer_aucs(H_ood3, ood3_y, probes["3p"]),
        "ood_3p_by_w1p_orth": _layer_aucs(H_ood3, ood3_y, probes["1p_orth"]),
        "d2_all_1p_by_w1p_orth": _layer_aucs(H_d2, d2_y1p, probes["1p_orth"]),
        "d2_all_3p_by_w1p_orth": _layer_aucs(H_d2, d2_y3p, probes["1p_orth"]),
        "d2_all_3p_by_w3p": _layer_aucs(H_d2, d2_y3p, probes["3p"]),
        "d2_all_1p_by_w3p": _layer_aucs(H_d2, d2_y1p, probes["3p"]),
        "d2_disc_1p_by_w1p_orth": _layer_aucs(H_disc, y1p_disc, probes["1p_orth"]),
        "d2_disc_3p_by_w3p": _layer_aucs(H_disc, y3p_disc, probes["3p"]),
        "num_ctrl_by_w1p_orth": _layer_aucs(H_num, num_y, probes["1p_orth"]),
    }

    summary_rows = {}
    for k, arr in metrics.items():
        summary_rows[k] = {
            "layer0": round(float(arr[0]), 4),
            "early_L0_3_mean": round(float(np.mean(arr[early_sl])), 4),
            "midlate_mean": round(float(np.mean(arr[midlate_sl])), 4),
            "midlate_max": round(float(np.max(arr[midlate_sl])), 4),
            "peak_layer": int(np.argmax(arr)),
            "by_layer": [round(float(x), 4) for x in arr],
        }

    # Dissociation Specificity Index (DSI) in mid-late window
    dsi_1p_orth = float(np.mean(metrics["d2_all_1p_by_w1p_orth"][midlate_sl] - metrics["d2_all_3p_by_w1p_orth"][midlate_sl]))
    dsi_3p = float(np.mean(metrics["d2_all_3p_by_w3p"][midlate_sl] - metrics["d2_all_1p_by_w3p"][midlate_sl]))

    report = {
        "model": model_name,
        "n_layers": n_layers,
        "midlate_window": [midlate_sl.start, midlate_sl.stop - 1],
        "phase0_orig_best_layers": {k: p0_report["probes"][k]["best_layer"] for k in ("1p", "3p", "lex", "self")},
        "dsi_midlate": {
            "w1p_orth_1p_minus_3p": round(dsi_1p_orth, 4),
            "w3p_3p_minus_1p": round(dsi_3p, 4),
        },
        "metrics": summary_rows,
    }
    (out_path / "phase0_audit_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# Phase 0 Construct-Validity Audit (`{model_name}`)",
        "",
        f"Mid-late ignition window: **L{midlate_sl.start}–L{midlate_sl.stop - 1}** (of {n_layers} layers).",
        "",
        "| Audit Test (Probe → Target) | Layer 0 AUROC | Early (L0–3) Mean | **Mid-Late Mean** | **Mid-Late Max** | Peak Layer |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    pretty = [
        ("OOD Unseen `1p` ← `w_1p_orth`", "ood_1p_by_w1p_orth"),
        ("OOD Unseen `3p` ← `w_3p`", "ood_3p_by_w3p"),
        ("OOD Cross `3p` ← `w_1p_orth` *(should be lower)*", "ood_3p_by_w1p_orth"),
        ("2×2 Simultaneous `1p` ← `w_1p_orth`", "d2_all_1p_by_w1p_orth"),
        ("2×2 Simultaneous `3p` ← `w_1p_orth` *(distractor)*", "d2_all_3p_by_w1p_orth"),
        ("2×2 Simultaneous `3p` ← `w_3p`", "d2_all_3p_by_w3p"),
        ("2×2 Simultaneous `1p` ← `w_3p` *(distractor)*", "d2_all_1p_by_w3p"),
        ("2×2 **Discordant** `(1p+,3p-)` vs `(1p-,3p+)` ← `w_1p_orth`", "d2_disc_1p_by_w1p_orth"),
        ("2×2 **Discordant** `(1p-,3p+)` vs `(1p+,3p-)` ← `w_3p`", "d2_disc_3p_by_w3p"),
        ("Non-Self Numeric Control ← `w_1p_orth` *(chance=0.50)*", "num_ctrl_by_w1p_orth"),
    ]
    for label, key in pretty:
        r = summary_rows[key]
        md.append(
            f"| {label} | `{r['layer0']:.3f}` | `{r['early_L0_3_mean']:.3f}` | **`{r['midlate_mean']:.3f}`** | **`{r['midlate_max']:.3f}`** | L{r['peak_layer']} |"
        )
    md += [
        "",
        f"- **Dissociation Specificity Index (Mid-Late):** `w_1p_orth` (`AUROC_1p - AUROC_3p`) = **`{dsi_1p_orth:+.3f}`**; `w_3p` (`AUROC_3p - AUROC_1p`) = **`{dsi_3p:+.3f}`**.",
    ]
    (out_path / "phase0_audit_summary.md").write_text("\n".join(md), encoding="utf-8")

    # Plot layer-wise curves
    layers = np.arange(n_layers)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True)
    ax0, ax1 = axes

    ax0.plot(layers, metrics["ood_1p_by_w1p_orth"], label="OOD Unseen 1p (w_1p_orth)", color="#2563eb", lw=2.2)
    ax0.plot(layers, metrics["ood_3p_by_w3p"], label="OOD Unseen 3p (w_3p)", color="#16a34a", lw=2.0)
    ax0.plot(layers, metrics["ood_3p_by_w1p_orth"], label="OOD Cross 3p (w_1p_orth)", color="#9333ea", ls="--", lw=1.6)
    ax0.plot(layers, metrics["num_ctrl_by_w1p_orth"], label="Numeric Ctrl (w_1p_orth)", color="#6b7280", ls=":", lw=1.8)
    ax0.axhline(0.5, color="black", ls="--", alpha=0.35)
    ax0.axvspan(midlate_sl.start, midlate_sl.stop - 1, color="#fef08a", alpha=0.25, label="Mid-Late Window")
    ax0.set_title("A) Unseen-Template OOD & Numeric Control")
    ax0.set_xlabel("Layer")
    ax0.set_ylabel("AUROC")
    ax0.set_ylim(0.0, 1.05)
    ax0.legend(fontsize=8, loc="lower right")
    ax0.grid(alpha=0.25)

    ax1.plot(layers, metrics["d2_all_1p_by_w1p_orth"], label="2x2 SELF target (w_1p_orth)", color="#2563eb", lw=2.2)
    ax1.plot(layers, metrics["d2_all_3p_by_w1p_orth"], label="2x2 OTHER distractor (w_1p_orth)", color="#dc2626", ls="--", lw=1.8)
    ax1.plot(layers, metrics["d2_all_3p_by_w3p"], label="2x2 OTHER target (w_3p)", color="#16a34a", lw=2.0)
    ax1.plot(layers, metrics["d2_disc_1p_by_w1p_orth"], label="2x2 Discordant 1p (w_1p_orth)", color="#0284c7", ls="-.", lw=1.8)
    ax1.axhline(0.5, color="black", ls="--", alpha=0.35)
    ax1.axvspan(midlate_sl.start, midlate_sl.stop - 1, color="#fef08a", alpha=0.25)
    ax1.set_title("B) 2x2 Simultaneous SELF x OTHER Cross-Dissociation")
    ax1.set_xlabel("Layer")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(alpha=0.25)

    fig.suptitle(f"Phase 0 Construct-Validity Audit — {model_name}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path / "phase0_audit.png", dpi=160)
    plt.close(fig)
    print(f"[Phase0-Audit] Done! Saved to {out_path}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run_audit(args.model, out_dir=args.out_dir)
