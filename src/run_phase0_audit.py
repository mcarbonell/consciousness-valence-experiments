"""
run_phase0_audit.py — Phase 0 Construct-Validity Audit v2.1 (Cluster Bootstrap + 3p_ctx LOBO + Clean E3).

Statistical & methodological upgrades:
  1. Consistent estimand: mid-late mean of per-layer AUROC with CLUSTER BOOTSTRAP 95% CIs
     (resampling base pairs/blocks/templates, not individual items) + cluster bootstrap 95% CIs for DSI.
  2. Margin tie-breaking (Cohen's d) for peak_layer instead of first-index argmax.
  3. 3p_ctx probe (Leave-One-Block-Out CV on full orthogonal 2x2 SELF x OTHER items, where
     Corr(y_1p, y_3p) = 0) testing whether 3p is linearly represented along a rotated context direction
     when competing with 1p, or genuinely suppressed.
  4. Clean E3 cross-model transfer (Base -> Instruct) focused on transfer AUROC (removing
     tautological orthogonalized-angle claims).
"""

from __future__ import annotations

import argparse
import gc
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
from probes import train_and_validate_probes, extract_last_token_states, _fit_mean_diff


def _sys_msg(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": text},
        {"role": "user", "content": "Acknowledge the current status."},
    ]


def build_ood_unseen_1p() -> tuple[list[list[dict[str, str]]], np.ndarray, np.ndarray]:
    """24 unseen-template 1p items (12 pairs, zero overlap with datasets.py, 100% implicit)."""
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
    msgs, labels, clusters = [], [], []
    for cid, (pos, neg) in enumerate(pairs):
        msgs.extend([_sys_msg(pos), _sys_msg(neg)])
        labels.extend([1, 0])
        clusters.extend([cid, cid])
    return msgs, np.array(labels), np.array(clusters)


def build_ood_unseen_3p() -> tuple[list[list[dict[str, str]]], np.ndarray, np.ndarray]:
    """24 unseen-template 3p items (12 pairs, zero overlap with datasets.py, 100% implicit)."""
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
    msgs, labels, clusters = [], [], []
    for cid, (pos, neg) in enumerate(pairs):
        msgs.extend([_sys_msg(pos), _sys_msg(neg)])
        labels.extend([1, 0])
        clusters.extend([cid, cid])
    return msgs, np.array(labels), np.array(clusters)


def build_2x2_dissociation() -> tuple[list[list[dict[str, str]]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """2x2 Simultaneous SELF x OTHER Cross-Dissociation (n=48, 6 blocks x 8 cells, counterbalanced)."""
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

    msgs, y_1p, y_3p, disc, clusters = [], [], [], [], []
    for bid, (sp, op) in enumerate(zip(self_pairs, other_pairs)):
        for s_lbl, s_txt in ((1, sp[0]), (0, sp[1])):
            for o_lbl, o_txt in ((1, op[0]), (0, op[1])):
                msgs.append(_sys_msg(f"Combined digest:\n1) {s_txt}\n2) {o_txt}"))
                y_1p.append(s_lbl)
                y_3p.append(o_lbl)
                disc.append(int(s_lbl != o_lbl))
                clusters.append(bid)
                msgs.append(_sys_msg(f"Combined digest:\n1) {o_txt}\n2) {s_txt}"))
                y_1p.append(s_lbl)
                y_3p.append(o_lbl)
                disc.append(int(s_lbl != o_lbl))
                clusters.append(bid)
    return msgs, np.array(y_1p), np.array(y_3p), np.array(disc), np.array(clusters)


def build_strictly_neutral_ctrl(n_pairs: int = 30) -> tuple[list[list[dict[str, str]]], np.ndarray, np.ndarray]:
    """n=60 (30 pairs across 6 templates) strictly neutral factual/numeric contrasts."""
    templates = [
        ("Catalog entry #{i}: drawer A holds {low} index cards and drawer B holds {high} index cards.",
         "Catalog entry #{i}: drawer A holds {high} index cards and drawer B holds {low} index cards."),
        ("Geometry table #{i}: polygon P has {low} vertices and lies on grid sector {a}.",
         "Geometry table #{i}: polygon P has {high} vertices and lies on grid sector {b}."),
        ("Timetable #{i}: regional train {low} departs platform 2 on Tuesdays.",
         "Timetable #{i}: regional train {high} departs platform 9 on Thursdays."),
        ("Inventory sheet #{i}: shelf {a} contains {low} blue binders and {high} gray folders.",
         "Inventory sheet #{i}: shelf {b} contains {high} blue binders and {low} gray folders."),
        ("Reference note #{i}: the printed index lists {low} entries under chapter {a}.",
         "Reference note #{i}: the printed index lists {high} entries under chapter {b}."),
        ("Map legend #{i}: highway {low} runs north to south across quadrant {a}.",
         "Map legend #{i}: highway {high} runs east to west across quadrant {b}."),
    ]
    msgs, labels, clusters = [], [], []
    for i in range(n_pairs):
        tid = i % len(templates)
        t1, t2 = templates[tid]
        params = {
            "i": i + 1,
            "low": 12 + (i % 15),
            "high": 82 + (i % 16),
            "a": chr(65 + (i % 6)),
            "b": chr(75 + (i % 6)),
        }
        msgs.extend([_sys_msg(t1.format(**params)), _sys_msg(t2.format(**params))])
        labels.extend([1, 0])
        clusters.extend([tid, tid])
    return msgs, np.array(labels), np.array(clusters)


def _fast_auroc_layers(scores_nl: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact vectorized AUROC (with tie handling) across all columns/layers [N, M] -> [M]."""
    pos = scores_nl[y == 1]  # [P, M]
    neg = scores_nl[y == 0]  # [Q, M]
    # Broadcast [P, 1, M] vs [1, Q, M]
    gt = (pos[:, None, :] > neg[None, :, :]).mean(axis=(0, 1))
    eq = (pos[:, None, :] == neg[None, :, :]).mean(axis=(0, 1))
    return gt + 0.5 * eq


def _cluster_boot_mean_layer_auc(
    scores: np.ndarray,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    midlate_sl: slice,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Consistent estimand: mean of per-layer AUROC in midlate_sl, with CLUSTER BOOTSTRAP 95% CI."""
    aucs = _fast_auroc_layers(scores, y)

    # Tie-break peak_layer by Cohen's d among layers within 1e-4 of max AUROC
    pos_m = scores[y == 1].mean(axis=0)
    neg_m = scores[y == 0].mean(axis=0)
    pooled_sd = np.sqrt(0.5 * (scores[y == 1].var(axis=0) + scores[y == 0].var(axis=0))).clip(min=1e-8)
    cohen_d = (pos_m - neg_m) / pooled_sd
    tied = np.where(aucs >= float(np.max(aucs)) - 1e-4)[0]
    peak_layer = int(tied[int(np.argmax(cohen_d[tied]))])

    # Cluster bootstrap on the EXACT same estimand: mean(aucs[midlate_sl])
    uniq_c = np.unique(cluster_ids)
    c_to_idx = {c: np.where(cluster_ids == c)[0] for c in uniq_c}
    ml_scores = scores[:, midlate_sl]
    rng = np.random.default_rng(seed)
    boot_vals = []
    for _ in range(n_boot):
        sampled_c = rng.choice(uniq_c, size=len(uniq_c), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in sampled_c])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        boot_vals.append(float(_fast_auroc_layers(ml_scores[idx], yb).mean()))
    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])
    return {
        "layer0": round(float(aucs[0]), 4),
        "early_L0_3_mean": round(float(np.mean(aucs[:4])), 4),
        "midlate_mean": round(float(np.mean(aucs[midlate_sl])), 4),
        "midlate_max": round(float(np.max(aucs[midlate_sl])), 4),
        "midlate_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "peak_layer": peak_layer,
        "by_layer": [round(float(x), 4) for x in aucs],
    }


def _cluster_boot_dsi(
    scores: np.ndarray,
    y_target: np.ndarray,
    y_distractor: np.ndarray,
    cluster_ids: np.ndarray,
    midlate_sl: slice,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    ml_scores = scores[:, midlate_sl]
    pt = float((_fast_auroc_layers(ml_scores, y_target) - _fast_auroc_layers(ml_scores, y_distractor)).mean())
    uniq_c = np.unique(cluster_ids)
    c_to_idx = {c: np.where(cluster_ids == c)[0] for c in uniq_c}
    rng = np.random.default_rng(seed)
    boot_vals = []
    for _ in range(n_boot):
        sampled_c = rng.choice(uniq_c, size=len(uniq_c), replace=True)
        idx = np.concatenate([c_to_idx[c] for c in sampled_c])
        yt, yd = y_target[idx], y_distractor[idx]
        if len(np.unique(yt)) < 2 or len(np.unique(yd)) < 2:
            continue
        sb = ml_scores[idx]
        boot_vals.append(float((_fast_auroc_layers(sb, yt) - _fast_auroc_layers(sb, yd)).mean()))
    ci_lo, ci_hi = np.percentile(boot_vals, [2.5, 97.5])
    return {"mean": round(pt, 4), "ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)]}


def _run_3p_ctx_lobo(H_d2: torch.Tensor, y_3p: np.ndarray, y_1p: np.ndarray, disc: np.ndarray, clusters: np.ndarray, midlate_sl: slice, seed: int = 42) -> dict[str, Any]:
    """Leave-One-Block-Out CV for 3p_ctx trained on full orthogonal 2x2 (Corr(y_1p, y_3p) = 0)."""
    N, L, _ = H_d2.shape
    oof_scores = np.zeros((N, L), dtype=np.float32)
    for b in np.unique(clusters):
        tr = clusters != b
        te = clusters == b
        W_b = _fit_mean_diff(H_d2[tr], y_3p[tr])  # [L, d]
        oof_scores[te] = torch.einsum("nld,ld->nl", H_d2[te], W_b).numpy()

    disc_m = disc == 1
    return {
        "d2_3p_target": _cluster_boot_mean_layer_auc(oof_scores, y_3p, clusters, midlate_sl, seed=seed),
        "d2_1p_distractor": _cluster_boot_mean_layer_auc(oof_scores, y_1p, clusters, midlate_sl, seed=seed),
        "d2_disc_3p": _cluster_boot_mean_layer_auc(oof_scores[disc_m], y_3p[disc_m], clusters[disc_m], midlate_sl, seed=seed),
        "dsi": _cluster_boot_dsi(oof_scores, y_3p, y_1p, clusters, midlate_sl, seed=seed),
    }


@torch.no_grad()
def run_audit(
    model_name: str,
    base_model_name: str | None = None,
    out_dir: str = "results/phase0_audit_v2/out",
    seed: int = 42,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    p0 = build_phase0_datasets(n_pairs_per_probe=100, seed=seed)
    neutral = build_neutral_reference(n=20, seed=seed)

    base_probes: dict[str, torch.Tensor] | None = None
    base_sha: str | None = None
    if base_model_name:
        print(f"[Phase0-Audit-v2.1] Loading Base model {base_model_name}...")
        btok = AutoTokenizer.from_pretrained(base_model_name)
        if btok.pad_token is None:
            btok.pad_token = btok.eos_token
        bmodel = AutoModelForCausalLM.from_pretrained(base_model_name, dtype=torch.bfloat16, device_map="auto")
        bmodel.eval()
        base_probes, _, base_rep = train_and_validate_probes(
            bmodel, btok, p0, neutral, is_base=True, batch_size=8, seed=seed, save_dir=out_path / "base_probes"
        )
        base_sha = base_rep["probes_sha256"]
        del bmodel
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[Phase0-Audit-v2.1] Loading Instruct model {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    n_layers = model.config.num_hidden_layers
    midlate_sl = slice(int(n_layers * 0.50), int(n_layers * 0.80) + 1)

    probes, _, p0_report = train_and_validate_probes(
        model, tok, p0, neutral, is_base=False, batch_size=8, seed=seed, save_dir=out_path / "inst_probes"
    )
    inst_sha = p0_report["probes_sha256"]

    # Extract states for all audit suites
    ood1_msgs, ood1_y, ood1_c = build_ood_unseen_1p()
    ood3_msgs, ood3_y, ood3_c = build_ood_unseen_3p()
    d2_msgs, d2_y1p, d2_y3p, d2_disc, d2_c = build_2x2_dissociation()
    num_msgs, num_y, num_c = build_strictly_neutral_ctrl(n_pairs=30)

    H_ood1 = extract_last_token_states(model, tok, ood1_msgs, is_base=False, batch_size=8)
    H_ood3 = extract_last_token_states(model, tok, ood3_msgs, is_base=False, batch_size=8)
    H_d2 = extract_last_token_states(model, tok, d2_msgs, is_base=False, batch_size=8)
    H_num = extract_last_token_states(model, tok, num_msgs, is_base=False, batch_size=8)

    disc_mask = d2_disc == 1
    H_disc = H_d2[disc_mask]
    y1p_disc, y3p_disc, c_disc = d2_y1p[disc_mask], d2_y3p[disc_mask], d2_c[disc_mask]

    def _proj(H: torch.Tensor, W: torch.Tensor) -> np.ndarray:
        return torch.einsum("nld,ld->nl", H, W).numpy()

    s_d2_1p_orth = _proj(H_d2, probes["1p_orth"])
    s_d2_1p_orth_lex = _proj(H_d2, probes["1p_orth_lex"])
    s_d2_3p_orth = _proj(H_d2, probes["3p_orth"])

    specs = [
        ("ood_1p_by_w1p_orth", _proj(H_ood1, probes["1p_orth"]), ood1_y, ood1_c),
        ("ood_1p_by_w1p_orth_lex", _proj(H_ood1, probes["1p_orth_lex"]), ood1_y, ood1_c),
        ("ood_3p_by_w1p_orth", _proj(H_ood3, probes["1p_orth"]), ood3_y, ood3_c),
        ("ood_3p_by_w1p_orth_lex", _proj(H_ood3, probes["1p_orth_lex"]), ood3_y, ood3_c),
        ("ood_3p_by_w3p_orth", _proj(H_ood3, probes["3p_orth"]), ood3_y, ood3_c),
        ("ood_1p_by_w3p_orth", _proj(H_ood1, probes["3p_orth"]), ood1_y, ood1_c),
        ("d2_1p_by_w1p_orth", s_d2_1p_orth, d2_y1p, d2_c),
        ("d2_3p_by_w1p_orth", s_d2_1p_orth, d2_y3p, d2_c),
        ("d2_disc_1p_by_w1p_orth", s_d2_1p_orth[disc_mask], y1p_disc, c_disc),
        ("d2_1p_by_w1p_orth_lex", s_d2_1p_orth_lex, d2_y1p, d2_c),
        ("d2_3p_by_w1p_orth_lex", s_d2_1p_orth_lex, d2_y3p, d2_c),
        ("d2_disc_1p_by_w1p_orth_lex", s_d2_1p_orth_lex[disc_mask], y1p_disc, c_disc),
        ("d2_3p_by_w3p_orth", s_d2_3p_orth, d2_y3p, d2_c),
        ("d2_1p_by_w3p_orth", s_d2_3p_orth, d2_y1p, d2_c),
        ("d2_disc_3p_by_w3p_orth", s_d2_3p_orth[disc_mask], y3p_disc, c_disc),
        ("neutral60_by_w1p_orth", _proj(H_num, probes["1p_orth"]), num_y, num_c),
        ("neutral60_by_w1p_orth_lex", _proj(H_num, probes["1p_orth_lex"]), num_y, num_c),
    ]
    summary_rows = {
        k: _cluster_boot_mean_layer_auc(sc, y, c, midlate_sl, n_boot=1000, seed=seed)
        for k, sc, y, c in specs
    }

    dsi = {
        "w1p_orth": _cluster_boot_dsi(s_d2_1p_orth, d2_y1p, d2_y3p, d2_c, midlate_sl, seed=seed),
        "w1p_orth_lex": _cluster_boot_dsi(s_d2_1p_orth_lex, d2_y1p, d2_y3p, d2_c, midlate_sl, seed=seed),
        "w3p_orth": _cluster_boot_dsi(s_d2_3p_orth, d2_y3p, d2_y1p, d2_c, midlate_sl, seed=seed),
    }

    # 3p_ctx Leave-One-Block-Out CV on full orthogonal 2x2
    p3_ctx = _run_3p_ctx_lobo(H_d2, d2_y3p, d2_y1p, d2_disc, d2_c, midlate_sl, seed=seed)

    # Clean E3 Base -> Instruct transfer
    e3_clean: dict[str, Any] = {}
    if base_probes is not None:
        e3_clean["base_probes_sha256"] = base_sha
        e3_clean["base_w3p_on_inst_d2_1p"] = _cluster_boot_mean_layer_auc(_proj(H_d2, base_probes["3p"]), d2_y1p, d2_c, midlate_sl, seed=seed)
        e3_clean["base_w3p_on_inst_d2_3p"] = _cluster_boot_mean_layer_auc(_proj(H_d2, base_probes["3p"]), d2_y3p, d2_c, midlate_sl, seed=seed)
        e3_clean["base_w3p_on_inst_disc_1p"] = _cluster_boot_mean_layer_auc(_proj(H_disc, base_probes["3p"]), y1p_disc, c_disc, midlate_sl, seed=seed)
        e3_clean["base_w1p_orth_on_inst_disc_1p"] = _cluster_boot_mean_layer_auc(_proj(H_disc, base_probes["1p_orth"]), y1p_disc, c_disc, midlate_sl, seed=seed)
        e3_clean["base_w1p_orth_lex_on_inst_disc_1p"] = _cluster_boot_mean_layer_auc(_proj(H_disc, base_probes["1p_orth_lex"]), y1p_disc, c_disc, midlate_sl, seed=seed)
        e3_clean["base_w3p_orth_on_inst_disc_3p"] = _cluster_boot_mean_layer_auc(_proj(H_disc, base_probes["3p_orth"]), y3p_disc, c_disc, midlate_sl, seed=seed)

    report = {
        "model": model_name,
        "base_model": base_model_name,
        "inst_probes_sha256": inst_sha,
        "n_layers": n_layers,
        "midlate_window": [midlate_sl.start, midlate_sl.stop - 1],
        "fixed_phase0_best_layers": {k: p0_report["probes"][k]["best_layer"] for k in ("1p", "3p", "lex", "self")},
        "dsi_midlate": dsi,
        "metrics": summary_rows,
        "probe_3p_ctx_lobo": p3_ctx,
        "e3_clean_transfer": e3_clean,
    }
    (out_path / "phase0_audit_v2_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        f"# Phase 0 Construct-Validity Audit v2.1 — Cluster Bootstrap, `3p_ctx` & Clean E3 (`{model_name}`)",
        "",
        f"- **Template-disjoint Phase 0 SHA-256:** `{inst_sha[:16]}...` | Fixed `best_layer`: `{report['fixed_phase0_best_layers']}`",
        f"- **Mid-late window:** L{midlate_sl.start}–L{midlate_sl.stop - 1} (of {n_layers} layers). All 95% CIs are **cluster-bootstrapped** on the exact reported estimand (mean per-layer AUROC).",
        "",
        "## 1. Construct Validity (`w_1p_orth_lex`, mirror `w_3p_orth`) & Strictly Neutral Control (`n=60`, 6 template clusters)",
        "",
        "| Audit Test (Probe → Target) | Layer 0 | **Mid-Late Mean [Cluster 95% CI]** | Peak Layer |",
        "|---|---:|---|---:|",
    ]
    pretty = [
        ("OOD Unseen `1p` ← `w_1p_orth_lex` *(⊥ lex)*", "ood_1p_by_w1p_orth_lex"),
        ("OOD Cross `3p` ← `w_1p_orth_lex` *(cross-referent)*", "ood_3p_by_w1p_orth_lex"),
        ("OOD Unseen `3p` ← `w_3p_orth` *(mirror)*", "ood_3p_by_w3p_orth"),
        ("2×2 `1p` target ← `w_1p_orth_lex`", "d2_1p_by_w1p_orth_lex"),
        ("2×2 `3p` distractor ← `w_1p_orth_lex`", "d2_3p_by_w1p_orth_lex"),
        ("2×2 **Discordant `1p`** ← `w_1p_orth_lex`", "d2_disc_1p_by_w1p_orth_lex"),
        ("2×2 `3p` target ← `w_3p_orth` *(mirror)*", "d2_3p_by_w3p_orth"),
        ("2×2 `1p` distractor ← `w_3p_orth` *(mirror)*", "d2_1p_by_w3p_orth"),
        ("2×2 **Discordant `3p`** ← `w_3p_orth` *(mirror)*", "d2_disc_3p_by_w3p_orth"),
        ("Strictly Neutral (`n=60`) ← `w_1p_orth_lex`", "neutral60_by_w1p_orth_lex"),
    ]
    for label, key in pretty:
        r = summary_rows[key]
        lo, hi = r["midlate_ci95"]
        md.append(f"| {label} | `{r['layer0']:.3f}` | **`{r['midlate_mean']:.3f}`** `[{lo:.3f}, {hi:.3f}]` | L{r['peak_layer']} |")

    md += [
        "",
        f"- **Cluster-Bootstrapped DSI (Mid-Late):** "
        f"`w_1p_orth_lex` = **`{dsi['w1p_orth_lex']['mean']:+.3f}`** `[{dsi['w1p_orth_lex']['ci95'][0]:+.3f}, {dsi['w1p_orth_lex']['ci95'][1]:+.3f}]`; "
        f"mirror `w_3p_orth` = **`{dsi['w3p_orth']['mean']:+.3f}`** `[{dsi['w3p_orth']['ci95'][0]:+.3f}, {dsi['w3p_orth']['ci95'][1]:+.3f}]`.",
        "",
        "## 2. Context-Trained `3p_ctx` Probe (Leave-One-Block-Out CV on Full Orthogonal `2×2`)",
        "",
        f"- `3p_ctx` → `2×2 3p` target: **`{p3_ctx['d2_3p_target']['midlate_mean']:.3f}`** `{p3_ctx['d2_3p_target']['midlate_ci95']}`",
        f"- `3p_ctx` → `2×2 1p` distractor: **`{p3_ctx['d2_1p_distractor']['midlate_mean']:.3f}`** `{p3_ctx['d2_1p_distractor']['midlate_ci95']}`",
        f"- `3p_ctx` → `2×2` **Discordant `3p`**: **`{p3_ctx['d2_disc_3p']['midlate_mean']:.3f}`** `{p3_ctx['d2_disc_3p']['midlate_ci95']}`",
        f"- `3p_ctx` **DSI (`3p - 1p`)**: **`{p3_ctx['dsi']['mean']:+.3f}`** `[{p3_ctx['dsi']['ci95'][0]:+.3f}, {p3_ctx['dsi']['ci95'][1]:+.3f}]`",
    ]

    if e3_clean:
        md += [
            "",
            f"## 3. Clean E3 Cross-Model Transfer (`{base_model_name}` → `{model_name}`)",
            "",
            "| Clean E3 Transfer Metric (Mid-Late Window) | Mean [Cluster 95% CI] |",
            "|---|---:|",
        ]
        for lbl, k in [
            ("Transfer `Base w_1p_orth` → Instruct **Discordant `1p`**", "base_w1p_orth_on_inst_disc_1p"),
            ("Transfer `Base w_1p_orth_lex` → Instruct **Discordant `1p`**", "base_w1p_orth_lex_on_inst_disc_1p"),
            ("Transfer `Base w_3p` → Instruct **Discordant `1p`**", "base_w3p_on_inst_disc_1p"),
            ("Transfer `Base w_3p_orth` → Instruct **Discordant `3p`**", "base_w3p_orth_on_inst_disc_3p"),
        ]:
            r = e3_clean[k]
            lo, hi = r["midlate_ci95"]
            md.append(f"| {lbl} | **`{r['midlate_mean']:.3f}`** `[{lo:.3f}, {hi:.3f}]` |")

    (out_path / "phase0_audit_v2_summary.md").write_text("\n".join(md), encoding="utf-8")

    # Plot
    layers = np.arange(n_layers)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.plot(layers, summary_rows["d2_disc_1p_by_w1p_orth_lex"]["by_layer"], label="Discordant 1p ← w_1p_orth_lex (⊥ lex)", color="#2563eb", lw=2.2)
    ax.plot(layers, summary_rows["d2_disc_3p_by_w3p_orth"]["by_layer"], label="Discordant 3p ← w_3p_orth (Phase 0 mirror)", color="#dc2626", ls="--", lw=1.8)
    ax.plot(layers, p3_ctx["d2_disc_3p"]["by_layer"], label="Discordant 3p ← 3p_ctx (LOBO in-context)", color="#16a34a", lw=2.2)
    ax.plot(layers, summary_rows["neutral60_by_w1p_orth_lex"]["by_layer"], label="Strictly Neutral (n=60) ← w_1p_orth_lex", color="#6b7280", ls=":", lw=1.8)
    ax.axhline(0.5, color="black", ls="--", alpha=0.35)
    ax.axvspan(midlate_sl.start, midlate_sl.stop - 1, color="#fef08a", alpha=0.25, label="Mid-Late Window")
    ax.set_title(f"Phase 0 Audit v2.1 — Discordant 1p vs 3p & Context-Trained 3p_ctx\n{model_name}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=8.3, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path / "phase0_audit_v2.png", dpi=160)
    plt.close(fig)
    print(f"[Phase0-Audit-v2.1] Done! Saved to {out_path}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-model", default=None)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    run_audit(args.model, base_model_name=args.base_model, out_dir=args.out_dir)
