"""Final frozen one-shot evaluation on a single fresh unseen post-audit seed for both Pillar 1 and Pillar 2.

Includes:
- Pillar 1 evaluation on unseen seed 20261214 + paired bootstrap diffs + single-core latency
- Pillar 2 evaluation on unseen seed 20261214 + worst-subgroup FPR + hard-negative mix sweep + single-core latency
Zero hyperparameters or thresholds are tuned in this script.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.datasets import build_self_supervised_pairs
from boost_detection.evaluate import (
    _precision_at_prevalence,
    _recall_at_fpr,
    _stratified_bootstrap_ci,
    evaluate_detector,
    paired_bootstrap_comparison,
)
from boost_detection.model import (
    DiscontinuityBaseline,
    SelfSupervisedSwapVerifier,
    StatisticalAnomalyBaseline,
    precompute_account_windows,
)
from boost_detection.pillar2_graph import score_party_collusion, simulate_party_ecosystem
from boost_detection.schema import BoostArchetype
from boost_detection.simulator import simulate_corpus
from boost_detection.utb import UTBVerifier

FRESH_SEED = 20261214


def _run_pillar1_fresh() -> dict:
    train_accounts, _ = simulate_corpus(
        n_clean_train=300,
        n_eval_clean=0,
        n_eval_per_boost=0,
        n_matches=80,
        seed=42,
    )
    pair_ds = build_self_supervised_pairs(
        train_accounts,
        baseline_len=25,
        candidate_len=12,
        pairs_per_account=8,
        seed=42,
    )

    disc = DiscontinuityBaseline(baseline_len=25, candidate_len=12, stride=2)
    stat_base = StatisticalAnomalyBaseline(baseline_len=25, candidate_len=12, stride=2)
    logreg = SelfSupervisedSwapVerifier(
        model_type="logreg", baseline_len=25, candidate_len=12, stride=2
    ).fit(pair_ds)
    xgb = SelfSupervisedSwapVerifier(
        model_type="xgboost", baseline_len=25, candidate_len=12, stride=2
    ).fit(pair_ds)
    utb = UTBVerifier(
        baseline_len=25, candidate_len=12, stride=2, n_cv_splits=3, random_state=42
    ).fit(pair_ds, train_accounts=train_accounts)

    _, eval_accounts = simulate_corpus(
        n_clean_train=0,
        n_eval_clean=160,
        n_eval_per_boost=45,
        n_matches=80,
        seed=FRESH_SEED,
    )

    # Single-core end-to-end UTB inference latency (precompute + UTB scan)
    # Warm up 5 accounts first so timing reflects steady-state scoring, not lazy imports
    for acct in eval_accounts[:5]:
        pw = precompute_account_windows(acct, baseline_len=25, candidate_len=12, stride=2)
        utb.scan_account(acct, pw)

    t0 = time.perf_counter()
    precomputed = {}
    utb_scans = []
    for acct in eval_accounts:
        pw = precompute_account_windows(acct, baseline_len=25, candidate_len=12, stride=2)
        precomputed[acct.account_id] = pw
        utb_scans.append(utb.scan_account(acct, pw))
    elapsed_s = time.perf_counter() - t0
    n_accts = len(eval_accounts)
    ms_per_acct = (elapsed_s / n_accts) * 1000.0
    accts_per_sec = n_accts / elapsed_s

    reports = [
        evaluate_detector(disc, eval_accounts, "DiscontinuityBaseline", precomputed),
        evaluate_detector(stat_base, eval_accounts, "StatisticalAnomalyBaseline", precomputed),
        evaluate_detector(logreg, eval_accounts, "SelfSupervisedLogReg", precomputed),
        evaluate_detector(xgb, eval_accounts, "UntunedXGBoost", precomputed),
        evaluate_detector(utb, eval_accounts, "UTB", precomputed),
    ]

    utb_rep = reports[-1]
    non_abs_mask = np.array([not s.abstained for s in utb_rep.scan_results], dtype=bool)
    y_true = np.array(
        [0 if a.eval_label.archetype == BoostArchetype.CLEAN else 1 for a in eval_accounts],
        dtype=np.int64,
    )[non_abs_mask]
    utb_scores = np.array([s.risk_score for s in utb_rep.scan_results], dtype=float)[non_abs_mask]

    print(f"\n=== Pillar 1 Fresh Unseen Seed ({FRESH_SEED}, evaluated once, 0 tuning) ===")
    print(
        f"Latency (single-core, precompute+scan, n={n_accts} x 80 matches): "
        f"{ms_per_acct:.2f} ms/account ({accts_per_sec:.1f} accounts/sec/core)"
    )
    for r in reports:
        r5 = [pt for pt in r.fpr_curve if abs(pt.fpr_target - 0.05) < 1e-6][0]
        print(
            f"  {r.detector_name:28s} | ROC {r.roc_auc_ci.fmt()} | "
            f"PR {r.pr_auc_ci.fmt()} | R@5% {r5.recall.fmt()}"
        )

    paired = {}
    print("  Paired Bootstrap Diffs vs UTB (n_boot=2000):")
    for r in reports[:-1]:
        other = np.array([s.risk_score for s in r.scan_results], dtype=float)[non_abs_mask]
        pd = paired_bootstrap_comparison(y_true, utb_scores, other, "UTB", r.detector_name, n_boot=2000, seed=42)
        print(
            f"    UTB - {r.detector_name:26s} | dROC {pd.delta_roc_auc.fmt()} (p={pd.roc_p_value:.4g}) | "
            f"dR@5% {pd.delta_recall_at_5pct_fpr.fmt()} (p={pd.r5_p_value:.4g})"
        )
        paired[r.detector_name] = {
            "delta_roc_auc": round(pd.delta_roc_auc.estimate, 4),
            "delta_roc_auc_ci95": [round(pd.delta_roc_auc.ci_low, 4), round(pd.delta_roc_auc.ci_high, 4)],
            "roc_p_value": round(pd.roc_p_value, 4),
            "delta_recall_at_5pct_fpr": round(pd.delta_recall_at_5pct_fpr.estimate, 4),
            "delta_r5_ci95": [round(pd.delta_recall_at_5pct_fpr.ci_low, 4), round(pd.delta_recall_at_5pct_fpr.ci_high, 4)],
            "r5_p_value": round(pd.r5_p_value, 4),
        }

    return {
        "seed": FRESH_SEED,
        "n_clean": utb_rep.n_clean,
        "n_positive": utb_rep.n_positive,
        "latency_single_core": {
            "n_accounts": n_accts,
            "matches_per_account": 80,
            "elapsed_sec": round(elapsed_s, 4),
            "ms_per_account": round(ms_per_acct, 2),
            "accounts_per_sec_per_core": round(accts_per_sec, 1),
        },
        "models": {
            r.detector_name: {
                "roc_auc": round(r.roc_auc, 4),
                "roc_auc_ci95": [round(r.roc_auc_ci.ci_low, 4), round(r.roc_auc_ci.ci_high, 4)],
                "pr_auc": round(r.pr_auc, 4),
                "pr_auc_ci95": [round(r.pr_auc_ci.ci_low, 4), round(r.pr_auc_ci.ci_high, 4)],
                "recall_at_5pct_fpr": round(
                    [pt for pt in r.fpr_curve if abs(pt.fpr_target - 0.05) < 1e-6][0].recall.estimate, 4
                ),
                "recall_at_5pct_fpr_ci95": [
                    round([pt for pt in r.fpr_curve if abs(pt.fpr_target - 0.05) < 1e-6][0].recall.ci_low, 4),
                    round([pt for pt in r.fpr_curve if abs(pt.fpr_target - 0.05) < 1e-6][0].recall.ci_high, 4),
                ],
                "fpr_curve": [
                    {
                        "fpr_target": pt.fpr_target,
                        "recall": round(pt.recall.estimate, 4),
                        "recall_ci95": [round(pt.recall.ci_low, 4), round(pt.recall.ci_high, 4)],
                        "precision_at_1pct_prevalence": round(pt.precision_at_1pct_prev.estimate, 4),
                        "queue_size_per_10k": round(pt.queue_size_per_10k, 1),
                    }
                    for pt in r.fpr_curve
                ],
                "archetype_recall_at_5pct_fpr": {
                    k: round(v, 4) for k, v in r.archetype_recall_at_5pct_fpr.items()
                },
            }
            for r in reports
        },
        "paired_diffs_vs_UTB": paired,
    }


def _subgroup_of(aid: str) -> str:
    if aid.startswith("p2_lop_"):
        return "legal_rank_gap_friends"
    if aid.startswith("p2_hiacs50_"):
        return "high_acs_50pct_duos"
    if aid.startswith("p2_hot_"):
        return "hot_streak_friends"
    if aid.startswith("p2_fduo_"):
        return "balanced_friends"
    if aid.startswith("p2_duoonly_clean_"):
        return "duo_only_clean"
    return "solo_clean"


def _run_pillar2_fresh() -> dict:
    trajs, gt_labels = simulate_party_ecosystem(
        n_solo_clean=45,
        n_friend_duos=16,
        n_legal_rank_gap_friends=16,
        n_hot_friend_duos=10,
        n_high_acs_50wr_duos=14,
        n_duo_only_clean=6,
        n_boosted_duos=24,
        n_duo_only_boosted=4,
        n_derank_stacks=4,
        n_matches=60,
        seed=FRESH_SEED,
    )

    # Warm up once, then measure single-core graph build + scoring latency
    _ = score_party_collusion(trajs[:20], min_shared_matches=3, min_solo_matches=6)
    t0 = time.perf_counter()
    results = score_party_collusion(trajs, min_shared_matches=3, min_solo_matches=6)
    elapsed_s = time.perf_counter() - t0
    n_total_accts = len(trajs)
    ms_per_acct = (elapsed_s / n_total_accts) * 1000.0
    accts_per_sec = n_total_accts / elapsed_s

    eval_ids = [aid for aid, lbl in gt_labels.items() if lbl != "duo_booster_alt"]
    non_abstain_ids = [aid for aid in eval_ids if not results[aid].abstained]

    y_true = np.array([0 if gt_labels[a] == "clean" else 1 for a in eval_ids], dtype=np.int64)
    y_score = np.array([results[a].collusion_risk for a in eval_ids], dtype=float)
    cis = _stratified_bootstrap_ci(y_true, y_score, n_boot=1000, seed=42)

    y_true_na = np.array([0 if gt_labels[a] == "clean" else 1 for a in non_abstain_ids], dtype=np.int64)
    y_score_na = np.array([results[a].collusion_risk for a in non_abstain_ids], dtype=float)
    cis_na = _stratified_bootstrap_ci(y_true_na, y_score_na, n_boot=1000, seed=42)

    clean_ids = [a for a in eval_ids if gt_labels[a] == "clean"]
    pos_ids = [a for a in eval_ids if gt_labels[a] != "clean"]
    neg_groups: dict[str, list[str]] = {}
    for a in clean_ids:
        neg_groups.setdefault(_subgroup_of(a), []).append(a)

    print(f"\n=== Pillar 2 Fresh Unseen Seed ({FRESH_SEED}, evaluated once, 0 tuning) ===")
    print(
        f"Latency (single-core, graph+score, n={n_total_accts} accounts): "
        f"{ms_per_acct:.3f} ms/account ({accts_per_sec:.1f} accounts/sec/core)"
    )
    print(
        f"Overall (n={len(eval_ids)}: {len(clean_ids)} clean vs {len(pos_ids)} pos): "
        f"ROC {cis['roc_auc'].fmt()} | PR {cis['pr_auc'].fmt()}"
    )
    print(
        f"Non-Abstained (n={len(non_abstain_ids)}: {int((y_true_na==0).sum())} clean vs "
        f"{int((y_true_na==1).sum())} pos): ROC {cis_na['roc_auc'].fmt()} | PR {cis_na['pr_auc'].fmt()}"
    )

    print("  FPR Target | Pooled FPR | Worst-Subgroup FPR (Subgroup)        | Recall [95% CI] | Prec@1:100")
    operating = []
    thr5 = 0.5
    for f in (0.005, 0.01, 0.02, 0.05, 0.10):
        rec, thr, pooled_fpr = _recall_at_fpr(y_true, y_score, f)
        eff_fpr = pooled_fpr if pooled_fpr > 0 else f
        worst_name = ""
        worst_fpr = -1.0
        for gname, aids in sorted(neg_groups.items()):
            gfpr = float(np.mean([1.0 if results[a].collusion_risk >= thr else 0.0 for a in aids]))
            if gfpr > worst_fpr:
                worst_fpr = gfpr
                worst_name = gname
        prec100 = _precision_at_prevalence(rec, eff_fpr, 0.01)
        q10k = 100.0 * rec + 9900.0 * eff_fpr
        print(
            f"    {f*100:5.1f}%   |   {pooled_fpr:6.4f}   | {worst_fpr:6.4f} ({worst_name:24s}) | "
            f"{cis[f'rec_{f}'].fmt()} | {prec100:6.4f} | {q10k:6.1f}"
        )
        operating.append({
            "fpr_target": f,
            "threshold": round(thr, 4),
            "pooled_fpr": round(pooled_fpr, 4),
            "worst_subgroup_fpr": round(worst_fpr, 4),
            "worst_subgroup": worst_name,
            "recall": round(rec, 4),
            "recall_ci95": [round(cis[f"rec_{f}"].ci_low, 4), round(cis[f"rec_{f}"].ci_high, 4)],
            "precision_at_1pct_prevalence": round(prec100, 4),
            "queue_size_per_10k": round(q10k, 1),
        })
        if abs(f - 0.05) < 1e-6:
            thr5 = thr

    # Subgroup breakdown at 5% pooled FPR
    subgroup_fprs = {}
    print(f"  Negative Subgroups @ 5% pooled FPR (thr={thr5:.4f}):")
    for gname, aids in sorted(neg_groups.items()):
        gfpr = float(np.mean([1.0 if results[a].collusion_risk >= thr5 else 0.0 for a in aids]))
        subgroup_fprs[gname] = {"n": len(aids), "fpr": round(gfpr, 4)}
        print(f"    - {gname:26s} (n={len(aids):2d}): FPR={gfpr:.4f}")

    # Hard-negative share sweep (at fixed thr5): hard negatives = high_acs_50pct + hot_streak + legal_rank_gap
    hard_subgroups = {"high_acs_50pct_duos", "hot_streak_friends", "legal_rank_gap_friends"}
    hard_scores = np.array(
        [results[a].collusion_risk for g, aids in neg_groups.items() if g in hard_subgroups for a in aids],
        dtype=float,
    )
    easy_scores = np.array(
        [results[a].collusion_risk for g, aids in neg_groups.items() if g not in hard_subgroups for a in aids],
        dtype=float,
    )
    hard_fpr_base = float(np.mean(hard_scores >= thr5))
    easy_fpr_base = float(np.mean(easy_scores >= thr5))
    pos_recall5 = float(np.mean([results[a].collusion_risk >= thr5 for a in pos_ids]))
    base_hard_share = len(hard_scores) / len(clean_ids)
    # Note: strictly analytical reweighting of the fixed-threshold subgroup FPRs
    sweep = []
    print(f"  Hard-Negative Share Sweep @ fixed thr5={thr5:.4f} (hard_fpr={hard_fpr_base:.4f}, easy_fpr={easy_fpr_base:.4f}):")
    for share in (round(base_hard_share, 4), 0.30, 0.50, 0.65, 0.80):
        mixed_fpr = share * hard_fpr_base + (1.0 - share) * easy_fpr_base
        prec = _precision_at_prevalence(pos_recall5, mixed_fpr, 0.01)
        q10k = 100.0 * pos_recall5 + 9900.0 * mixed_fpr
        print(
            f"    hard_share={share*100:5.1f}% -> weighted FPR={mixed_fpr:.4f} | "
            f"Prec@1:100={prec:.4f} | Queue/10k={q10k:.1f}"
        )
        sweep.append({
            "hard_negative_share": share,
            "weighted_fpr": round(mixed_fpr, 4),
            "recall_at_fixed_thr": round(pos_recall5, 4),
            "precision_at_1pct_prevalence": round(prec, 4),
            "queue_size_per_10k": round(q10k, 1),
        })

    return {
        "seed": FRESH_SEED,
        "latency_single_core": {
            "n_accounts_scored": n_total_accts,
            "elapsed_sec": round(elapsed_s, 4),
            "ms_per_account": round(ms_per_acct, 3),
            "accounts_per_sec_per_core": round(accts_per_sec, 1),
        },
        "overall": {
            "n_clean": len(clean_ids),
            "n_positive": len(pos_ids),
            "roc_auc": round(cis["roc_auc"].estimate, 4),
            "roc_auc_ci95": [round(cis["roc_auc"].ci_low, 4), round(cis["roc_auc"].ci_high, 4)],
            "pr_auc": round(cis["pr_auc"].estimate, 4),
            "pr_auc_ci95": [round(cis["pr_auc"].ci_low, 4), round(cis["pr_auc"].ci_high, 4)],
            "operating_table": operating,
        },
        "non_abstained": {
            "n_clean": int((y_true_na == 0).sum()),
            "n_positive": int((y_true_na == 1).sum()),
            "roc_auc": round(cis_na["roc_auc"].estimate, 4),
            "roc_auc_ci95": [round(cis_na["roc_auc"].ci_low, 4), round(cis_na["roc_auc"].ci_high, 4)],
            "pr_auc": round(cis_na["pr_auc"].estimate, 4),
            "pr_auc_ci95": [round(cis_na["pr_auc"].ci_low, 4), round(cis_na["pr_auc"].ci_high, 4)],
        },
        "negative_subgroups_at_thr5": subgroup_fprs,
        "hard_negative_share_sweep": sweep,
    }


def main() -> None:
    p1 = _run_pillar1_fresh()
    p2 = _run_pillar2_fresh()
    out_dir = ROOT / "outputs" / "freeze"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "fresh_seed_eval.json"
    out_path.write_text(json.dumps({"pillar1": p1, "pillar2": p2}, indent=2), encoding="utf-8")
    print(f"\nSaved final frozen evaluation summary: {out_path}")


if __name__ == "__main__":
    main()
