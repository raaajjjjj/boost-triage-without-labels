"""External out-of-domain validation on real moderator-banned Lichess accounts.

IMPORTANT: Lichess `tosViolation` is a composite moderation label dominated by
chess engine assistance (plus sandbagging/boosting). This benchmark is an
external sanity check on real moderator-banned trajectories—NOT a claim about
Valorant boosting—and intentionally excludes Lichess server analysis fields
(`accuracy`, `acpl`) because opponents request server analysis disproportionately
on suspected cheaters.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.datasets import build_self_supervised_pairs
from boost_detection.evaluate import evaluate_detector, paired_bootstrap_comparison
from boost_detection.features import estimate_role_baselines
from boost_detection.loader import load_trajectories_from_jsonl
from boost_detection.model import (
    DiscontinuityBaseline,
    SelfSupervisedSwapVerifier,
    SingleFeatureBaseline,
    StatisticalAnomalyBaseline,
    precompute_account_windows,
)
from boost_detection.schema import AccountLabel, AccountTrajectory, BoostArchetype
from boost_detection.utb import UTBVerifier


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for small-N binomial proportions."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    jsonl_path = ROOT / "data" / "real" / "lichess_labeled.jsonl"
    labels_path = ROOT / "data" / "real" / "lichess_labels.json"
    labels_map: dict[str, bool] = json.loads(labels_path.read_text(encoding="utf-8"))
    raw_trajs = load_trajectories_from_jsonl(jsonl_path)

    clean_trajs: list[AccountTrajectory] = []
    tos_trajs: list[AccountTrajectory] = []
    for t in raw_trajs:
        if len(t.matches) < 50:
            continue
        is_tos = bool(labels_map.get(t.account_id, False))
        labeled = AccountTrajectory(
            account_id=t.account_id,
            matches=t.matches,
            eval_label=AccountLabel(
                archetype=BoostArchetype.ACCOUNT_SWAP if is_tos else BoostArchetype.CLEAN
            ),
        )
        if is_tos:
            tos_trajs.append(labeled)
        else:
            clean_trajs.append(labeled)

    print(f"Loaded un-analyzed Lichess cohort: {len(clean_trajs)} clean vs {len(tos_trajs)} real tosViolation accounts.")
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(clean_trajs))
    # Reserve 30 clean accounts for self-supervised training, all remaining clean + tos for eval
    n_train = min(30, max(15, len(clean_trajs) // 3))
    train_clean = [
        AccountTrajectory(account_id=clean_trajs[int(i)].account_id, matches=clean_trajs[int(i)].matches)
        for i in perm[:n_train]
    ]
    eval_clean = [clean_trajs[int(i)] for i in perm[n_train:]]

    # Explicit disjointness verification
    train_ids = {a.account_id for a in train_clean}
    eval_ids = {a.account_id for a in eval_clean} | {a.account_id for a in tos_trajs}
    assert train_ids.isdisjoint(eval_ids), "Train and eval accounts must be strictly disjoint!"
    print(f"Verified strict disjointness: {len(train_ids)} train clean | {len(eval_clean)} eval clean + {len(tos_trajs)} tosViolation")

    eval_cohort = eval_clean + tos_trajs
    role_baselines = estimate_role_baselines(train_clean)
    pair_ds = build_self_supervised_pairs(
        train_clean,
        baseline_len=25,
        candidate_len=12,
        pairs_per_account=14,
        seed=42,
        role_baselines=role_baselines,
    )

    single_elo = SingleFeatureBaseline("role_adj_acs_delta_z", 25, 12, 2)
    single_rdiff = SingleFeatureBaseline("hs_delta_z", 25, 12, 2)
    disc = DiscontinuityBaseline(25, 12, 2)
    baseline = StatisticalAnomalyBaseline(25, 12, 2)
    xgb = SelfSupervisedSwapVerifier("xgboost", 25, 12, 2).fit(pair_ds, role_baselines=role_baselines)
    utb = UTBVerifier(25, 12, 2, n_cv_splits=3, random_state=42).fit(
        pair_ds, train_accounts=train_clean, role_baselines=role_baselines
    )

    precomputed = {
        a.account_id: precompute_account_windows(a, 25, 12, 2, role_baselines=role_baselines)
        for a in eval_cohort
    }

    summary = {}
    reps = []
    for det, name in (
        (single_elo, "Single-Feature: Elo Perf Jump"),
        (single_rdiff, "Single-Feature: RatingDiff Surprise"),
        (disc, "Ablation: Detect Any Discontinuity"),
        (baseline, "Unsupervised Baseline"),
        (xgb, "Self-Supervised XGBoost"),
        (utb, "UTB (Unboosting the Boosting)"),
    ):
        rep = evaluate_detector(det, eval_cohort, name, precomputed)
        reps.append(rep)
        y_true = np.array(
            [0 if a.eval_label.archetype == BoostArchetype.CLEAN else 1 for a in eval_cohort]
        )
        y_score = np.array([s.risk_score for s in rep.scan_results])
        mwu = mannwhitneyu(y_score[y_true == 1], y_score[y_true == 0], alternative="greater")

        tp5 = int(round(rep.recall_at_5pct_fpr * rep.n_positive))
        fp5 = int(np.sum(y_score[y_true == 0] > rep.threshold_at_5pct_fpr))
        w_lo, w_hi = _wilson_ci(tp5, rep.n_positive)

        print(f"\n=== {name} (Un-analyzed Lichess tosViolation Sanity Check) ===")
        print(f"Cohort: {rep.n_clean} clean vs {rep.n_positive} real tosViolation bans (MWU p={mwu.pvalue:.4g})")
        print(f"ROC-AUC (95% CI): {rep.roc_auc_ci.fmt()} | PR-AUC (95% CI): {rep.pr_auc_ci.fmt()}")
        print(
            f"@5%FPR: TP={tp5}/{rep.n_positive} ({rep.recall_at_5pct_fpr:.3f}, Wilson 95% CI [{w_lo:.3f}, {w_hi:.3f}]), "
            f"FP={fp5}/{rep.n_clean}"
        )
        summary[name] = {
            "n_clean": rep.n_clean,
            "n_tos_violation": rep.n_positive,
            "mann_whitney_p": float(mwu.pvalue),
            "roc_auc": round(rep.roc_auc, 4),
            "roc_auc_ci95": [round(rep.roc_auc_ci.ci_low, 4), round(rep.roc_auc_ci.ci_high, 4)],
            "pr_auc": round(rep.pr_auc, 4),
            "tp_at_5pct_fpr": tp5,
            "fp_at_5pct_fpr": fp5,
            "recall_at_5pct_fpr": round(rep.recall_at_5pct_fpr, 4),
            "recall_wilson_ci95": [round(w_lo, 4), round(w_hi, 4)],
        }

    utb_rep = reps[-1]
    y_true_li = np.array(
        [0 if a.eval_label.archetype == BoostArchetype.CLEAN else 1 for a in eval_cohort],
        dtype=np.int64,
    )
    utb_li_scores = np.array([s.risk_score for s in utb_rep.scan_results], dtype=float)
    print("\n=== Paired-Bootstrap Differences on Lichess (UTB minus Baseline, n_boot=2000) ===")
    paired_li = {}
    for rep in reps[:-1]:
        other = np.array([s.risk_score for s in rep.scan_results], dtype=float)
        pd = paired_bootstrap_comparison(y_true_li, utb_li_scores, other, "UTB", rep.detector_name, n_boot=2000, seed=42)
        print(
            f"  UTB - {rep.detector_name:36s} | "
            f"dROC: {pd.delta_roc_auc.fmt()} (p={pd.roc_p_value:.4g}) | "
            f"dPR: {pd.delta_pr_auc.fmt()} (p={pd.pr_p_value:.4g})"
        )
        paired_li[rep.detector_name] = {
            "delta_roc_auc": round(pd.delta_roc_auc.estimate, 4),
            "delta_roc_auc_ci95": [round(pd.delta_roc_auc.ci_low, 4), round(pd.delta_roc_auc.ci_high, 4)],
            "roc_p_value": round(pd.roc_p_value, 4),
            "delta_pr_auc": round(pd.delta_pr_auc.estimate, 4),
            "delta_pr_auc_ci95": [round(pd.delta_pr_auc.ci_low, 4), round(pd.delta_pr_auc.ci_high, 4)],
            "pr_p_value": round(pd.pr_p_value, 4),
        }
    summary["paired_bootstrap_diffs_vs_UTB"] = paired_li

    out_dir = ROOT / "outputs" / "lichess_real"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "lichess_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Lichess moderator-ban benchmark -> {out_dir / 'lichess_benchmark_summary.json'}")


if __name__ == "__main__":
    main()
