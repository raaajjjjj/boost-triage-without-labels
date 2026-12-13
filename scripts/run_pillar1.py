"""End-to-end runner for Pillar 1 & UTB Benchmark on a frozen test cohort."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.datasets import build_self_supervised_pairs
from boost_detection.dossier import write_dossier_report
from boost_detection.evaluate import (
    EvaluationReport,
    evaluate_detector,
    paired_bootstrap_comparison,
)
from boost_detection.loader import load_trajectories_from_jsonl, save_frozen_cohort
from boost_detection.model import (
    DiscontinuityBaseline,
    SelfSupervisedSwapVerifier,
    StatisticalAnomalyBaseline,
    precompute_account_windows,
)
from boost_detection.schema import BoostArchetype
from boost_detection.simulator import simulate_corpus
from boost_detection.utb import UTBVerifier


def _print_report(rep: EvaluationReport) -> None:
    print(f"\n=== {rep.detector_name} ===")
    print(f"Cohort: {rep.n_clean} clean vs {rep.n_positive} boosted accounts (frozen)")
    print(f"ROC-AUC (95% CI):   {rep.roc_auc_ci.fmt()}")
    print(f"PR-AUC  (95% CI):   {rep.pr_auc_ci.fmt()}")
    print("Recall @ FPR Curve & 1:100 Prevalence Queue (per 10,000 accounts):")
    print("  FPR     | Recall (95% CI)            | Prec @ 1:100 (95% CI)      | Queue/10k (TP / FP)")
    for pt in rep.fpr_curve:
        print(
            f"  {pt.fpr_target*100:5.1f}%  | {pt.recall.fmt()} | {pt.precision_at_1pct_prev.fmt()} | "
            f"{pt.queue_size_per_10k:6.1f} ({pt.tp_per_10k:4.1f} / {pt.fp_per_10k:5.1f})"
        )
    print("Recall by Boost Archetype @ 5% FPR:")
    for arch, rec in rep.archetype_recall_at_5pct_fpr.items():
        print(f"  - {arch:15s}: {rec:.4f}")
    if rep.changepoint_mae_matches is not None:
        print(
            f"Changepoint MAE:    {rep.changepoint_mae_matches:.2f} matches "
            f"(within +/-5 matches: {rep.changepoint_within_5_rate * 100:.1f}%)"
        )


def _report_to_dict(rep: EvaluationReport) -> dict:
    return {
        "n_clean": rep.n_clean,
        "n_positive": rep.n_positive,
        "roc_auc": round(rep.roc_auc, 4),
        "roc_auc_ci95": [round(rep.roc_auc_ci.ci_low, 4), round(rep.roc_auc_ci.ci_high, 4)],
        "pr_auc": round(rep.pr_auc, 4),
        "pr_auc_ci95": [round(rep.pr_auc_ci.ci_low, 4), round(rep.pr_auc_ci.ci_high, 4)],
        "fpr_curve": [
            {
                "fpr_target": pt.fpr_target,
                "threshold": round(pt.threshold, 4),
                "recall": round(pt.recall.estimate, 4),
                "recall_ci95": [round(pt.recall.ci_low, 4), round(pt.recall.ci_high, 4)],
                "precision_at_1pct_prevalence": round(pt.precision_at_1pct_prev.estimate, 4),
                "precision_ci95": [
                    round(pt.precision_at_1pct_prev.ci_low, 4),
                    round(pt.precision_at_1pct_prev.ci_high, 4),
                ],
                "queue_size_per_10k": round(pt.queue_size_per_10k, 1),
                "tp_per_10k": round(pt.tp_per_10k, 1),
                "fp_per_10k": round(pt.fp_per_10k, 1),
            }
            for pt in rep.fpr_curve
        ],
        "archetype_recall_at_5pct_fpr": {
            k: round(v, 4) for k, v in rep.archetype_recall_at_5pct_fpr.items()
        },
        "changepoint_mae_matches": (
            round(rep.changepoint_mae_matches, 2)
            if rep.changepoint_mae_matches is not None
            else None
        ),
        "changepoint_within_5_rate": (
            round(rep.changepoint_within_5_rate, 4)
            if rep.changepoint_within_5_rate is not None
            else None
        ),
    }


def main() -> None:
    frozen_dir = ROOT / "data" / "frozen"
    eval_jsonl = frozen_dir / "valorant_unseen_eval.jsonl"
    eval_labels = frozen_dir / "valorant_unseen_eval_labels.json"

    print("1. Generating training corpus (seed=42) & brand-new unseen test cohort (seed=987654321)...")
    train_accounts, _ = simulate_corpus(
        n_clean_train=300,
        n_eval_clean=0,
        n_eval_per_boost=0,
        n_matches=80,
        seed=42,
    )
    if eval_jsonl.exists() and eval_labels.exists():
        eval_accounts = load_trajectories_from_jsonl(eval_jsonl, labels_path=eval_labels)
        print(f"   Loaded frozen unseen test cohort from {eval_jsonl} ({len(eval_accounts)} accounts).")
    else:
        _, eval_accounts = simulate_corpus(
            n_clean_train=0,
            n_eval_clean=160,
            n_eval_per_boost=45,
            n_matches=80,
            seed=987654321,
        )
        save_frozen_cohort(eval_accounts, eval_jsonl, eval_labels)
        print(f"   Froze brand-new unseen test cohort to {eval_jsonl} ({len(eval_accounts)} accounts).")

    print("2. Building hardened self-supervised window pairs (zero boost labels used)...")
    pair_ds = build_self_supervised_pairs(
        train_accounts,
        baseline_len=25,
        candidate_len=12,
        pairs_per_account=8,
        seed=42,
    )
    print(
        f"   Built {len(pair_ds.y)} window pairs "
        f"({int((pair_ds.y == 0).sum())} same-account/drift, {int((pair_ds.y == 1).sum())} spliced/stealth swaps)"
    )

    print("3. Training Discontinuity Ablation, Baseline, LogReg, Untuned XGB, and UTB...")
    disc_ablation = DiscontinuityBaseline(baseline_len=25, candidate_len=12, stride=2)
    baseline = StatisticalAnomalyBaseline(baseline_len=25, candidate_len=12, stride=2)
    logreg_verifier = SelfSupervisedSwapVerifier(
        model_type="logreg", baseline_len=25, candidate_len=12, stride=2
    ).fit(pair_ds)
    xgb_verifier = SelfSupervisedSwapVerifier(
        model_type="xgboost", baseline_len=25, candidate_len=12, stride=2
    ).fit(pair_ds)
    utb_verifier = UTBVerifier(
        baseline_len=25, candidate_len=12, stride=2, n_cv_splits=3, random_state=42
    ).fit(pair_ds, train_accounts=train_accounts)

    assert utb_verifier.tuning_summary is not None
    ts = utb_verifier.tuning_summary
    print(f"   UTB Best XGB params: {ts.best_xgb_params}")
    print(f"   UTB Learned Meta Weights: { {k: round(v, 4) for k, v in ts.meta_weights.items()} } | Agg Policy: {ts.agg_policy}")

    print("4. Precomputing frozen evaluation windows & computing bootstrap 95% CIs...")
    precomputed = {
        acct.account_id: precompute_account_windows(acct, baseline_len=25, candidate_len=12, stride=2)
        for acct in eval_accounts
    }

    reports = [
        evaluate_detector(disc_ablation, eval_accounts, "Ablation: Detect Any Discontinuity", precomputed),
        evaluate_detector(baseline, eval_accounts, "Unsupervised Statistical Baseline", precomputed),
        evaluate_detector(logreg_verifier, eval_accounts, "Self-Supervised LogReg", precomputed),
        evaluate_detector(xgb_verifier, eval_accounts, "Self-Supervised XGBoost (Untuned)", precomputed),
        evaluate_detector(utb_verifier, eval_accounts, "UTB (Unboosting the Boosting)", precomputed),
    ]

    for rep in reports:
        _print_report(rep)

    y_true = np.array(
        [0 if a.eval_label.archetype == BoostArchetype.CLEAN else 1 for a in eval_accounts],
        dtype=np.int64,
    )
    utb_rep = reports[-1]
    utb_scores = np.array([s.risk_score for s in utb_rep.scan_results], dtype=float)
    print("\n=== Paired-Bootstrap Differences (UTB minus Baseline, n_boot=2000) ===")
    paired_diffs = {}
    for rep in reports[:-1]:
        other_scores = np.array([s.risk_score for s in rep.scan_results], dtype=float)
        pd = paired_bootstrap_comparison(
            y_true, utb_scores, other_scores, "UTB", rep.detector_name, n_boot=2000, seed=42
        )
        print(
            f"  UTB - {rep.detector_name:34s} | "
            f"dROC: {pd.delta_roc_auc.fmt()} (p={pd.roc_p_value:.4g}) | "
            f"dPR: {pd.delta_pr_auc.fmt()} (p={pd.pr_p_value:.4g}) | "
            f"dR@5%: {pd.delta_recall_at_5pct_fpr.fmt()} (p={pd.r5_p_value:.4g})"
        )
        paired_diffs[rep.detector_name] = {
            "delta_roc_auc": round(pd.delta_roc_auc.estimate, 4),
            "delta_roc_auc_ci95": [round(pd.delta_roc_auc.ci_low, 4), round(pd.delta_roc_auc.ci_high, 4)],
            "roc_p_value": round(pd.roc_p_value, 4),
            "delta_pr_auc": round(pd.delta_pr_auc.estimate, 4),
            "delta_pr_auc_ci95": [round(pd.delta_pr_auc.ci_low, 4), round(pd.delta_pr_auc.ci_high, 4)],
            "pr_p_value": round(pd.pr_p_value, 4),
            "delta_recall_at_5pct_fpr": round(pd.delta_recall_at_5pct_fpr.estimate, 4),
            "delta_recall_at_5pct_fpr_ci95": [
                round(pd.delta_recall_at_5pct_fpr.ci_low, 4),
                round(pd.delta_recall_at_5pct_fpr.ci_high, 4),
            ],
            "r5_p_value": round(pd.r5_p_value, 4),
        }

    out_dir = ROOT / "outputs" / "pillar1"
    json_path, md_path = write_dossier_report(
        utb_rep.scan_results, utb_rep.threshold_at_5pct_fpr, out_dir, top_k=8
    )

    summary = {rep.detector_name: _report_to_dict(rep) for rep in reports}
    summary["paired_bootstrap_diffs_vs_UTB"] = paired_diffs
    summary["UTB_metadata"] = {
        "best_xgb_params": ts.best_xgb_params,
        "oof_component_aucs": {k: round(v, 4) for k, v in ts.oof_component_aucs.items()},
        "oof_utb_roc_auc": round(ts.oof_utb_roc_auc, 4),
        "oof_utb_pr_auc": round(ts.oof_utb_pr_auc, 4),
        "meta_weights": {k: round(v, 4) for k, v in ts.meta_weights.items()},
        "agg_policy": list(ts.agg_policy),
        "xgb_group_importances": {
            k: round(v, 4) for k, v in utb_verifier.xgb_group_importances().items()
        },
    }
    summary_path = out_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved benchmark summary: {summary_path}")
    print(f"Saved top dossiers (JSON): {json_path}")
    print(f"Saved top dossiers (MD):   {md_path}")


if __name__ == "__main__":
    main()
