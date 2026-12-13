"""Benchmark, 1:100 operating table, and single-feature AUC audit for Pillar 2."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.evaluate import (
    FPR_CURVE_POINTS,
    _precision_at_prevalence,
    _recall_at_fpr,
    _stratified_bootstrap_ci,
)
from boost_detection.pillar2_graph import score_party_collusion, simulate_party_ecosystem


def _summarize_cohort(
    label: str,
    eval_ids: list[str],
    gt_labels: dict[str, str],
    results: dict,
) -> dict:
    y_true = np.array(
        [0 if gt_labels[aid] == "clean" else 1 for aid in eval_ids], dtype=np.int64
    )
    y_score = np.array([results[aid].collusion_risk for aid in eval_ids], dtype=float)
    cis = _stratified_bootstrap_ci(y_true, y_score, n_boot=1000, seed=42)

    print(f"\n=== Pillar 2: {label} ===")
    print(f"Cohort: {int((y_true == 0).sum())} clean vs {int((y_true == 1).sum())} collusion/boosted")
    print(f"ROC-AUC (95% CI): {cis['roc_auc'].fmt()} | PR-AUC (95% CI): {cis['pr_auc'].fmt()}")
    print("  FPR     | Recall (95% CI)            | Prec @ 1:100 (95% CI)      | Queue/10k")
    fpr_curve = []
    thr5 = 0.5
    for f in FPR_CURVE_POINTS:
        rec, thr, actual_fpr = _recall_at_fpr(y_true, y_score, f)
        eff_fpr = actual_fpr if actual_fpr > 0.0 else f
        q_10k = 100.0 * rec + 9900.0 * eff_fpr
        print(
            f"  {f*100:5.1f}%  | {cis[f'rec_{f}'].fmt()} | "
            f"{cis[f'prec_{f}'].fmt()} | {q_10k:6.1f}"
        )
        fpr_curve.append(
            {
                "fpr_target": f,
                "recall": round(rec, 4),
                "recall_ci95": [round(cis[f"rec_{f}"].ci_low, 4), round(cis[f"rec_{f}"].ci_high, 4)],
                "precision_at_1pct_prevalence": round(_precision_at_prevalence(rec, eff_fpr, 0.01), 4),
                "precision_ci95": [
                    round(cis[f"prec_{f}"].ci_low, 4),
                    round(cis[f"prec_{f}"].ci_high, 4),
                ],
                "queue_size_per_10k": round(q_10k, 1),
            }
        )
        if abs(f - 0.05) < 1e-6:
            thr5 = thr
    return {
        "n_clean": int((y_true == 0).sum()),
        "n_positive": int((y_true == 1).sum()),
        "roc_auc": round(cis["roc_auc"].estimate, 4),
        "roc_auc_ci95": [round(cis["roc_auc"].ci_low, 4), round(cis["roc_auc"].ci_high, 4)],
        "pr_auc": round(cis["pr_auc"].estimate, 4),
        "pr_auc_ci95": [round(cis["pr_auc"].ci_low, 4), round(cis["pr_auc"].ci_high, 4)],
        "fpr_curve": fpr_curve,
        "thr5": thr5,
    }


def main() -> None:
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
        seed=20261213,
    )
    results = score_party_collusion(trajs, min_shared_matches=3, min_solo_matches=6)

    eval_ids = [aid for aid, lbl in gt_labels.items() if lbl != "duo_booster_alt"]
    non_abstain_ids = [aid for aid in eval_ids if not results[aid].abstained]
    abstain_ids = [aid for aid in eval_ids if results[aid].abstained]

    print(
        f"Total evaluated: {len(eval_ids)} | Non-abstained: {len(non_abstain_ids)} | "
        f"Abstained (insufficient solo history): {len(abstain_ids)}"
    )

    overall_rep = _summarize_cohort(
        "Overall Combined Cohort (Expert-Rule Heuristic + Beta Posterior)",
        eval_ids,
        gt_labels,
        results,
    )
    confident_rep = _summarize_cohort(
        "Non-Abstained Confident Subset (n_solo >= 6)",
        non_abstain_ids,
        gt_labels,
        results,
    )
    thr5 = overall_rep["thr5"]

    # Single-feature standalone ROC-AUC table
    single_features: dict[str, np.ndarray] = {
        "beta_lift_prob P(p_sh > p_solo)": np.array(
            [results[a].top_partner.beta_lift_prob if results[a].top_partner else 0.5 for a in eval_ids]
        ),
        "wr_lift (raw, NaN->0)": np.array(
            [
                results[a].top_partner.win_rate_lift
                if (results[a].top_partner and results[a].top_partner.win_rate_lift is not None)
                else 0.0
                for a in eval_ids
            ]
        ),
        "unexpected_acs_diff": np.array(
            [results[a].top_partner.unexpected_acs_diff if results[a].top_partner else 0.0 for a in eval_ids]
        ),
        "partner_mean_acs_diff (raw)": np.array(
            [results[a].top_partner.partner_mean_acs_diff if results[a].top_partner else 0.0 for a in eval_ids]
        ),
        "partner_mean_kd_diff (raw)": np.array(
            [results[a].top_partner.partner_mean_kd_diff if results[a].top_partner else 0.0 for a in eval_ids]
        ),
        "neg_tier_diff (-tier_diff)": np.array(
            [-results[a].top_partner.partner_tier_minus_target if results[a].top_partner else -10.0 for a in eval_ids]
        ),
        "recent_onset_concentration": np.array(
            [results[a].top_partner.recent_onset_concentration if results[a].top_partner else 0.0 for a in eval_ids]
        ),
        "shared_matches": np.array(
            [float(results[a].top_partner.shared_matches) if results[a].top_partner else 0.0 for a in eval_ids]
        ),
        "derank_stack_score (party_surr)": np.array(
            [results[a].derank_stack_score for a in eval_ids]
        ),
    }

    y_all = np.array([0 if gt_labels[a] == "clean" else 1 for a in eval_ids])
    duo_mask = np.array([gt_labels[a] in ("clean", "duo_boost_client") for a in eval_ids])
    y_duo = y_all[duo_mask]

    print("\n=== Pillar 2 Single-Feature Standalone ROC-AUC Table ===")
    single_auc_table = {}
    for fname, vals in single_features.items():
        auc = float(roc_auc_score(y_all, vals))
        auc_duo = float(roc_auc_score(y_duo, vals[duo_mask]))
        print(f"  - {fname:34s}: All={auc:.4f} | DuoBoost-only={auc_duo:.4f}")
        single_auc_table[fname] = {"all_collusion_auc": round(auc, 4), "duo_boost_only_auc": round(auc_duo, 4)}

    subgroups = {
        "legal_rank_gap_friends (+2..+4)": [a for a in eval_ids if a.startswith("p2_lop_")],
        "high_acs_50pct_duos": [a for a in eval_ids if a.startswith("p2_hiacs50_")],
        "hot_streak_friends": [a for a in eval_ids if a.startswith("p2_hot_")],
        "balanced_friends": [a for a in eval_ids if a.startswith("p2_fduo_")],
        "duo_only_clean (abstain test)": [a for a in eval_ids if a.startswith("p2_duoonly_clean_")],
        "solo_clean": [a for a in eval_ids if a.startswith("p2_solo_")],
    }
    print(f"\n=== Negative Subgroup Diagnostics (@ 5% Overall FPR thr={thr5:.4f}) ===")
    subgroup_diag = {}
    for sname, ids in subgroups.items():
        scores = np.array([results[a].collusion_risk for a in ids])
        confs = np.array([results[a].confidence for a in ids])
        abst_rate = float(np.mean([results[a].abstained for a in ids]))
        fpr = float(np.mean(scores > thr5))
        print(
            f"  - {sname:34s} (n={len(ids):2d}): FPR={fpr:.4f} | "
            f"mean_risk={float(np.mean(scores)):.4f} | mean_conf={float(np.mean(confs)):.3f} | abstain={abst_rate:.2f}"
        )
        subgroup_diag[sname] = {
            "n": len(ids),
            "fpr_at_5pct_global_thr": round(fpr, 4),
            "mean_risk": round(float(np.mean(scores)), 4),
            "mean_confidence": round(float(np.mean(confs)), 3),
            "abstain_rate": round(abst_rate, 2),
        }

    # Positive subgroup recall
    pos_subgroups = {
        "duo_boost_client (with solo)": [a for a in eval_ids if a.startswith("p2_client_")],
        "duo_only_boosted (abstained)": [a for a in eval_ids if a.startswith("p2_duoonly_boost_")],
        "derank_stack": [a for a in eval_ids if a.startswith("p2_derank_")],
    }
    print(f"\n=== Positive Subgroup Recall & Confidence (@ thr={thr5:.4f}) ===")
    pos_diag = {}
    for pname, ids in pos_subgroups.items():
        scores = np.array([results[a].collusion_risk for a in ids])
        confs = np.array([results[a].confidence for a in ids])
        abst_rate = float(np.mean([results[a].abstained for a in ids]))
        rec = float(np.mean(scores > thr5))
        print(
            f"  - {pname:34s} (n={len(ids):2d}): Recall={rec:.4f} | "
            f"mean_risk={float(np.mean(scores)):.4f} | mean_conf={float(np.mean(confs)):.3f} | abstain={abst_rate:.2f}"
        )
        pos_diag[pname] = {
            "n": len(ids),
            "recall_at_5pct_global_thr": round(rec, 4),
            "mean_risk": round(float(np.mean(scores)), 4),
            "mean_confidence": round(float(np.mean(confs)), 3),
            "abstain_rate": round(abst_rate, 2),
        }

    out_dir = ROOT / "outputs" / "pillar2"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "note": "Expert-rule heuristic evaluated on synthetic simulator; NOT a trained ML model or real-world performance claim.",
        "overall": overall_rep,
        "non_abstained_subset": confident_rep,
        "abstained_count": len(abstain_ids),
        "single_feature_standalone_auc": single_auc_table,
        "negative_subgroup_diagnostics": subgroup_diag,
        "positive_subgroup_diagnostics": pos_diag,
    }
    (out_dir / "pillar2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
