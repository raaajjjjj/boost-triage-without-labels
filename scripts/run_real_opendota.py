"""Train and benchmark UTB on frozen real OpenDota 5v5 trajectories + proxy positives."""

from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.datasets import (
    _align_repertoire_and_schedule,
    _anchor_tier_context,
    _splice_toggling_window,
    build_self_supervised_pairs,
)
from boost_detection.dossier import write_dossier_report
from boost_detection.evaluate import (
    EvaluationReport,
    evaluate_detector,
    paired_bootstrap_comparison,
)
from boost_detection.features import estimate_role_baselines
from boost_detection.loader import (
    load_trajectories_from_jsonl,
    save_frozen_cohort,
    save_trajectories_to_jsonl,
)
from boost_detection.model import (
    DiscontinuityBaseline,
    SelfSupervisedSwapVerifier,
    StatisticalAnomalyBaseline,
    precompute_account_windows,
)
from boost_detection.schema import AccountLabel, AccountTrajectory, BoostArchetype
from boost_detection.utb import UTBVerifier


def _filter_active_recent_accounts(
    accounts: list[AccountTrajectory],
    min_matches: int = 55,
    max_span_days: int = 365,
) -> list[AccountTrajectory]:
    """Keep active accounts with recent non-dormant ranked histories."""
    active: list[AccountTrajectory] = []
    for acct in accounts:
        ms = acct.sorted_matches()
        if len(ms) < min_matches:
            continue
        latest = ms[-1].timestamp
        recent = [m for m in ms if (latest - m.timestamp).days <= max_span_days]
        if len(recent) >= min_matches:
            active.append(AccountTrajectory(account_id=acct.account_id, matches=recent))
    return active


def _is_low_lifetime_high_rank_smurf_proxy(
    acct: AccountTrajectory,
    wl_map: dict[str, dict[str, int]],
    max_lifetime_games: int = 800,
    min_median_tier: float = 18.0,
) -> bool:
    """External non-leaking smurf proxy: high rank with low lifetime match count.

    Uses ONLY external `/players/{id}/wl` lifetime game totals + median tier,
    never win-rate trends or rank velocity used in trajectory features.
    Not a confirmed Valve/OpenDota ban label.
    """
    wl = wl_map.get(acct.account_id)
    if not wl:
        return False
    total_games = int(wl.get("total_games", 0))
    if total_games <= 0 or total_games > max_lifetime_games:
        return False
    ms = acct.sorted_matches()
    if float(np.mean([m.competitive_tier == 10 for m in ms[:25]])) >= 0.3:
        return False
    med_tier = float(np.median([m.competitive_tier for m in ms]))
    return med_tier >= min_median_tier


def _build_real_splice_eval_cohort(
    held_out: list[AccountTrajectory],
    seed: int = 123,
) -> list[AccountTrajectory]:
    """Create a 100% real-match evaluation cohort from held-out OpenDota accounts."""
    rng = np.random.default_rng(seed)
    eval_cohort: list[AccountTrajectory] = []

    sorted_accounts = []
    solo_accounts = []
    tiers = []
    for acct in held_out:
        ms = acct.sorted_matches()
        if len(ms) < 55:
            continue
        solo_ms = [m for m in ms if m.party_id is None]
        sorted_accounts.append((acct.account_id, ms))
        solo_accounts.append((acct.account_id, solo_ms))
        tiers.append(float(np.median([m.competitive_tier for m in ms])))
        eval_cohort.append(
            AccountTrajectory(
                account_id=acct.account_id,
                matches=ms,
                eval_label=AccountLabel(archetype=BoostArchetype.CLEAN),
            )
        )

    tier_arr = np.array(tiers)
    known_low = [
        i
        for i, t in enumerate(tier_arr)
        if 1.0 <= t <= 17.5 and abs(t - 10.0) > 0.1 and len(solo_accounts[i][1]) >= 45
    ]
    known_high = [
        i for i, t in enumerate(tier_arr) if t >= 22.0 and len(solo_accounts[i][1]) >= 25
    ]
    if not known_low or not known_high:
        eligible = [i for i in range(len(tier_arr)) if len(solo_accounts[i][1]) >= 45]
        order = sorted(eligible, key=lambda i: tier_arr[i])
        known_low = order[: max(1, len(order) // 3)]
        known_high = order[-max(1, len(order) // 3) :]

    def _make_spliced(
        base_idx: int,
        donor_idx: int,
        arch: BoostArchetype,
        suffix: str,
    ) -> AccountTrajectory:
        base_id, base_ms = solo_accounts[base_idx]
        _, donor_ms = solo_accounts[donor_idx]
        cp = max(30, len(base_ms) - 22)
        tail_len = len(base_ms) - cp

        owner_prefix = base_ms[:cp]
        owner_tail = base_ms[cp:]
        donor_slice_start = int(rng.integers(0, max(1, len(donor_ms) - tail_len + 1)))
        donor_tail = _anchor_tier_context(
            donor_ms[donor_slice_start : donor_slice_start + tail_len], owner_tail
        )

        if arch == BoostArchetype.TOGGLING:
            mixed = _splice_toggling_window(rng, owner_tail, donor_tail)
            new_tail = [
                m.model_copy(
                    update={
                        "account_id": f"{base_id}_{suffix}",
                        "timestamp": owner_tail[i].timestamp,
                    }
                )
                for i, m in enumerate(mixed)
            ]
        elif arch == BoostArchetype.STEALTH_BOOST:
            aligned = _align_repertoire_and_schedule(donor_tail, owner_tail)
            new_tail = [
                m.model_copy(update={"account_id": f"{base_id}_{suffix}"})
                for m in aligned
            ]
        else:
            new_tail = []
            for i, m in enumerate(donor_tail):
                orig_ts = owner_tail[i].timestamp
                donor_ts = m.timestamp
                merged_ts = orig_ts.replace(
                    hour=donor_ts.hour,
                    minute=donor_ts.minute,
                    second=donor_ts.second,
                )
                new_tail.append(
                    m.model_copy(
                        update={
                            "account_id": f"{base_id}_{suffix}",
                            "timestamp": merged_ts,
                        }
                    )
                )

        fixed_tail = []
        prev_ts = owner_prefix[-1].timestamp
        for m in new_tail:
            ts = m.timestamp
            if ts <= prev_ts:
                ts = prev_ts + timedelta(minutes=40)
            prev_ts = ts
            fixed_tail.append(m.model_copy(update={"timestamp": ts}))

        combined = [
            m.model_copy(update={"account_id": f"{base_id}_{suffix}"})
            for m in owner_prefix
        ] + fixed_tail

        return AccountTrajectory(
            account_id=f"{base_id}_{suffix}",
            matches=combined,
            eval_label=AccountLabel(
                archetype=arch,
                changepoint_idx=cp,
                booster_tier_delta=int(round(tier_arr[donor_idx] - tier_arr[base_idx])),
            ),
        )

    for idx_pos, base_idx in enumerate(known_low):
        donor_idx = int(known_high[idx_pos % len(known_high)])
        if donor_idx == base_idx:
            continue
        eval_cohort.append(
            _make_spliced(int(base_idx), donor_idx, BoostArchetype.ACCOUNT_SWAP, f"swap_{idx_pos}")
        )
        eval_cohort.append(
            _make_spliced(int(base_idx), donor_idx, BoostArchetype.TOGGLING, f"tog_{idx_pos}")
        )
        eval_cohort.append(
            _make_spliced(int(base_idx), donor_idx, BoostArchetype.STEALTH_BOOST, f"stl_{idx_pos}")
        )

    return eval_cohort


def _print_report(rep: EvaluationReport, title_suffix: str = "") -> None:
    print(f"\n=== {rep.detector_name} {title_suffix} ===")
    print(f"Cohort: {rep.n_clean} clean vs {rep.n_positive} positive (abstained={rep.abstained_count})")
    print(f"ROC-AUC (95% CI): {rep.roc_auc_ci.fmt()} | PR-AUC (95% CI): {rep.pr_auc_ci.fmt()}")
    print("  FPR     | Recall (95% CI)            | Prec @ 1:100 (95% CI)      | Queue/10k")
    for pt in rep.fpr_curve:
        print(
            f"  {pt.fpr_target*100:5.1f}%  | {pt.recall.fmt()} | "
            f"{pt.precision_at_1pct_prev.fmt()} | {pt.queue_size_per_10k:6.1f}"
        )
    if rep.archetype_recall_at_5pct_fpr:
        print(
            "By Archetype @5%FPR:",
            {k: round(v, 4) for k, v in rep.archetype_recall_at_5pct_fpr.items()},
        )
    if rep.changepoint_mae_matches is not None:
        print(
            f"Changepoint MAE: {rep.changepoint_mae_matches:.2f} "
            f"(within +/-5: {rep.changepoint_within_5_rate * 100:.1f}%)"
        )


def _report_to_dict(rep: EvaluationReport) -> dict:
    return {
        "n_clean": rep.n_clean,
        "n_positive": rep.n_positive,
        "abstained_count": rep.abstained_count,
        "roc_auc": round(rep.roc_auc, 4),
        "roc_auc_ci95": [round(rep.roc_auc_ci.ci_low, 4), round(rep.roc_auc_ci.ci_high, 4)],
        "pr_auc": round(rep.pr_auc, 4),
        "pr_auc_ci95": [round(rep.pr_auc_ci.ci_low, 4), round(rep.pr_auc_ci.ci_high, 4)],
        "fpr_curve": [
            {
                "fpr_target": pt.fpr_target,
                "recall": round(pt.recall.estimate, 4),
                "recall_ci95": [round(pt.recall.ci_low, 4), round(pt.recall.ci_high, 4)],
                "precision_at_1pct_prevalence": round(pt.precision_at_1pct_prev.estimate, 4),
                "precision_ci95": [
                    round(pt.precision_at_1pct_prev.ci_low, 4),
                    round(pt.precision_at_1pct_prev.ci_high, 4),
                ],
                "queue_size_per_10k": round(pt.queue_size_per_10k, 1),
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
    }


def main() -> None:
    frozen_dir = ROOT / "data" / "frozen"
    train_jsonl = frozen_dir / "opendota_v2_train.jsonl"
    eval_jsonl = frozen_dir / "opendota_v2_eval.jsonl"
    eval_labels = frozen_dir / "opendota_v2_eval_labels.json"
    proxy_jsonl = frozen_dir / "opendota_smurf_wl_proxy.jsonl"
    proxy_labels = frozen_dir / "opendota_smurf_wl_proxy_labels.json"

    data_path = ROOT / "data" / "real" / "opendota_ranked.jsonl"
    wl_path = ROOT / "data" / "real" / "opendota_lifetime_wl.json"
    wl_map: dict[str, dict[str, int]] = (
        json.loads(wl_path.read_text(encoding="utf-8")) if wl_path.exists() else {}
    )
    raw_accounts = load_trajectories_from_jsonl(data_path)
    active = _filter_active_recent_accounts(raw_accounts, min_matches=55, max_span_days=365)

    # Separate external low-lifetime-games + high-rank smurf proxy cleanly from train
    proxy_positives = [
        AccountTrajectory(
            account_id=a.account_id,
            matches=a.matches,
            eval_label=AccountLabel(archetype=BoostArchetype.ACCOUNT_SWAP),
        )
        for a in active
        if _is_low_lifetime_high_rank_smurf_proxy(a, wl_map)
    ]
    proxy_ids = {a.account_id for a in proxy_positives}
    non_proxy_active = [a for a in active if a.account_id not in proxy_ids]

    if train_jsonl.exists() and eval_jsonl.exists() and eval_labels.exists():
        train_accounts = load_trajectories_from_jsonl(train_jsonl)
        prev_eval = load_trajectories_from_jsonl(eval_jsonl, labels_path=eval_labels)
        held_out_clean = [
            a for a in prev_eval if a.eval_label and a.eval_label.archetype == BoostArchetype.CLEAN
        ]
        # Rebuild solo-only splices from the frozen held-out clean split (same train/eval split)
        eval_cohort = _build_real_splice_eval_cohort(held_out_clean, seed=20261213)
        save_frozen_cohort(eval_cohort, eval_jsonl, eval_labels)
        print(
            f"Loaded frozen OpenDota train ({len(train_accounts)}) & rebuilt solo-spliced eval ({len(eval_cohort)}) cohorts."
        )
    else:
        rng = np.random.default_rng(20261213)
        perm = rng.permutation(len(non_proxy_active))
        split = len(non_proxy_active) // 2
        train_accounts = [non_proxy_active[int(i)] for i in perm[:split]]
        held_out_clean = [
            AccountTrajectory(
                account_id=non_proxy_active[int(i)].account_id,
                matches=non_proxy_active[int(i)].matches,
                eval_label=AccountLabel(archetype=BoostArchetype.CLEAN),
            )
            for i in perm[split:]
        ]
        eval_cohort = _build_real_splice_eval_cohort(held_out_clean, seed=20261213)
        save_trajectories_to_jsonl(train_accounts, train_jsonl)
        save_frozen_cohort(eval_cohort, eval_jsonl, eval_labels)
        print(
            f"Froze OpenDota train ({len(train_accounts)}) & eval ({len(eval_cohort)}) cohorts to {frozen_dir}."
        )

    train_ids = {a.account_id for a in train_accounts}
    eval_clean_ids = {a.account_id for a in held_out_clean}
    assert train_ids.isdisjoint(eval_clean_ids), "OpenDota train and eval clean accounts must be disjoint!"
    assert train_ids.isdisjoint(proxy_ids), "Proxy positives must not appear in OpenDota training!"

    # Freeze non-leaking lifetime-game smurf proxy cohort
    proxy_cohort = held_out_clean + proxy_positives
    save_frozen_cohort(proxy_cohort, proxy_jsonl, proxy_labels)
    print(
        f"External Non-Leaking Smurf Proxy (<=800 lifetime games, tier>=18): "
        f"{len(proxy_positives)} accounts ({[p.account_id for p in proxy_positives]})"
    )

    role_baselines = estimate_role_baselines(train_accounts)
    print(
        "Learned real-data role ACS offsets:",
        {k: round(v, 1) for k, v in role_baselines.acs_offset.items()},
    )

    pair_ds = build_self_supervised_pairs(
        train_accounts,
        baseline_len=25,
        candidate_len=12,
        pairs_per_account=14,
        seed=42,
        role_baselines=role_baselines,
    )
    print(f"Built {len(pair_ds.y)} real self-supervised window pairs.")

    disc_ablation = DiscontinuityBaseline(25, 12, 2)
    baseline = StatisticalAnomalyBaseline(25, 12, 2)
    logreg = SelfSupervisedSwapVerifier("logreg", 25, 12, 2).fit(pair_ds, role_baselines=role_baselines)
    xgb = SelfSupervisedSwapVerifier("xgboost", 25, 12, 2).fit(pair_ds, role_baselines=role_baselines)
    utb = UTBVerifier(25, 12, 2, n_cv_splits=3, random_state=42).fit(
        pair_ds, train_accounts=train_accounts, role_baselines=role_baselines
    )

    assert utb.tuning_summary is not None
    ts = utb.tuning_summary
    print(f"UTB Real-Data Best XGB Params: {ts.best_xgb_params}")
    print(f"UTB Real-Data Meta Weights: { {k: round(v, 4) for k, v in ts.meta_weights.items()} } | Agg Policy: {ts.agg_policy}")

    precomputed_splice = {
        a.account_id: precompute_account_windows(a, 25, 12, 2, role_baselines=role_baselines)
        for a in eval_cohort
    }
    precomputed_proxy = {
        a.account_id: precompute_account_windows(a, 25, 12, 2, role_baselines=role_baselines)
        for a in proxy_cohort
    }

    detectors = [
        (disc_ablation, "Ablation: Detect Any Discontinuity"),
        (baseline, "Unsupervised Baseline"),
        (logreg, "Self-Supervised LogReg"),
        (xgb, "Self-Supervised XGBoost (Untuned)"),
        (utb, "UTB (Unboosting the Boosting)"),
    ]

    splice_summary = {}
    splice_reps: list[EvaluationReport] = []
    utb_splice_rep = None
    for det, name in detectors:
        rep = evaluate_detector(det, eval_cohort, name, precomputed_splice)
        _print_report(rep, "(Frozen Real OpenDota Splices)")
        splice_summary[name] = _report_to_dict(rep)
        splice_reps.append(rep)
        if name.startswith("UTB"):
            utb_splice_rep = rep

    assert utb_splice_rep is not None
    non_abs_mask = np.array([not s.abstained for s in utb_splice_rep.scan_results], dtype=bool)
    y_true_sp = np.array(
        [0 if a.eval_label.archetype == BoostArchetype.CLEAN else 1 for a in eval_cohort],
        dtype=np.int64,
    )[non_abs_mask]
    utb_sp_scores = np.array([s.risk_score for s in utb_splice_rep.scan_results], dtype=float)[non_abs_mask]
    print("\n=== Paired-Bootstrap Differences on OpenDota Splices (UTB minus Baseline, n_boot=2000) ===")
    splice_paired_diffs = {}
    for rep in splice_reps[:-1]:
        other = np.array([s.risk_score for s in rep.scan_results], dtype=float)[non_abs_mask]
        pd = paired_bootstrap_comparison(y_true_sp, utb_sp_scores, other, "UTB", rep.detector_name, n_boot=2000, seed=42)
        print(
            f"  UTB - {rep.detector_name:34s} | "
            f"dROC: {pd.delta_roc_auc.fmt()} (p={pd.roc_p_value:.4g}) | "
            f"dPR: {pd.delta_pr_auc.fmt()} (p={pd.pr_p_value:.4g}) | "
            f"dR@5%: {pd.delta_recall_at_5pct_fpr.fmt()} (p={pd.r5_p_value:.4g})"
        )
        splice_paired_diffs[rep.detector_name] = {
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

    proxy_summary = {}
    if proxy_positives:
        print("\n=== External Non-Leaking Smurf Case Studies (Low Lifetime Games <= 800 & Tier >= 18) ===")
        print("  Note: Too few accounts (N < 15) for statistical AUC claims; reported purely as qualitative checks.")
        clean_utb_scores = np.array(
            [
                s.risk_score
                for s, a in zip(utb_splice_rep.scan_results, eval_cohort)
                if not s.abstained and a.eval_label.archetype == BoostArchetype.CLEAN
            ]
        )
        for p in proxy_positives:
            sc = utb.scan_account(p, precomputed=precomputed_proxy[p.account_id])
            if sc.abstained:
                print(f"  - {p.account_id}: ABSTAINED ({sc.abstain_reason})")
                proxy_summary[p.account_id] = {
                    "lifetime_total_games": wl_map.get(p.account_id, {}).get("total_games"),
                    "abstained": True,
                    "abstain_reason": sc.abstain_reason,
                }
                continue
            pct = float(np.mean(clean_utb_scores <= sc.risk_score)) * 100.0
            wl = wl_map.get(p.account_id, {})
            print(
                f"  - {p.account_id} (lifetime_games={wl.get('total_games')}, win={wl.get('win')}, lose={wl.get('lose')}): "
                f"UTB={sc.risk_score:.4f} ({pct:.1f}th pct vs held-out clean)"
            )
            proxy_summary[p.account_id] = {
                "lifetime_total_games": wl.get("total_games"),
                "utb_risk_score": round(sc.risk_score, 4),
                "percentile_vs_clean": round(pct, 1),
            }

    wild_scans = [
        utb.scan_account(a, precomputed=precomputed_splice[a.account_id])
        for a in held_out_clean
        if a.account_id in precomputed_splice
    ]
    out_dir = ROOT / "outputs" / "opendota_real"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_dossier_report(wild_scans, utb_splice_rep.threshold_at_5pct_fpr, out_dir, top_k=6)
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(
            {
                "splice_benchmark": splice_summary,
                "splice_paired_diffs_vs_UTB": splice_paired_diffs,
                "lifetime_wl_smurf_proxy": proxy_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved frozen real-data benchmarks & dossiers to {out_dir}")


if __name__ == "__main__":
    main()
