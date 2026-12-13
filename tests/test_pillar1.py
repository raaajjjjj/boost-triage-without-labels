"""Unit and integration tests for Pillar 1 behavioral verification."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.datasets import build_self_supervised_pairs
from boost_detection.dossier import build_dossier_dict, render_dossier_markdown
from boost_detection.evaluate import evaluate_detector, paired_bootstrap_comparison
from boost_detection.features import FEATURE_NAMES, extract_window_pair_features
from boost_detection.loader import load_trajectories_from_jsonl, save_trajectories_to_jsonl
from boost_detection.model import (
    DiscontinuityBaseline,
    SelfSupervisedSwapVerifier,
    precompute_account_windows,
)
from boost_detection.schema import BoostArchetype
from boost_detection.simulator import simulate_account, simulate_corpus
from boost_detection.utb import UTBVerifier


def test_feature_extraction_completeness_and_shift_sensitivity() -> None:
    rng = np.random.default_rng(123)
    clean = simulate_account(rng, "acct_clean", n_matches=60, archetype=BoostArchetype.CLEAN)
    swapped = simulate_account(rng, "acct_swap", n_matches=80, archetype=BoostArchetype.ACCOUNT_SWAP)

    ms_clean = clean.sorted_matches()
    feats_clean = extract_window_pair_features(ms_clean[:25], ms_clean[25:37])
    assert set(feats_clean.keys()) == set(FEATURE_NAMES)
    assert all(np.isfinite(v) for v in feats_clean.values())

    cp = swapped.eval_label.changepoint_idx
    assert cp is not None
    ms_swap = swapped.sorted_matches()
    feats_swap = extract_window_pair_features(ms_swap[cp - 25 : cp], ms_swap[cp : cp + 12])
    assert set(feats_swap.keys()) == set(FEATURE_NAMES)
    assert len(FEATURE_NAMES) == 36
    assert feats_swap["perf_composite_z"] > 0.3

    from boost_detection.utb import _causal_smooth_logits
    sm = _causal_smooth_logits(np.array([0.0, 0.0, 2.0]))
    assert sm[-1] > 1.0  # No boundary zero-pad collapse


def test_self_supervised_pairs_ignore_eval_labels() -> None:
    rng = np.random.default_rng(7)
    train_accounts = [
        simulate_account(rng, f"t_{i}", n_matches=65, archetype=BoostArchetype.CLEAN)
        for i in range(12)
    ]
    for a in train_accounts:
        a.eval_label = None

    ds = build_self_supervised_pairs(
        train_accounts, baseline_len=25, candidate_len=12, pairs_per_account=3, seed=7
    )
    assert ds.X.shape == (12 * 3 * 2, len(FEATURE_NAMES))
    assert int((ds.y == 0).sum()) == int((ds.y == 1).sum())


def test_end_to_end_pipeline_and_jsonl_roundtrip() -> None:
    train_accts, eval_accts = simulate_corpus(
        n_clean_train=60,
        n_eval_clean=30,
        n_eval_per_boost=10,
        n_matches=75,
        seed=99,
    )
    ds = build_self_supervised_pairs(
        train_accts, baseline_len=25, candidate_len=12, pairs_per_account=4, seed=99
    )
    verifier = SelfSupervisedSwapVerifier(
        model_type="xgboost", baseline_len=25, candidate_len=12, stride=3
    ).fit(ds)
    utb = UTBVerifier(baseline_len=25, candidate_len=12, stride=3, n_cv_splits=2).fit(
        ds, train_accounts=train_accts
    )

    precomputed = {
        a.account_id: precompute_account_windows(a, baseline_len=25, candidate_len=12, stride=3)
        for a in eval_accts
    }
    report = evaluate_detector(verifier, eval_accts, "TestVerifier", precomputed, n_boot=50)
    utb_report = evaluate_detector(utb, eval_accts, "UTB", precomputed, n_boot=50)
    disc_report = evaluate_detector(
        DiscontinuityBaseline(25, 12, 3), eval_accts, "DiscAblation", precomputed, n_boot=50
    )
    assert report.roc_auc > 0.78
    assert utb_report.roc_auc > 0.80
    assert utb_report.pr_auc > 0.75
    assert disc_report.roc_auc_ci.ci_low <= disc_report.roc_auc <= disc_report.roc_auc_ci.ci_high
    assert len(utb_report.fpr_curve) == 5
    assert utb_report.fpr_curve[0].queue_size_per_10k > 0.0
    assert utb.tuning_summary is not None
    direct_scan = utb.scan_account(eval_accts[0])
    assert abs(direct_scan.risk_score - utb_report.scan_results[0].risk_score) < 1e-6

    y_t = np.array([0 if a.eval_label.archetype == BoostArchetype.CLEAN else 1 for a in eval_accts])
    s_u = np.array([s.risk_score for s in utb_report.scan_results])
    s_d = np.array([s.risk_score for s in disc_report.scan_results])
    pdiff = paired_bootstrap_comparison(y_t, s_u, s_d, "UTB", "Disc", n_boot=50)
    assert pdiff.delta_roc_auc.ci_low <= pdiff.delta_roc_auc.estimate <= pdiff.delta_roc_auc.ci_high

    top_scan = max(report.scan_results, key=lambda s: s.risk_score)
    dossier = build_dossier_dict(top_scan, report.threshold_at_5pct_fpr)
    md = render_dossier_markdown(dossier)
    assert top_scan.account_id in md

    with tempfile.TemporaryDirectory() as td:
        jsonl_path = Path(td) / "sample.jsonl"
        save_trajectories_to_jsonl(eval_accts[:3], jsonl_path)
        reloaded = load_trajectories_from_jsonl(jsonl_path)
        assert len(reloaded) == 3
        assert len(reloaded[0].matches) == len(eval_accts[0].matches)

    # Verify Pillar 1 ignores partyId matches and abstains on duo-only accounts
    from datetime import timedelta
    from boost_detection.schema import AccountTrajectory
    base_clean = [m.model_copy(update={"party_id": None}) for m in eval_accts[0].sorted_matches()]
    solo_only_acct = AccountTrajectory(account_id="solo_only_ref", matches=base_clean)
    party_contaminated = AccountTrajectory(
        account_id="party_contaminated",
        matches=base_clean
        + [
            m.model_copy(
                update={
                    "match_id": f"party_extra_{i}",
                    "timestamp": base_clean[-1].timestamp + timedelta(hours=i + 1),
                    "acs": 410.0,
                    "kills": 34,
                    "deaths": 8,
                    "won": True,
                    "party_id": "duo_friend_party",
                }
            )
            for i, m in enumerate(base_clean[:20])
        ],
    )
    assert abs(utb.scan_account(solo_only_acct).risk_score - utb.scan_account(party_contaminated).risk_score) < 1e-6

    duo_only_acct = AccountTrajectory(
        account_id="duo_only_acct",
        matches=[m.model_copy(update={"party_id": "duo_1"}) if i >= 10 else m for i, m in enumerate(base_clean[:45])],
    )
    abs_res = utb.scan_account(duo_only_acct)
    assert abs_res.abstained is True
    assert abs_res.confidence == 0.0
    assert abs_res.risk_score == 0.0


class Pillar1Tests(unittest.TestCase):
    def test_features(self) -> None:
        test_feature_extraction_completeness_and_shift_sensitivity()

    def test_self_supervised_pairs(self) -> None:
        test_self_supervised_pairs_ignore_eval_labels()

    def test_end_to_end(self) -> None:
        test_end_to_end_pipeline_and_jsonl_roundtrip()


if __name__ == "__main__":
    unittest.main()
