"""Unit and integration tests for Pillar 2 co-queue expert-rule heuristic."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.pillar2_graph import (
    beta_posterior_prob_gt,
    score_party_collusion,
    simulate_party_ecosystem,
)


class Pillar2Tests(unittest.TestCase):
    def test_beta_posterior_smooth_and_monotonic(self) -> None:
        # Larger sample size at identical 70% vs 50% rates should yield higher certainty
        p_small = beta_posterior_prob_gt(7, 10, 5, 10)
        p_large = beta_posterior_prob_gt(21, 30, 15, 30)
        self.assertGreater(p_small, 0.70)
        self.assertGreater(p_large, p_small)
        # Zero lift should sit near 0.50 without discontinuous cliffs
        self.assertAlmostEqual(beta_posterior_prob_gt(10, 20, 15, 30), 0.50, places=2)

    def test_party_graph_separates_and_abstains_without_solo(self) -> None:
        trajs, gt = simulate_party_ecosystem(
            n_solo_clean=15,
            n_friend_duos=6,
            n_legal_rank_gap_friends=6,
            n_hot_friend_duos=4,
            n_high_acs_50wr_duos=4,
            n_duo_only_clean=2,
            n_boosted_duos=8,
            n_duo_only_boosted=2,
            n_derank_stacks=2,
            n_matches=55,
            seed=7,
        )
        res = score_party_collusion(trajs, min_shared_matches=3, min_solo_matches=6)
        eval_ids = [aid for aid, lbl in gt.items() if lbl != "duo_booster_alt"]
        y_true = np.array([0 if gt[aid] == "clean" else 1 for aid in eval_ids])
        y_score = np.array([res[aid].collusion_risk for aid in eval_ids])

        self.assertGreater(float(roc_auc_score(y_true, y_score)), 0.78)
        self.assertEqual(res["p2_client_000"].suspected_partner_id, "p2_carryalt_000")

        # Duo-only accounts (n_solo < 6) must trigger abstain state & lower confidence
        duo_only = res["p2_duoonly_clean_u_000"]
        self.assertTrue(duo_only.abstained)
        self.assertIsNotNone(duo_only.abstain_reason)
        self.assertLess(duo_only.confidence, 0.6)
        self.assertIsNone(duo_only.top_partner.win_rate_lift)
        self.assertGreater(duo_only.top_partner.beta_lift_prob, 0.5)


if __name__ == "__main__":
    unittest.main()
