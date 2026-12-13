"""Unit tests for the OpenDota 5v5 MatchRecord adapter."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.opendota import _map_rank_tier_to_27, opendota_match_to_record


class OpenDotaAdapterTests(unittest.TestCase):
    def test_rank_mapping_bounds(self) -> None:
        self.assertEqual(_map_rank_tier_to_27(11), 1)
        self.assertEqual(_map_rank_tier_to_27(80), 26)
        self.assertEqual(_map_rank_tier_to_27(None), 10)

    def test_match_conversion(self) -> None:
        heroes = {
            1: {"id": 1, "localized_name": "Anti-Mage", "roles": ["Carry", "Escape"]}
        }
        raw = {
            "match_id": 999111222,
            "player_slot": 128,  # Dire
            "radiant_win": False,  # Dire won
            "duration": 2100,  # 35 min
            "game_mode": 22,
            "hero_id": 1,
            "start_time": 1760000000,
            "kills": 11,
            "deaths": 3,
            "assists": 7,
            "gold_per_min": 680,
            "xp_per_min": 740,
            "hero_damage": 28000,
            "last_hits": 310,
            "average_rank": 53,
            "party_size": 2,
            "leaver_status": 0,
        }
        rec = opendota_match_to_record("od_123", raw, heroes)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertTrue(rec.won)
        self.assertEqual(rec.character_id, "Anti-Mage")
        self.assertEqual(rec.role, "Carry")
        self.assertEqual(rec.party_id, "ps_2")
        self.assertAlmostEqual(rec.adr, 800.0, places=2)


if __name__ == "__main__":
    unittest.main()
