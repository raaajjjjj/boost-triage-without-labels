"""Unit tests for the Lichess MatchRecord adapter."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.lichess import lichess_game_to_record


class LichessAdapterTests(unittest.TestCase):
    def test_lichess_game_conversion(self) -> None:
        raw = {
            "id": "ab12cd34",
            "rated": True,
            "perf": "blitz",
            "createdAt": 1760000000000,
            "lastMoveAt": 1760000240000,
            "status": "mate",
            "winner": "white",
            "moves": "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6",
            "opening": {"eco": "C70", "name": "Ruy Lopez"},
            "players": {
                "white": {
                    "user": {"name": "TargetUser"},
                    "rating": 1820,
                    "ratingDiff": 7,
                    "analysis": {"accuracy": 91.5, "acpl": 18},
                },
                "black": {
                    "user": {"name": "OpponentUser"},
                    "rating": 1810,
                    "ratingDiff": -7,
                },
            },
        }
        rec = lichess_game_to_record("TargetUser", raw)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertTrue(rec.won)
        self.assertEqual(rec.character_id, "C70")
        self.assertEqual(rec.role, "blitz")
        self.assertAlmostEqual(rec.hs_pct, 0.35 + 7 * 0.012, places=3)


if __name__ == "__main__":
    unittest.main()
