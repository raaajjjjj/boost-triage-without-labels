"""Lichess public API collector and MatchRecord adapter for real moderator-ban validation."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import time
from typing import Any

import httpx
import numpy as np

from boost_detection.schema import (
    AccountLabel,
    AccountTrajectory,
    BoostArchetype,
    MatchRecord,
)

LICHESS_BASE_URL = "https://lichess.org"


def _map_chess_rating_to_27(rating: int | float | None) -> int:
    if rating is None:
        return 12
    scaled = 1.0 + ((float(rating) - 700.0) / 1800.0) * 26.0
    return int(np.clip(round(scaled), 1, 27))


def lichess_game_to_record(
    username: str,
    raw: dict[str, Any],
) -> MatchRecord | None:
    """Convert a Lichess NDJSON game object into a MatchRecord."""
    if not raw.get("rated", False):
        return None
    created_ms = raw.get("createdAt")
    if created_ms is None:
        return None

    players = raw.get("players") or {}
    white = players.get("white") or {}
    black = players.get("black") or {}
    w_user = (white.get("user") or {}).get("name") or (white.get("user") or {}).get("id") or ""
    b_user = (black.get("user") or {}).get("name") or (black.get("user") or {}).get("id") or ""

    uname_low = username.lower()
    if str(w_user).lower() == uname_low:
        me, opp, my_color = white, black, "white"
    elif str(b_user).lower() == uname_low:
        me, opp, my_color = black, white, "black"
    else:
        return None

    my_rating = me.get("rating")
    opp_rating = opp.get("rating")
    if my_rating is None or opp_rating is None:
        return None

    winner = raw.get("winner")
    if winner == my_color:
        won = True
        perf_bonus = 400.0
    elif winner is None:
        won = False
        perf_bonus = 0.0
    else:
        won = False
        perf_bonus = -400.0

    moves_str = raw.get("moves") or ""
    n_plies = len(moves_str.split()) if moves_str else 30
    n_moves = max(1, n_plies // 2)
    status = str(raw.get("status") or "")
    surrendered = bool(status == "resign" and not won and n_moves <= 15)

    # Use ONLY universally present un-analyzed fields (never analysis.accuracy/acpl,
    # because server analysis is requested disproportionately on suspected cheaters
    # and leaks whether someone clicked "Request Computer Analysis").
    elo_perf = float(opp_rating) + perf_bonus
    rating_diff = float(me.get("ratingDiff") or 0.0)
    last_ms = raw.get("lastMoveAt") or (int(created_ms) + 180_000)
    duration_min = max(0.5, (int(last_ms) - int(created_ms)) / 60_000.0)
    pace = float(np.clip(n_moves / duration_min, 0.5, 15.0))

    acs_proxy = float(np.clip(elo_perf / 8.0, 50.0, 450.0))
    adr_proxy = float(np.clip(pace * 22.0 + n_moves * 1.4, 20.0, 400.0))
    hs_proxy = float(np.clip(0.35 + rating_diff * 0.012, 0.05, 0.90))

    opening = raw.get("opening") or {}
    eco = str(opening.get("eco") or "UNK")
    perf_pool = str(raw.get("perf") or raw.get("speed") or "blitz")

    kills_proxy = int(round(max(1.0, (acs_proxy / 35.0) + (2.0 if won else 0.0))))
    deaths_proxy = int(round(max(1.0, 6.0 - (2.0 if won else 0.0))))

    return MatchRecord(
        match_id=str(raw["id"]),
        account_id=f"li_{username.lower()}",
        timestamp=datetime.fromtimestamp(int(created_ms) / 1000.0, tz=timezone.utc),
        map_id=perf_pool,
        character_id=eco,
        role=perf_pool,
        competitive_tier=_map_chess_rating_to_27(my_rating),
        lobby_avg_tier=float(_map_chess_rating_to_27(opp_rating)),
        won=won,
        rounds_played=max(4, min(n_moves, 80)),
        rounds_won=max(4, min(n_moves, 80)) if won else max(0, min(n_moves // 2, 30)),
        surrendered=surrendered,
        acs=acs_proxy,
        kills=kills_proxy,
        deaths=deaths_proxy,
        assists=int(round(pace)),
        adr=adr_proxy,
        hs_pct=hs_proxy,
        party_id=None,
    )


class LichessCollector:
    """Rate-limited public Lichess collector for clean vs. tosViolation cohorts."""

    def __init__(self, min_interval_sec: float = 0.8, timeout_sec: float = 25.0) -> None:
        self.min_interval_sec = min_interval_sec
        self._last_req = 0.0
        self.client = httpx.Client(
            base_url=LICHESS_BASE_URL,
            timeout=timeout_sec,
            headers={"User-Agent": "BoostDetectionResearch/0.1"},
        )

    def close(self) -> None:
        self.client.close()

    def _wait(self) -> None:
        elapsed = time.monotonic() - self._last_req
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_req = time.monotonic()

    def discover_labeled_usernames(
        self,
        max_tournaments: int = 18,
        per_tournament: int = 150,
    ) -> tuple[list[str], list[str]]:
        """Scan recent Arena tournaments + batch /api/users to find tosViolation & clean users."""
        self._wait()
        t_resp = self.client.get("/api/tournament", headers={"Accept": "application/json"})
        t_resp.raise_for_status()
        finished = t_resp.json().get("finished") or []

        usernames: list[str] = []
        seen: set[str] = set()
        for t in finished[:max_tournaments]:
            tid = t.get("id")
            if not tid:
                continue
            self._wait()
            r = self.client.get(
                f"/api/tournament/{tid}/results",
                params={"nb": per_tournament},
                headers={"Accept": "application/x-ndjson"},
            )
            if r.status_code != 200:
                continue
            for line in r.text.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                uname = row.get("username")
                if uname and uname.lower() not in seen:
                    seen.add(uname.lower())
                    usernames.append(str(uname))

        tos_users: list[str] = []
        clean_users: list[str] = []
        for i in range(0, len(usernames), 300):
            batch = usernames[i : i + 300]
            self._wait()
            u_resp = self.client.post(
                "/api/users",
                content=",".join(batch),
                headers={"Accept": "application/json", "Content-Type": "text/plain"},
            )
            if u_resp.status_code != 200:
                continue
            for uobj in u_resp.json():
                if uobj.get("disabled"):
                    continue
                uname = uobj.get("username") or uobj.get("id")
                if not uname:
                    continue
                if uobj.get("tosViolation", False):
                    tos_users.append(str(uname))
                else:
                    clean_users.append(str(uname))

        return clean_users, tos_users

    def discover_tos_from_opponents(
        self,
        seed_usernames: list[str],
        target_tos: int = 35,
        games_per_seed: int = 150,
    ) -> list[str]:
        """Find real tosViolation accounts by scanning past opponents of active players."""
        opponents: list[str] = []
        seen_opps: set[str] = {u.lower() for u in seed_usernames}

        for seed in seed_usernames:
            self._wait()
            resp = self.client.get(
                f"/api/games/user/{seed}",
                params={"max": games_per_seed, "rated": "true", "perfType": "bullet,blitz,rapid", "moves": "false"},
                headers={"Accept": "application/x-ndjson"},
            )
            if resp.status_code != 200:
                continue
            for line in resp.text.splitlines():
                if not line.strip():
                    continue
                g = json.loads(line)
                for color in ("white", "black"):
                    u = ((g.get("players") or {}).get(color) or {}).get("user") or {}
                    uname = u.get("name") or u.get("id")
                    if uname and str(uname).lower() not in seen_opps:
                        seen_opps.add(str(uname).lower())
                        opponents.append(str(uname))
            if len(opponents) >= 7500:
                break

        tos_users: list[str] = []
        for i in range(0, len(opponents), 300):
            if len(tos_users) >= target_tos * 2:
                break
            batch = opponents[i : i + 300]
            self._wait()
            u_resp = self.client.post(
                "/api/users",
                content=",".join(batch),
                headers={"Accept": "application/json", "Content-Type": "text/plain"},
            )
            if u_resp.status_code != 200:
                continue
            for uobj in u_resp.json():
                if uobj.get("tosViolation", False):
                    uname = uobj.get("username") or uobj.get("id")
                    if uname:
                        tos_users.append(str(uname))
        return tos_users

    def fetch_user_trajectory(
        self,
        username: str,
        is_tos_violation: bool,
        max_games: int = 90,
        min_games: int = 50,
    ) -> AccountTrajectory | None:
        self._wait()
        resp = self.client.get(
            f"/api/games/user/{username}",
            params={
                "max": max_games,
                "rated": "true",
                "perfType": "bullet,blitz,rapid",
                "opening": "true",
                "moves": "true",
            },
            headers={"Accept": "application/x-ndjson"},
        )
        if resp.status_code == 429:
            time.sleep(20.0)
            return None
        if resp.status_code != 200:
            return None

        records: list[MatchRecord] = []
        for line in resp.text.splitlines():
            if not line.strip():
                continue
            rec = lichess_game_to_record(username, json.loads(line))
            if rec is not None:
                records.append(rec)

        records.sort(key=lambda m: m.timestamp)
        if len(records) < min_games:
            return None

        arch = BoostArchetype.ACCOUNT_SWAP if is_tos_violation else BoostArchetype.CLEAN
        return AccountTrajectory(
            account_id=f"li_{username.lower()}",
            matches=records,
            eval_label=AccountLabel(archetype=arch),
        )
