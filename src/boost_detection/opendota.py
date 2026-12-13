"""OpenDota public API collector and MatchRecord adapter for real 5v5 trajectories."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any

import httpx
import numpy as np

from boost_detection.schema import AccountTrajectory, MatchRecord

OPENDOTA_BASE_URL = "https://api.opendota.com/api"


def _map_rank_tier_to_27(rank_tier: int | float | None) -> int:
    """Map OpenDota rank_tier (11=Herald1 .. 80=Immortal) into [1, 27]."""
    if rank_tier is None or rank_tier <= 0:
        return 10  # Neutral fallback when rank_tier is hidden
    # OpenDota encodes medal in tens (1..8) and stars in ones (1..5)
    medal = int(rank_tier) // 10
    star = int(rank_tier) % 10
    if medal >= 8:
        return 26
    ordinal = (medal - 1) * 5 + max(1, min(star, 5))  # 1..35
    scaled = 1 + (ordinal - 1) * (25.0 / 34.0)
    return int(np.clip(round(scaled), 1, 27))


def _primary_hero_role(hero_meta: dict[str, Any]) -> str:
    roles = hero_meta.get("roles") or []
    if "Carry" in roles:
        return "Carry"
    if "Initiator" in roles:
        return "Initiator"
    if "Nuker" in roles:
        return "Nuker"
    if "Support" in roles:
        return "Support"
    return str(roles[0]) if roles else "Flex"


def opendota_match_to_record(
    account_id: str,
    raw: dict[str, Any],
    heroes_by_id: dict[int, dict[str, Any]],
) -> MatchRecord | None:
    """Convert one OpenDota `/players/{id}/matches` entry to unified MatchRecord."""
    start_time = raw.get("start_time")
    duration = raw.get("duration")
    hero_id = raw.get("hero_id")
    player_slot = raw.get("player_slot")
    radiant_win = raw.get("radiant_win")

    if (
        start_time is None
        or duration is None
        or duration < 300
        or hero_id is None
        or player_slot is None
        or radiant_win is None
    ):
        return None

    gpm = raw.get("gold_per_min")
    xpm = raw.get("xp_per_min")
    hero_dmg = raw.get("hero_damage")
    last_hits = raw.get("last_hits")
    # Skip unparsed/incomplete matches if core combat telemetry is absent
    if gpm is None or hero_dmg is None or last_hits is None:
        return None

    mins = max(float(duration) / 60.0, 1.0)
    is_radiant = int(player_slot) < 128
    won = bool(is_radiant == bool(radiant_win))

    leaver = int(raw.get("leaver_status") or 0)
    surrendered = bool(leaver >= 2 or (not won and duration < 1100))

    rounds_played = max(5, int(round(mins)))
    rounds_won = rounds_played if won else max(0, int(round(rounds_played * 0.35)))

    avg_rank = raw.get("average_rank")
    tier_int = _map_rank_tier_to_27(avg_rank)
    lobby_tier = float(tier_int)

    hero_meta = heroes_by_id.get(int(hero_id), {})
    hero_name = str(hero_meta.get("localized_name", f"hero_{hero_id}"))
    role = _primary_hero_role(hero_meta)

    # Map Dota economy/damage/CS into unified combat intensity scales
    acs_proxy = float(max(0.0, 0.55 * float(gpm) + 0.45 * float(xpm or gpm)))
    adr_proxy = float(max(0.0, float(hero_dmg) / mins))
    cs_per_min = float(last_hits) / mins
    hs_proxy = float(np.clip(cs_per_min / 12.0, 0.01, 0.99))

    party_size = raw.get("party_size")
    party_id = f"ps_{party_size}" if party_size and int(party_size) > 1 else None

    return MatchRecord(
        match_id=str(raw["match_id"]),
        account_id=str(account_id),
        timestamp=datetime.fromtimestamp(int(start_time), tz=timezone.utc),
        map_id=f"dota_mode_{raw.get('game_mode', 22)}",
        character_id=hero_name,
        role=role,
        competitive_tier=tier_int,
        lobby_avg_tier=lobby_tier,
        won=won,
        rounds_played=rounds_played,
        rounds_won=rounds_won,
        surrendered=surrendered,
        acs=acs_proxy,
        kills=int(max(0, raw.get("kills") or 0)),
        deaths=int(max(0, raw.get("deaths") or 0)),
        assists=int(max(0, raw.get("assists") or 0)),
        adr=adr_proxy,
        hs_pct=hs_proxy,
        party_id=party_id,
    )


class OpenDotaCollector:
    """Rate-limited client for fetching real 5v5 ranked trajectories from OpenDota."""

    def __init__(self, min_interval_sec: float = 1.15, timeout_sec: float = 20.0) -> None:
        self.min_interval_sec = min_interval_sec
        self._last_req = 0.0
        self.client = httpx.Client(base_url=OPENDOTA_BASE_URL, timeout=timeout_sec)

    def close(self) -> None:
        self.client.close()

    def _get_json(self, path: str, params: dict[str, Any] | list[tuple[str, Any]] | None = None) -> Any:
        for attempt in range(4):
            elapsed = time.monotonic() - self._last_req
            if elapsed < self.min_interval_sec:
                time.sleep(self.min_interval_sec - elapsed)
            self._last_req = time.monotonic()
            resp = self.client.get(path, params=params)
            if resp.status_code == 429:
                wait_s = 15.0 * (attempt + 1)
                print(f"   [OpenDota 429 rate-limit] sleeping {wait_s:.0f}s...")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"Failed OpenDota request after retries: {path}")

    def fetch_heroes(self) -> dict[int, dict[str, Any]]:
        data = self._get_json("/heroes")
        return {int(h["id"]): h for h in data}

    def fetch_player_lifetime_wl(self, account_id: int) -> dict[str, int]:
        """Fetch lifetime win/lose counts (external non-trajectory smurf proxy)."""
        data = self._get_json(f"/players/{account_id}/wl")
        win = int(data.get("win") or 0)
        lose = int(data.get("lose") or 0)
        return {"win": win, "lose": lose, "total_games": win + lose}

    def sample_ranked_account_ids(
        self,
        target_accounts: int = 180,
        max_match_lookups: int = 90,
        seed: int = 42,
    ) -> list[int]:
        """Discover diverse public ranked account IDs across skill tiers."""
        rng = np.random.default_rng(seed)
        # Fetch 3 pages of /publicMatches so we have plenty of diverse accounts
        pub_matches: list[dict[str, Any]] = []
        less_than_id: int | None = None
        for _ in range(3):
            params = {"less_than_match_id": less_than_id} if less_than_id else None
            page = self._get_json("/publicMatches", params=params)
            if not page:
                break
            pub_matches.extend(page)
            less_than_id = min(int(m["match_id"]) for m in page)

        ranked_mids = [
            m
            for m in pub_matches
            if m.get("lobby_type") == 7 and m.get("avg_rank_tier") is not None
        ]
        if not ranked_mids:
            ranked_mids = list(pub_matches)

        # Deduplicate match_ids, sort by rank tier, and stride-sample across tiers
        seen_mids: set[int] = set()
        unique_mids = []
        for m in ranked_mids:
            mid = int(m["match_id"])
            if mid not in seen_mids:
                seen_mids.add(mid)
                unique_mids.append(m)

        unique_mids.sort(key=lambda m: int(m.get("avg_rank_tier") or 40))
        if len(unique_mids) > max_match_lookups:
            indices = np.linspace(0, len(unique_mids) - 1, max_match_lookups, dtype=int)
            sampled = [unique_mids[int(i)] for i in indices]
        else:
            sampled = unique_mids

        rng.shuffle(sampled)
        seen: set[int] = set()
        account_ids: list[int] = []

        for pm in sampled:
            if len(account_ids) >= target_accounts:
                break
            mid = pm["match_id"]
            try:
                detail = self._get_json(f"/matches/{mid}")
            except Exception as exc:
                print(f"   [warn] match {mid} fetch skipped: {exc}")
                continue
            for p in detail.get("players", []):
                aid = p.get("account_id")
                if aid is not None and int(aid) > 0 and int(aid) not in seen:
                    seen.add(int(aid))
                    account_ids.append(int(aid))
                    if len(account_ids) >= target_accounts:
                        break

        return account_ids

    def fetch_player_trajectory(
        self,
        account_id: int,
        heroes_by_id: dict[int, dict[str, Any]],
        limit: int = 100,
        min_matches: int = 55,
    ) -> AccountTrajectory | None:
        """Fetch recent ranked 5v5 matches for one account and convert to AccountTrajectory."""
        params: list[tuple[str, Any]] = [
            ("lobby_type", 7),
            ("significant", 1),
            ("limit", limit),
            ("project", "gold_per_min"),
            ("project", "xp_per_min"),
            ("project", "hero_damage"),
            ("project", "last_hits"),
            ("project", "average_rank"),
            ("project", "party_size"),
            ("project", "leaver_status"),
            ("project", "kills"),
            ("project", "deaths"),
            ("project", "assists"),
            ("project", "hero_id"),
            ("project", "start_time"),
            ("project", "duration"),
            ("project", "player_slot"),
            ("project", "radiant_win"),
            ("project", "game_mode"),
        ]
        raw_matches = self._get_json(f"/players/{account_id}/matches", params=params)
        records: list[MatchRecord] = []
        acct_str = f"od_{account_id}"
        for rm in raw_matches:
            rec = opendota_match_to_record(acct_str, rm, heroes_by_id)
            if rec is not None:
                records.append(rec)

        records.sort(key=lambda m: m.timestamp)
        # Deduplicate match_ids while keeping chronological order
        deduped: list[MatchRecord] = []
        seen_mids: set[str] = set()
        for r in records:
            if r.match_id not in seen_mids:
                seen_mids.add(r.match_id)
                deduped.append(r)

        if len(deduped) < min_matches:
            return None
        return AccountTrajectory(account_id=acct_str, matches=deduped, eval_label=None)
