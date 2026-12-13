"""Core data schemas for 5v5 behavioral trajectory analysis."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, computed_field


class BoostArchetype(str, Enum):
    """Ground-truth trajectory regime used strictly for evaluation/simulation."""

    CLEAN = "clean"
    ACCOUNT_SWAP = "account_swap"
    TOGGLING = "toggling"
    DERANK_BOOST = "derank_boost"
    STEALTH_BOOST = "stealth_boost"


class AccountLabel(BaseModel):
    """Evaluation metadata for an account trajectory (never exposed to training)."""

    archetype: BoostArchetype = BoostArchetype.CLEAN
    changepoint_idx: Optional[int] = Field(
        default=None,
        description="Match index where anomalous regime begins, if applicable.",
    )
    booster_tier_delta: int = Field(
        default=0,
        description="Approximate skill tier jump introduced by booster.",
    )


class MatchRecord(BaseModel):
    """Single competitive 5v5 match observation for a target account.

    Structured around Riot `val-match-v1` MatchDto/PlayerDto semantics so real
    opt-in Valorant data, CS2 exports, or OpenDota adapters map cleanly into it.
    """

    match_id: str
    account_id: str
    timestamp: datetime
    map_id: str
    character_id: str
    role: str
    competitive_tier: int = Field(ge=1, le=27, description="1=Iron1 .. 27=Radiant")
    lobby_avg_tier: float = Field(ge=1.0, le=27.0)
    won: bool
    rounds_played: int = Field(gt=0)
    rounds_won: int = Field(ge=0)
    surrendered: bool = False
    acs: float = Field(ge=0.0)
    kills: int = Field(ge=0)
    deaths: int = Field(ge=0)
    assists: int = Field(ge=0)
    adr: float = Field(ge=0.0)
    hs_pct: float = Field(ge=0.0, le=1.0)
    party_id: Optional[str] = None

    @computed_field
    @property
    def kd(self) -> float:
        """Kill/death ratio smoothed against zero-death matches."""
        return float(self.kills) / max(1, self.deaths)

    @computed_field
    @property
    def hour_of_day(self) -> float:
        """Fractional UTC hour in [0, 24) for schedule-shift modeling."""
        return (
            self.timestamp.hour
            + self.timestamp.minute / 60.0
            + self.timestamp.second / 3600.0
        )


class AccountTrajectory(BaseModel):
    """Chronologically ordered match history for a single account."""

    account_id: str
    matches: list[MatchRecord]
    eval_label: Optional[AccountLabel] = None

    def sorted_matches(self) -> list[MatchRecord]:
        """Return matches ordered strictly by ascending timestamp."""
        return sorted(self.matches, key=lambda m: m.timestamp)
