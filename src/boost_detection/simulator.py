"""Realistic 5v5 Valorant-schema trajectory simulator for Pillar 1 experiments.

Generates unlabeled clean trajectories (with realistic FPS variance, organic
rank progression, form streaks, and occasional role fills) plus held-out
evaluation trajectories across boosting archetypes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import uuid

import numpy as np

from boost_detection.schema import (
    AccountLabel,
    AccountTrajectory,
    BoostArchetype,
    MatchRecord,
)

MAPS = ["Ascent", "Bind", "Haven", "Split", "Lotus", "Sunset", "Abyss"]

AGENTS_BY_ROLE: dict[str, list[str]] = {
    "Duelist": ["Jett", "Reyna", "Raze", "Iso", "Neon"],
    "Initiator": ["Sova", "Fade", "Skye", "Gekko", "Breach"],
    "Controller": ["Omen", "Clove", "Viper", "Brimstone", "Astra"],
    "Sentinel": ["Cypher", "Killjoy", "Sage", "Deadlock", "Vyse"],
}

ROLE_ACS_OFFSET: dict[str, float] = {
    "Duelist": 24.0,
    "Initiator": -4.0,
    "Controller": -10.0,
    "Sentinel": -12.0,
}

ROLE_KD_OFFSET: dict[str, float] = {
    "Duelist": 0.10,
    "Initiator": 0.0,
    "Controller": -0.04,
    "Sentinel": -0.04,
}


@dataclass
class PlayerProfile:
    """Latent behavioral profile of a human player."""

    skill_tier: float  # Continuous latent MMR in [2.0, 26.0]
    peak_hour: float  # Local-ish preferred UTC play hour [0, 24)
    hour_std: float
    primary_role: str
    secondary_role: str
    preferred_agents: list[str]
    hs_baseline: float  # Baseline headshot rate [0.10, 0.38]
    aggression: float  # Personal ACS/ADR tilt [-1.0, 1.0]
    organic_growth_per_match: float  # Natural improvement rate


def _sample_profile(
    rng: np.random.Generator,
    min_tier: float = 3.0,
    max_tier: float = 22.0,
    allow_organic_climb: bool = True,
) -> PlayerProfile:
    roles = list(AGENTS_BY_ROLE.keys())
    primary_idx, secondary_idx = rng.choice(len(roles), size=2, replace=False)
    primary_role = roles[primary_idx]
    secondary_role = roles[secondary_idx]

    prim_agents = list(
        rng.choice(AGENTS_BY_ROLE[primary_role], size=2, replace=False)
    )
    sec_agent = str(rng.choice(AGENTS_BY_ROLE[secondary_role]))

    skill_tier = float(rng.uniform(min_tier, max_tier))
    hs_baseline = float(np.clip(0.13 + 0.007 * skill_tier + rng.normal(0, 0.025), 0.10, 0.36))
    growth = float(rng.uniform(0.0, 0.035)) if (allow_organic_climb and rng.random() < 0.35) else 0.0

    return PlayerProfile(
        skill_tier=skill_tier,
        peak_hour=float(rng.uniform(0.0, 24.0)),
        hour_std=float(rng.uniform(1.6, 3.2)),
        primary_role=primary_role,
        secondary_role=secondary_role,
        preferred_agents=[str(prim_agents[0]), str(prim_agents[1]), sec_agent],
        hs_baseline=hs_baseline,
        aggression=float(rng.normal(0.0, 0.45)),
        organic_growth_per_match=growth,
    )


def _sample_timestamp(
    rng: np.random.Generator,
    current_day: datetime,
    peak_hour: float,
    hour_std: float,
    session_gap_minutes: float | None = None,
) -> datetime:
    if session_gap_minutes is not None:
        return current_day + timedelta(minutes=session_gap_minutes)
    hour = (peak_hour + rng.normal(0.0, hour_std)) % 24.0
    h = int(hour)
    m = int((hour - h) * 60.0)
    s = int(rng.integers(0, 60))
    return current_day.replace(hour=h, minute=m, second=s, microsecond=0)


def _pick_agent(
    rng: np.random.Generator,
    profile: PlayerProfile,
    explore_prob: float = 0.12,
) -> tuple[str, str]:
    r = rng.random()
    if r < 0.72:
        agent = profile.preferred_agents[0] if rng.random() < 0.6 else profile.preferred_agents[1]
        role = profile.primary_role
    elif r < (1.0 - explore_prob):
        agent = profile.preferred_agents[2]
        role = profile.secondary_role
    else:
        role = str(rng.choice(list(AGENTS_BY_ROLE.keys())))
        agent = str(rng.choice(AGENTS_BY_ROLE[role]))
    return agent, role


def _simulate_single_match(
    rng: np.random.Generator,
    account_id: str,
    match_idx: int,
    timestamp: datetime,
    actor: PlayerProfile,
    visible_tier: int,
    lobby_tier: float,
    form_state: float,
    intentional_throw: bool = False,
    party_id: str | None = None,
) -> MatchRecord:
    agent, role = _pick_agent(rng, actor)
    map_id = str(rng.choice(MAPS))

    if intentional_throw:
        won = False
        surrendered = bool(rng.random() < 0.75)
        rounds_won = int(rng.integers(0, 4))
        rounds_lost = 5 if surrendered else 13
        rounds_played = rounds_won + rounds_lost
        acs = float(np.clip(rng.normal(95.0, 25.0), 40.0, 175.0))
        deaths = int(np.clip(rng.normal(rounds_played * 0.85, 2.0), 3, 25))
        kills = int(np.clip(rng.normal(rounds_played * 0.28, 1.5), 0, 12))
        assists = int(rng.integers(0, 4))
        adr = float(np.clip(acs * 0.65 + rng.normal(0, 10.0), 25.0, 115.0))
        hs_pct = float(np.clip(actor.hs_baseline * 0.65 + rng.normal(0, 0.04), 0.04, 0.35))
        return MatchRecord(
            match_id=f"{account_id}_m{match_idx:04d}_{uuid.uuid4().hex[:6]}",
            account_id=account_id,
            timestamp=timestamp,
            map_id=map_id,
            character_id=agent,
            role=role,
            competitive_tier=int(np.clip(visible_tier, 1, 27)),
            lobby_avg_tier=float(np.clip(lobby_tier, 1.0, 27.0)),
            won=won,
            rounds_played=rounds_played,
            rounds_won=rounds_won,
            surrendered=surrendered,
            acs=acs,
            kills=kills,
            deaths=deaths,
            assists=assists,
            adr=adr,
            hs_pct=hs_pct,
            party_id=party_id,
        )

    # Skill advantage over current lobby (each tier ~ 0.45 logit in win probability)
    skill_gap = (actor.skill_tier + form_state) - lobby_tier
    win_prob = 1.0 / (1.0 + np.exp(-0.42 * skill_gap))
    won = bool(rng.random() < win_prob)

    if won:
        rounds_won = 13
        rounds_lost = int(np.clip(rng.normal(9.0 - 1.1 * max(skill_gap, -2.0), 2.5), 2, 12))
        if rounds_lost == 12 and rng.random() < 0.35:
            rounds_won, rounds_lost = 14, 12
        surrendered = False
    else:
        rounds_lost = 13
        surrendered = bool(skill_gap < -1.5 and rng.random() < 0.08)
        rounds_won = int(rng.integers(2, 6)) if surrendered else int(
            np.clip(rng.normal(9.0 + 0.9 * min(skill_gap, 2.0), 2.5), 2, 12)
        )

    rounds_played = rounds_won + rounds_lost

    # Realistic 5v5 match noise (std ~ 42 ACS) + skill gap + role offset + form
    base_acs = (
        205.0
        + 16.5 * skill_gap
        + ROLE_ACS_OFFSET[role]
        + 12.0 * actor.aggression
        + 14.0 * form_state
        + (16.0 if won else -12.0)
    )
    acs = float(np.clip(rng.normal(base_acs, 42.0), 65.0, 480.0))

    target_kd = np.clip(
        1.00
        + 0.11 * skill_gap
        + ROLE_KD_OFFSET[role]
        + 0.07 * actor.aggression
        + 0.09 * form_state
        + (0.14 if won else -0.10)
        + rng.normal(0.0, 0.28),
        0.30,
        3.20,
    )
    deaths = int(np.clip(rng.normal(rounds_played * (0.72 - 0.03 * np.clip(skill_gap, -3, 3)), 2.8), 4, 34))
    kills = int(np.clip(round(target_kd * deaths + rng.normal(0.0, 1.5)), 1, 48))
    assists = int(np.clip(rng.poisson(5.5 if role in {"Initiator", "Controller"} else 3.5), 0, 22))
    adr = float(np.clip(0.66 * acs + rng.normal(0.0, 16.0), 45.0, 320.0))
    hs_pct = float(np.clip(actor.hs_baseline + 0.008 * skill_gap + rng.normal(0.0, 0.045), 0.05, 0.55))

    return MatchRecord(
        match_id=f"{account_id}_m{match_idx:04d}_{uuid.uuid4().hex[:6]}",
        account_id=account_id,
        timestamp=timestamp,
        map_id=map_id,
        character_id=agent,
        role=role,
        competitive_tier=int(np.clip(visible_tier, 1, 27)),
        lobby_avg_tier=float(np.clip(lobby_tier, 1.0, 27.0)),
        won=won,
        rounds_played=rounds_played,
        rounds_won=rounds_won,
        surrendered=surrendered,
        acs=acs,
        kills=kills,
        deaths=deaths,
        assists=assists,
        adr=adr,
        hs_pct=hs_pct,
        party_id=party_id,
    )


def simulate_account(
    rng: np.random.Generator,
    account_id: str,
    n_matches: int = 80,
    archetype: BoostArchetype = BoostArchetype.CLEAN,
    start_date: datetime | None = None,
) -> AccountTrajectory:
    """Generate a single account trajectory under the specified regime."""
    if start_date is None:
        start_date = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(
            days=int(rng.integers(0, 60))
        )

    owner = _sample_profile(rng, min_tier=4.0, max_tier=20.0, allow_organic_climb=True)
    visible_mmr = owner.skill_tier + float(rng.normal(0.0, 0.4))
    form_state = 0.0

    changepoint_idx: int | None = None
    booster: PlayerProfile | None = None
    booster_tier_delta = 0
    derank_len = 0

    # Realistic clean behavioral drift (meta switch, weekend/work schedule shifts, and natural hot streaks)
    clean_meta_switch_idx = (
        int(rng.integers(25, max(26, n_matches - 15)))
        if archetype == BoostArchetype.CLEAN and rng.random() < 0.28
        else None
    )
    has_weekend_shift = archetype == BoostArchetype.CLEAN and rng.random() < 0.32
    weekend_hour_offset = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 6.0))
    clean_hot_streak_start = (
        int(rng.integers(24, max(25, n_matches - 14)))
        if archetype == BoostArchetype.CLEAN and rng.random() < 0.24
        else None
    )
    clean_hot_streak_len = int(rng.integers(8, 15)) if clean_hot_streak_start is not None else 0
    clean_hot_streak_boost = float(rng.uniform(0.9, 1.7)) if clean_hot_streak_start is not None else 0.0
    clean_party_start = (
        int(rng.integers(max(36, n_matches // 2), max(38, n_matches - 15)))
        if archetype == BoostArchetype.CLEAN and rng.random() < 0.18
        else None
    )

    if archetype != BoostArchetype.CLEAN:
        changepoint_idx = int(rng.integers(max(32, n_matches // 3), max(38, int(n_matches * 0.68))))
        tier_jump = int(rng.integers(1, 5))  # +1 to +4 rank tiers (subtle to strong boost)
        if archetype == BoostArchetype.STEALTH_BOOST:
            # Stealth booster mimics owner's agents/role and timezone
            tier_jump = int(rng.integers(1, 4))
            booster = PlayerProfile(
                skill_tier=float(min(26.0, owner.skill_tier + tier_jump + rng.uniform(0.0, 0.8))),
                peak_hour=(owner.peak_hour + float(rng.normal(0.0, 0.7))) % 24.0,
                hour_std=owner.hour_std,
                primary_role=owner.primary_role,
                secondary_role=owner.secondary_role,
                preferred_agents=list(owner.preferred_agents),
                hs_baseline=float(np.clip(owner.hs_baseline + 0.018 + 0.005 * tier_jump, 0.13, 0.38)),
                aggression=float(np.clip(owner.aggression + rng.uniform(0.05, 0.32), -1.0, 1.0)),
                organic_growth_per_match=0.0,
            )
        else:
            booster = _sample_profile(
                rng,
                min_tier=min(24.5, owner.skill_tier + tier_jump),
                max_tier=min(26.0, owner.skill_tier + tier_jump + 1.2),
                allow_organic_climb=False,
            )
            # Ensure timezone shift is realistic (sometimes overlapping 1.5-7.5h)
            tz_shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 7.5))
            booster.peak_hour = (owner.peak_hour + tz_shift) % 24.0

        booster_tier_delta = int(round(booster.skill_tier - owner.skill_tier))

        if archetype == BoostArchetype.DERANK_BOOST:
            derank_len = int(rng.integers(5, 9))
            changepoint_idx = max(35, changepoint_idx)

    matches: list[MatchRecord] = []
    cur_day = start_date
    prev_ts: datetime | None = None

    # Track toggling blocks
    in_boost_block = True
    block_remaining = int(rng.integers(4, 7))

    for i in range(n_matches):
        # Advance day / session realistically (1-3 matches per session)
        active_hour = owner.peak_hour
        if has_weekend_shift and cur_day.weekday() >= 5:
            active_hour = (owner.peak_hour + weekend_hour_offset) % 24.0

        if prev_ts is not None and rng.random() < 0.55:
            gap_mins = float(rng.uniform(35.0, 55.0))
            ts = _sample_timestamp(rng, prev_ts, active_hour, owner.hour_std, session_gap_minutes=gap_mins)
        else:
            cur_day = cur_day + timedelta(days=int(rng.choice([1, 1, 1, 2])))
            active_hour = (
                (owner.peak_hour + weekend_hour_offset) % 24.0
                if (has_weekend_shift and cur_day.weekday() >= 5)
                else owner.peak_hour
            )
            ts = _sample_timestamp(rng, cur_day, active_hour, owner.hour_std)

        # Organic AR(1) form drift, sustained clean hot streaks & natural improvement
        form_state = float(0.65 * form_state + rng.normal(0.0, 0.48))
        effective_form = form_state
        if (
            clean_hot_streak_start is not None
            and clean_hot_streak_start <= i < clean_hot_streak_start + clean_hot_streak_len
        ):
            effective_form += clean_hot_streak_boost
        owner.skill_tier = float(np.clip(owner.skill_tier + owner.organic_growth_per_match, 1.5, 25.5))

        # Organic mid-season agent/meta switch on clean accounts (tests false-positive resilience)
        if clean_meta_switch_idx is not None and i == clean_meta_switch_idx:
            new_role = str(rng.choice(list(AGENTS_BY_ROLE.keys())))
            new_agents = list(rng.choice(AGENTS_BY_ROLE[new_role], size=2, replace=False))
            owner.primary_role = new_role
            owner.preferred_agents[0] = str(new_agents[0])
            owner.preferred_agents[1] = str(new_agents[1])
        elif archetype == BoostArchetype.CLEAN and i > 20 and rng.random() < 0.015:
            new_role = str(rng.choice(list(AGENTS_BY_ROLE.keys())))
            owner.preferred_agents[1] = str(rng.choice(AGENTS_BY_ROLE[new_role]))

        actor = owner
        intentional_throw = False

        if archetype in (BoostArchetype.ACCOUNT_SWAP, BoostArchetype.STEALTH_BOOST) and changepoint_idx is not None and i >= changepoint_idx:
            assert booster is not None
            actor = booster
            if prev_ts is None or (ts - prev_ts).total_seconds() > 3600 * 3:
                ts = _sample_timestamp(rng, cur_day, booster.peak_hour, booster.hour_std)

        elif archetype == BoostArchetype.TOGGLING and changepoint_idx is not None and i >= changepoint_idx:
            assert booster is not None
            if block_remaining <= 0:
                in_boost_block = not in_boost_block
                block_remaining = int(rng.integers(3, 7))
            block_remaining -= 1
            actor = booster if in_boost_block else owner
            if actor is booster and (prev_ts is None or (ts - prev_ts).total_seconds() > 3600 * 3):
                ts = _sample_timestamp(rng, cur_day, booster.peak_hour, booster.hour_std)

        elif archetype == BoostArchetype.DERANK_BOOST and changepoint_idx is not None:
            assert booster is not None
            derank_start = changepoint_idx - derank_len
            if derank_start <= i < changepoint_idx:
                intentional_throw = True
            elif i >= changepoint_idx:
                actor = booster
                if prev_ts is None or (ts - prev_ts).total_seconds() > 3600 * 3:
                    ts = _sample_timestamp(rng, cur_day, booster.peak_hour, booster.hour_std)

        # Ensure strict monotonic timestamps
        if prev_ts is not None and ts <= prev_ts:
            ts = prev_ts + timedelta(minutes=int(rng.integers(32, 55)))
        prev_ts = ts

        visible_tier = int(np.clip(round(visible_mmr), 1, 27))
        lobby_tier = float(np.clip(visible_mmr + rng.normal(0.0, 0.65), 1.0, 27.0))

        # Clean players occasionally party up with friends (handled by Pillar 2, not Pillar 1)
        match_party_id: str | None = None
        if clean_party_start is not None and i >= clean_party_start and rng.random() < 0.70:
            match_party_id = f"clean_party_{account_id}"
            effective_form += 0.6

        rec = _simulate_single_match(
            rng=rng,
            account_id=account_id,
            match_idx=i,
            timestamp=ts,
            actor=actor,
            visible_tier=visible_tier,
            lobby_tier=lobby_tier,
            form_state=effective_form,
            intentional_throw=intentional_throw,
            party_id=match_party_id,
        )
        matches.append(rec)

        # Update visible MMR (~0.24 tier per win/loss, larger if performance gap high)
        rr_step = 0.24 if rec.won else -0.22
        if intentional_throw:
            rr_step = -0.34
        elif actor is booster and rec.won:
            rr_step = 0.34
        visible_mmr = float(np.clip(visible_mmr + rr_step, 1.0, 27.0))

    label = AccountLabel(
        archetype=archetype,
        changepoint_idx=changepoint_idx,
        booster_tier_delta=booster_tier_delta,
    )
    return AccountTrajectory(account_id=account_id, matches=matches, eval_label=label)


def simulate_corpus(
    n_clean_train: int = 300,
    n_eval_clean: int = 150,
    n_eval_per_boost: int = 40,
    n_matches: int = 80,
    seed: int = 42,
) -> tuple[list[AccountTrajectory], list[AccountTrajectory]]:
    """Generate an unlabeled training corpus and a labeled evaluation cohort.

    The training corpus contains ONLY unlabeled trajectories (no boost labels
    needed or exposed) to enforce strict self-supervised training.
    """
    rng = np.random.default_rng(seed)

    train_accounts: list[AccountTrajectory] = []
    for i in range(n_clean_train):
        traj = simulate_account(
            rng,
            account_id=f"train_{i:04d}",
            n_matches=int(rng.integers(max(65, n_matches - 10), n_matches + 15)),
            archetype=BoostArchetype.CLEAN,
        )
        # Strip eval_label completely from training corpus
        train_accounts.append(
            AccountTrajectory(account_id=traj.account_id, matches=traj.matches, eval_label=None)
        )

    eval_accounts: list[AccountTrajectory] = []
    for i in range(n_eval_clean):
        eval_accounts.append(
            simulate_account(
                rng,
                account_id=f"eval_clean_{i:04d}",
                n_matches=n_matches,
                archetype=BoostArchetype.CLEAN,
            )
        )

    for arch in (
        BoostArchetype.ACCOUNT_SWAP,
        BoostArchetype.TOGGLING,
        BoostArchetype.DERANK_BOOST,
        BoostArchetype.STEALTH_BOOST,
    ):
        for i in range(n_eval_per_boost):
            eval_accounts.append(
                simulate_account(
                    rng,
                    account_id=f"eval_{arch.value}_{i:04d}",
                    n_matches=n_matches,
                    archetype=arch,
                )
            )

    return train_accounts, eval_accounts
