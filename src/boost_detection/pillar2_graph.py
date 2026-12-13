"""Pillar 2: Co-queue partyId carry-graph expert-rule heuristic and simulator.

NOTE: `score_party_collusion` is an expert-rule heuristic triage score (not a
trained ML model). It separates score from sample-size confidence, abstains when
an account lacks sufficient solo baseline matches (< min_solo_matches), and
uses a smooth Beta posterior P(p_shared > p_solo | data) in place of a hard
win-rate lift cliff.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable

import networkx as nx
import numpy as np
from scipy.stats import beta as beta_dist

from boost_detection.schema import AccountTrajectory, MatchRecord


def beta_posterior_prob_gt(
    k_shared: int,
    n_shared: int,
    k_solo: int,
    n_solo: int,
    prior_alpha: float = 2.0,
    prior_beta: float = 2.0,
) -> float:
    """Exact P(p_shared > p_solo | data) under independent Beta priors."""
    a1 = prior_alpha + k_shared
    b1 = prior_beta + max(0, n_shared - k_shared)
    a2 = prior_alpha + k_solo
    b2 = prior_beta + max(0, n_solo - k_solo)
    grid = np.linspace(0.005, 0.995, 120)
    pdf_shared = beta_dist.pdf(grid, a1, b1)
    cdf_solo = beta_dist.cdf(grid, a2, b2)
    # Normalize pdf over grid for discrete quadrature stability
    weight = pdf_shared / max(float(np.sum(pdf_shared)), 1e-12)
    return float(np.clip(np.sum(weight * cdf_solo), 0.0, 1.0))


@dataclass
class PartnerEdgeStats:
    """Pairwise co-queue summary between target account u and party partner v."""

    partner_id: str
    shared_matches: int
    solo_matches: int
    shared_win_rate: float
    solo_win_rate: float | None
    win_rate_lift: float | None
    beta_lift_prob: float
    partner_mean_acs_diff: float
    unexpected_acs_diff: float
    partner_mean_kd_diff: float
    partner_tier_minus_target: float
    recent_onset_concentration: float
    carry_index: float
    shared_surrender_rate: float


@dataclass
class PartyCollusionResult:
    """Account-level Pillar 2 expert-rule collusion risk and confidence."""

    account_id: str
    collusion_risk: float
    confidence: float
    abstained: bool
    abstain_reason: str | None
    duo_boost_score: float
    derank_stack_score: float
    suspected_partner_id: str | None
    top_partner: PartnerEdgeStats | None
    n_party_matches: int
    n_solo_matches: int
    n_distinct_partners: int


def build_party_graph(trajectories: Iterable[AccountTrajectory]) -> nx.Graph:
    """Construct an undirected co-queue graph weighted by shared partyId matches."""
    by_party_match: dict[tuple[str, str], list[MatchRecord]] = {}
    acct_stats: dict[str, dict[str, float]] = {}

    for traj in trajectories:
        ms = traj.sorted_matches()
        solo_ms = [m for m in ms if m.party_id is None]
        solo_wins = sum(1 for m in solo_ms if m.won)
        acct_stats[traj.account_id] = {
            "n_matches": float(len(ms)),
            "n_solo": float(len(solo_ms)),
            "k_solo": float(solo_wins),
            "solo_wr": float(solo_wins / len(solo_ms)) if solo_ms else 0.5,
            "mean_acs": float(np.mean([m.acs for m in ms])),
            "mean_kd": float(np.mean([m.kd for m in ms])),
            "median_tier": float(np.median([m.competitive_tier for m in ms])),
            "midpoint_ts": ms[len(ms) // 2].timestamp.timestamp() if ms else 0.0,
        }
        for m in ms:
            if m.party_id is not None:
                by_party_match.setdefault((m.match_id, m.party_id), []).append(m)

    G = nx.Graph()
    for aid, st in acct_stats.items():
        G.add_node(aid, **st)

    pair_records: dict[tuple[str, str], list[tuple[MatchRecord, MatchRecord]]] = {}
    for (_, _), group in by_party_match.items():
        if len(group) < 2:
            continue
        group_sorted = sorted(group, key=lambda r: r.account_id)
        for i in range(len(group_sorted)):
            for j in range(i + 1, len(group_sorted)):
                u_rec, v_rec = group_sorted[i], group_sorted[j]
                pair_records.setdefault((u_rec.account_id, v_rec.account_id), []).append(
                    (u_rec, v_rec)
                )

    for (u, v), recs in pair_records.items():
        G.add_edge(u, v, shared_matches=len(recs), pairs=recs)

    return G


def score_party_collusion(
    trajectories: Iterable[AccountTrajectory],
    min_shared_matches: int = 3,
    min_solo_matches: int = 6,
) -> dict[str, PartyCollusionResult]:
    """Expert-rule heuristic scoring co-queue carry risk, separated from confidence.

    - Uses exact Beta posterior P(p_shared > p_solo | data) instead of a hard
      wr_lift threshold cliff.
    - When n_solo < min_solo_matches, marks solo-lift as ABSTAIN (no penalty,
      no leakage from party matches into solo_wr) and lowers confidence.
    """
    traj_list = list(trajectories)
    G = build_party_graph(traj_list)

    results: dict[str, PartyCollusionResult] = {}
    for traj in traj_list:
        u = traj.account_id
        ms = traj.sorted_matches()
        party_ms = [m for m in ms if m.party_id is not None]
        u_node = G.nodes[u]
        n_solo = int(u_node["n_solo"])
        k_solo = int(u_node["k_solo"])
        has_solo_baseline = n_solo >= min_solo_matches
        solo_wr: float | None = (k_solo / n_solo) if has_solo_baseline else None
        midpoint_ts = float(u_node["midpoint_ts"])

        partner_stats: list[PartnerEdgeStats] = []
        for v in G.neighbors(u):
            edge = G.edges[u, v]
            pairs: list[tuple[MatchRecord, MatchRecord]] = edge["pairs"]
            if len(pairs) < min_shared_matches:
                continue

            oriented = [(a, b) if a.account_id == u else (b, a) for a, b in pairs]
            n_shared = len(oriented)
            k_shared = sum(1 for u_r, _ in oriented if u_r.won)
            shared_wr = float(k_shared / n_shared)

            acs_diff = float(np.mean([v_r.acs - u_r.acs for u_r, v_r in oriented]))
            kd_diff = float(np.mean([v_r.kd - u_r.kd for u_r, v_r in oriented]))
            tier_diff = float(
                np.mean([v_r.competitive_tier - u_r.competitive_tier for u_r, v_r in oriented])
            )
            surr_rate = float(
                np.mean([1.0 if u_r.surrendered else 0.0 for u_r, _ in oriented])
            )

            expected_acs_from_tier = max(0.0, tier_diff) * 14.0
            expected_kd_from_tier = max(0.0, tier_diff) * 0.08
            unexpected_acs_diff = acs_diff - expected_acs_from_tier
            unexpected_kd_diff = kd_diff - expected_kd_from_tier

            recent_frac = float(
                np.mean([1.0 if u_r.timestamp.timestamp() >= midpoint_ts else 0.0 for u_r, _ in oriented])
            )

            if has_solo_baseline:
                assert solo_wr is not None
                wr_lift: float | None = shared_wr - solo_wr
                post_lift_prob = beta_posterior_prob_gt(k_shared, n_shared, k_solo, n_solo)
            else:
                # Abstain on solo baseline: compare shared Beta posterior directly against
                # analytical lobby-tier expected win rate (no fake sample variance).
                wr_lift = None
                exp_wins = sum(
                    1.0 / (1.0 + np.exp(-0.42 * (u_r.competitive_tier - u_r.lobby_avg_tier)))
                    for u_r, _ in oriented
                )
                p_exp = float(np.clip(exp_wins / max(n_shared, 1), 0.05, 0.95))
                a1 = 4.0 + k_shared
                b1 = 4.0 + max(0, n_shared - k_shared)
                post_lift_prob = float(np.clip(1.0 - beta_dist.cdf(p_exp, a1, b1), 0.0, 1.0))

            # Smooth continuous gating on unexpected (rank-adjusted) ACS disparity
            # so higher-rank friends aren't gated ON by expected rank-gap performance.
            lift_excess = max(0.0, post_lift_prob - 0.50) * 2.0  # in [0, 1]
            acs_gate = float(1.0 / (1.0 + np.exp(-0.04 * (unexpected_acs_diff - 25.0))))
            carry_strength = lift_excess * acs_gate

            rank_inversion_term = max(0.0, -tier_diff) * 0.16 * carry_strength
            carry_raw = (
                2.4 * lift_excess
                + 0.011 * max(unexpected_acs_diff, 0.0) * (0.45 + 0.55 * lift_excess)
                + 0.45 * max(unexpected_kd_diff, 0.0) * (0.45 + 0.55 * lift_excess)
                + rank_inversion_term
                + 0.65 * max(recent_frac - 0.50, 0.0) * carry_strength
            )
            carry_index = float(1.0 / (1.0 + np.exp(-(carry_raw - 2.10))))

            partner_stats.append(
                PartnerEdgeStats(
                    partner_id=v,
                    shared_matches=n_shared,
                    solo_matches=n_solo,
                    shared_win_rate=shared_wr,
                    solo_win_rate=solo_wr,
                    win_rate_lift=wr_lift,
                    beta_lift_prob=post_lift_prob,
                    partner_mean_acs_diff=acs_diff,
                    unexpected_acs_diff=unexpected_acs_diff,
                    partner_mean_kd_diff=kd_diff,
                    partner_tier_minus_target=tier_diff,
                    recent_onset_concentration=recent_frac,
                    carry_index=carry_index,
                    shared_surrender_rate=surr_rate,
                )
            )

        party_surr = (
            float(np.mean([1.0 if m.surrendered else 0.0 for m in party_ms]))
            if len(party_ms) >= 4
            else 0.0
        )
        derank_stack_score = float(1.0 / (1.0 + np.exp(-(8.0 * (party_surr - 0.30)))))

        if partner_stats:
            top_partner = max(partner_stats, key=lambda p: p.carry_index)
            duo_score = top_partner.carry_index
            suspected_partner = top_partner.partner_id
            shared_conf = min(1.0, top_partner.shared_matches / 12.0)
        else:
            top_partner = None
            duo_score = 0.0
            suspected_partner = None
            shared_conf = 0.0

        solo_conf = min(1.0, n_solo / 20.0)
        if derank_stack_score >= 0.5:
            confidence = min(1.0, len(party_ms) / 10.0)
            abstained = False
            abstain_reason = None
        elif not has_solo_baseline and partner_stats:
            confidence = 0.5 * shared_conf
            abstained = True
            abstain_reason = f"insufficient_solo_history (n_solo={n_solo} < {min_solo_matches})"
        elif not partner_stats:
            confidence = solo_conf
            abstained = False
            abstain_reason = None
        else:
            confidence = float(np.sqrt(solo_conf * shared_conf))
            abstained = False
            abstain_reason = None

        collusion_risk = float(max(duo_score, 0.85 * derank_stack_score))
        results[u] = PartyCollusionResult(
            account_id=u,
            collusion_risk=collusion_risk,
            confidence=confidence,
            abstained=abstained,
            abstain_reason=abstain_reason,
            duo_boost_score=duo_score,
            derank_stack_score=derank_stack_score,
            suspected_partner_id=suspected_partner,
            top_partner=top_partner,
            n_party_matches=len(party_ms),
            n_solo_matches=n_solo,
            n_distinct_partners=len(list(G.neighbors(u))),
        )

    return results


def simulate_party_ecosystem(
    n_solo_clean: int = 45,
    n_friend_duos: int = 16,
    n_legal_rank_gap_friends: int = 16,
    n_hot_friend_duos: int = 10,
    n_high_acs_50wr_duos: int = 14,
    n_duo_only_clean: int = 6,
    n_boosted_duos: int = 24,
    n_duo_only_boosted: int = 4,
    n_derank_stacks: int = 4,
    n_matches: int = 60,
    seed: int = 20261213,
) -> tuple[list[AccountTrajectory], dict[str, str]]:
    """Simulate a 5v5 co-queue ecosystem respecting Valorant duo rank-spread rules.

    - All duos (clean and boosted) stay within legal Valorant duo rank spreads
      (<= 3 tiers in Plat-Asc, <= 5 tiers in Iron-Gold), removing illegal rank-gap artifacts.
    - Partner ACS disparity is drawn from overlapping continuous distributions
      across legitimate Duelist friends and subtle-to-strong boosters.
    - Includes duo-only accounts (n_solo < 6) in both clean and boosted cohorts
      to test the abstain/confidence mechanism explicitly.
    """
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 2, 1, 18, 0, tzinfo=timezone.utc)
    records_by_acct: dict[str, list[MatchRecord]] = {}
    gt_labels: dict[str, str] = {}

    def _add_match(
        aid: str,
        mid: str,
        ts: datetime,
        tier: int,
        won: bool,
        acs: float,
        kills: int,
        deaths: int,
        party_id: str | None = None,
        surrendered: bool = False,
    ) -> None:
        rounds = 6 if surrendered else int(rng.integers(17, 25))
        rw = 1 if surrendered else (13 if won else int(rng.integers(5, 12)))
        records_by_acct.setdefault(aid, []).append(
            MatchRecord(
                match_id=mid,
                account_id=aid,
                timestamp=ts,
                map_id="Ascent",
                character_id="Jett" if acs > 240 else "Omen",
                role="Duelist" if acs > 240 else "Controller",
                competitive_tier=int(np.clip(tier, 1, 27)),
                lobby_avg_tier=float(np.clip(tier, 1, 27)),
                won=won,
                rounds_played=rounds,
                rounds_won=rw,
                surrendered=surrendered,
                acs=float(max(50.0, acs)),
                kills=max(0, kills),
                deaths=max(1, deaths),
                assists=int(rng.integers(2, 10)),
                adr=float(max(35.0, acs * 0.66)),
                hs_pct=float(np.clip(0.18 + (acs - 200) * 0.0004, 0.08, 0.45)),
                party_id=party_id,
            )
        )

    # 1. Solo clean players
    for i in range(n_solo_clean):
        aid = f"p2_solo_{i:03d}"
        gt_labels[aid] = "clean"
        tier = int(rng.integers(6, 20))
        for m in range(n_matches):
            won = bool(rng.random() < 0.50)
            acs = float(rng.normal(205 + (15 if won else -10), 38))
            d = int(rng.integers(12, 20))
            k = int(max(3, round(d * (1.05 if won else 0.90) + rng.normal(0, 2))))
            _add_match(aid, f"m_{aid}_{m}", base_ts + timedelta(hours=m * 6), tier, won, acs, k, d)

    # 2. Balanced friend duos (half recent-onset; realistic natural ACS gap between friends!)
    for i in range(n_friend_duos):
        u, v = f"p2_fduo_u_{i:03d}", f"p2_fduo_v_{i:03d}"
        gt_labels[u] = "clean"
        gt_labels[v] = "clean"
        tier = int(rng.integers(8, 19))
        recent_only = (i % 2 == 1)
        friend_acs_bias = float(rng.uniform(-25.0, 60.0))
        for m in range(n_matches):
            ts = base_ts + timedelta(hours=m * 6)
            if (not recent_only or m >= 32) and m % 2 == 0:
                pid = f"party_friend_{i}_{m}"
                mid = f"shared_friend_{i}_{m}"
                won = bool(rng.random() < 0.51)
                acs_u = float(rng.normal(195 + (14 if won else -10), 36))
                d_u = int(rng.integers(12, 19))
                k_u = int(max(3, round(d_u * (1.04 if won else 0.90) + rng.normal(0, 2))))
                _add_match(u, mid, ts, tier, won, acs_u, k_u, d_u, party_id=pid)

                acs_v = float(rng.normal(195 + friend_acs_bias + (14 if won else -10), 36))
                d_v = int(rng.integers(12, 19))
                k_v = int(max(3, round(d_v * (1.08 if won else 0.94) + rng.normal(0, 2))))
                _add_match(v, mid, ts, tier + int(rng.integers(-1, 2)), won, acs_v, k_v, d_v, party_id=pid)
            else:
                _add_match(u, f"solo_{u}_{m}", ts, tier, bool(rng.random() < 0.50), float(rng.normal(195, 36)), 14, 15)
                _add_match(v, f"solo_{v}_{m}", ts, tier, bool(rng.random() < 0.50), float(rng.normal(195 + 0.7 * friend_acs_bias, 36)), 15, 15)

    # 3. Legal-rank-gap friend duos (within Riot's Silver/Gold/Plat/Dia spread: +2..+4 tiers)
    for i in range(n_legal_rank_gap_friends):
        low_u, high_v = f"p2_lop_low_{i:03d}", f"p2_lop_high_{i:03d}"
        gt_labels[low_u] = "clean"
        gt_labels[high_v] = "clean"
        low_tier = int(rng.integers(4, 15))
        max_gap = 4 if low_tier <= 9 else 3
        high_tier = int(low_tier + rng.integers(2, max_gap + 1))
        acs_gap_draw = float(rng.uniform(45.0, 95.0))
        recent_only = (i % 2 == 1)
        for m in range(n_matches):
            ts = base_ts + timedelta(hours=m * 6)
            if (not recent_only or m >= 32) and m % 2 == 0:
                pid = f"party_lop_{i}_{m}"
                mid = f"shared_lop_{i}_{m}"
                won = bool(rng.random() < 0.55)
                _add_match(
                    low_u, mid, ts, low_tier, won,
                    float(rng.normal(185 + (10 if won else -8), 34)),
                    int(rng.integers(10, 17)), int(rng.integers(13, 20)), party_id=pid
                )
                _add_match(
                    high_v, mid, ts, high_tier, won,
                    float(rng.normal(185 + acs_gap_draw + (15 if won else -10), 38)),
                    int(rng.integers(15, 25)), int(rng.integers(11, 17)), party_id=pid
                )
            else:
                _add_match(
                    low_u, f"solo_{low_u}_{m}", ts, low_tier, bool(rng.random() < 0.49),
                    float(rng.normal(195, 34)), 13, 15
                )
                _add_match(
                    high_v, f"solo_{high_v}_{m}", ts, high_tier, bool(rng.random() < 0.51),
                    float(rng.normal(212, 36)), 15, 15
                )

    # 4. Hot-streak friend duos (natural 60-68% streak over recent matches)
    for i in range(n_hot_friend_duos):
        u, v = f"p2_hot_u_{i:03d}", f"p2_hot_v_{i:03d}"
        gt_labels[u] = "clean"
        gt_labels[v] = "clean"
        tier = int(rng.integers(10, 18))
        streak_wr = float(rng.uniform(0.60, 0.68))
        streak_acs_gap = float(rng.uniform(35.0, 85.0))
        for m in range(n_matches):
            ts = base_ts + timedelta(hours=m * 6)
            if m >= 34 and m % 2 == 0:
                pid = f"party_hot_{i}_{m}"
                mid = f"shared_hot_{i}_{m}"
                won = bool(rng.random() < streak_wr)
                _add_match(u, mid, ts, tier, won, float(rng.normal(198, 35)), 14, 14, party_id=pid)
                _add_match(v, mid, ts, tier + int(rng.integers(0, 3)), won, float(rng.normal(198 + streak_acs_gap, 38)), 18, 13, party_id=pid)
            else:
                _add_match(u, f"solo_{u}_{m}", ts, tier, bool(rng.random() < 0.50), float(rng.normal(200, 35)), 14, 14)
                _add_match(v, f"solo_{v}_{m}", ts, tier + 1, bool(rng.random() < 0.51), float(rng.normal(210, 35)), 15, 14)

    # 4b. High-ACS 50%-winning duos (overlapping continuous ACS gap, ~50% WR)
    for i in range(n_high_acs_50wr_duos):
        u, v = f"p2_hiacs50_u_{i:03d}", f"p2_hiacs50_v_{i:03d}"
        gt_labels[u] = "clean"
        gt_labels[v] = "clean"
        tier = int(rng.integers(9, 18))
        acs_gap = float(rng.uniform(55.0, 125.0))
        for m in range(n_matches):
            ts = base_ts + timedelta(hours=m * 6)
            if m % 2 == 0:
                pid = f"party_hi50_{i}_{m}"
                mid = f"shared_hi50_{i}_{m}"
                won = bool(rng.random() < 0.50)
                _add_match(u, mid, ts, tier, won, float(rng.normal(175, 32)), 11, 16, party_id=pid)
                _add_match(v, mid, ts, tier, won, float(rng.normal(175 + acs_gap, 38)), 20, 13, party_id=pid)
            else:
                _add_match(u, f"solo_{u}_{m}", ts, tier, bool(rng.random() < 0.50), float(rng.normal(182, 34)), 13, 15)
                _add_match(v, f"solo_{v}_{m}", ts, tier, bool(rng.random() < 0.50), float(rng.normal(235, 36)), 17, 14)

    # 4c. Duo-only clean accounts (< 4 solo matches -> tests Abstain state)
    for i in range(n_duo_only_clean):
        u, v = f"p2_duoonly_clean_u_{i:03d}", f"p2_duoonly_clean_v_{i:03d}"
        gt_labels[u] = "clean"
        gt_labels[v] = "clean"
        tier = int(rng.integers(9, 17))
        for m in range(28):
            ts = base_ts + timedelta(hours=m * 6)
            if m < 2:
                _add_match(u, f"solo_{u}_{m}", ts, tier, bool(rng.random() < 0.5), float(rng.normal(195, 32)), 13, 15)
                _add_match(v, f"solo_{v}_{m}", ts, tier, bool(rng.random() < 0.5), float(rng.normal(205, 32)), 14, 15)
            else:
                pid = f"party_doc_{i}_{m}"
                mid = f"shared_doc_{i}_{m}"
                won = bool(rng.random() < 0.52)
                _add_match(u, mid, ts, tier, won, float(rng.normal(195, 34)), 14, 15, party_id=pid)
                _add_match(v, mid, ts, tier, won, float(rng.normal(210, 34)), 15, 14, party_id=pid)

    # 5. Continuous-covariate Duo-Boost pairs (staying within legal duo rank spread!)
    for i in range(n_boosted_duos):
        client, booster_alt = f"p2_client_{i:03d}", f"p2_carryalt_{i:03d}"
        gt_labels[client] = "duo_boost_client"
        gt_labels[booster_alt] = "duo_booster_alt"
        client_tier = int(rng.integers(8, 17))
        # Legal duo rank spread: -3 to +3 sub-tiers (overlapping legitimate duos!)
        alt_tier = int(np.clip(client_tier + rng.integers(-3, 4), 3, 22))
        # Continuous overlapping boost intensity (subtle +0.08..+0.20 lift & +30..+120 ACS)
        boost_wr = float(rng.uniform(0.56, 0.74))
        acs_edge = float(rng.uniform(30.0, 125.0))
        kd_mult = float(rng.uniform(1.20, 1.85))
        intermittent = (i % 4 == 0)

        for m in range(n_matches):
            ts = base_ts + timedelta(hours=m * 6)
            in_party = (m % 2 == 0) if intermittent else (m >= 30 and m % 2 == 0)
            if in_party:
                pid = f"party_boost_{i}_{m}"
                mid = f"shared_boost_{i}_{m}"
                won = bool(rng.random() < boost_wr)
                c_acs = float(rng.normal(182, 34))
                c_d = int(rng.integers(14, 21))
                c_k = int(max(3, round(c_d * 0.85 + rng.normal(0, 1.5))))
                _add_match(client, mid, ts, client_tier, won, c_acs, c_k, c_d, party_id=pid)

                b_acs = float(rng.normal(182.0 + acs_edge, 38))
                b_d = int(rng.integers(9, 16))
                b_k = int(max(9, round(b_d * kd_mult + rng.normal(0, 2.0))))
                _add_match(booster_alt, mid, ts, alt_tier, won, b_acs, b_k, b_d, party_id=pid)
                if won:
                    client_tier = min(24, client_tier + (1 if m % 4 == 0 else 0))
            else:
                c_won = bool(rng.random() < float(rng.uniform(0.43, 0.50)))
                c_acs = float(rng.normal(185, 34))
                c_d = int(rng.integers(13, 20))
                _add_match(client, f"solo_{client}_{m}", ts, client_tier, c_won, c_acs, c_d - 2, c_d)

                b_won = bool(rng.random() < 0.66)
                b_acs = float(rng.normal(265, 40))
                b_d = int(rng.integers(10, 16))
                _add_match(booster_alt, f"solo_{booster_alt}_{m}", ts, alt_tier, b_won, b_acs, int(b_d * 1.55), b_d)

    # 5b. Duo-only boosted accounts (< 4 solo matches -> tests Abstain state)
    for i in range(n_duo_only_boosted):
        client, booster_alt = f"p2_duoonly_boost_u_{i:03d}", f"p2_duoonly_boost_alt_{i:03d}"
        gt_labels[client] = "duo_boost_client"
        gt_labels[booster_alt] = "duo_booster_alt"
        client_tier = int(rng.integers(8, 16))
        alt_tier = max(4, client_tier - 2)
        for m in range(28):
            ts = base_ts + timedelta(hours=m * 6)
            if m < 2:
                _add_match(client, f"solo_{client}_{m}", ts, client_tier, False, 175.0, 11, 17)
                _add_match(booster_alt, f"solo_{booster_alt}_{m}", ts, alt_tier, True, 290.0, 22, 11)
            else:
                pid = f"party_dob_{i}_{m}"
                mid = f"shared_dob_{i}_{m}"
                won = bool(rng.random() < 0.76)
                _add_match(client, mid, ts, client_tier, won, float(rng.normal(175, 32)), 11, 17, party_id=pid)
                _add_match(booster_alt, mid, ts, alt_tier, won, float(rng.normal(305, 38)), 23, 12, party_id=pid)

    # 6. 5-stack derank rings
    for s in range(n_derank_stacks):
        members = [f"p2_derank_{s}_{k}" for k in range(5)]
        for aid in members:
            gt_labels[aid] = "derank_stack"
        for m in range(n_matches):
            ts = base_ts + timedelta(hours=m * 6)
            if 25 <= m < 40:
                pid = f"party_derank_{s}_{m}"
                mid = f"shared_derank_{s}_{m}"
                for aid in members:
                    _add_match(aid, mid, ts, 10, False, float(rng.normal(90, 20)), 3, 10, party_id=pid, surrendered=True)
            else:
                for aid in members:
                    won = bool(rng.random() < 0.50)
                    _add_match(aid, f"solo_{aid}_{m}", ts, 10, won, float(rng.normal(200, 35)), 14, 15)

    trajs = [
        AccountTrajectory(account_id=aid, matches=sorted(ms, key=lambda r: r.timestamp))
        for aid, ms in sorted(records_by_acct.items())
    ]
    return trajs, gt_labels
