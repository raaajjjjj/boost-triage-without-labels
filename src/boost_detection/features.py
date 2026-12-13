"""Domain-specific & domain-invariant behavioral feature extraction for 5v5 windows."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np

from boost_detection.schema import AccountTrajectory, MatchRecord

# Expected role offsets so picking a Duelist doesn't falsely mimic a skill jump
ROLE_ACS_BASE: dict[str, float] = {
    "Duelist": 24.0,
    "Initiator": -4.0,
    "Controller": -10.0,
    "Sentinel": -12.0,
}

ROLE_KD_BASE: dict[str, float] = {
    "Duelist": 0.10,
    "Initiator": 0.0,
    "Controller": -0.04,
    "Sentinel": -0.04,
}


@dataclass
class RoleBaselines:
    """Empirical per-role offsets learned from an unlabeled training corpus."""

    acs_offset: dict[str, float]
    kd_offset: dict[str, float]
    adr_offset: dict[str, float]
    hs_offset: dict[str, float]


def estimate_role_baselines(accounts: Iterable[AccountTrajectory]) -> RoleBaselines:
    """Estimate mean-centered role offsets directly from unlabeled trajectories."""
    all_acs, all_kd, all_adr, all_hs = [], [], [], []
    by_role: dict[str, list[tuple[float, float, float, float]]] = {}
    for acct in accounts:
        for m in acct.matches:
            all_acs.append(m.acs)
            all_kd.append(m.kd)
            all_adr.append(m.adr)
            all_hs.append(m.hs_pct)
            by_role.setdefault(m.role, []).append((m.acs, m.kd, m.adr, m.hs_pct))

    if not all_acs:
        return RoleBaselines(ROLE_ACS_BASE, ROLE_KD_BASE, {}, {})

    g_acs = float(np.mean(all_acs))
    g_kd = float(np.mean(all_kd))
    g_adr = float(np.mean(all_adr))
    g_hs = float(np.mean(all_hs))

    acs_off, kd_off, adr_off, hs_off = {}, {}, {}, {}
    for role, vals in by_role.items():
        if len(vals) < 15:
            continue
        arr = np.array(vals, dtype=float)
        acs_off[role] = float(np.mean(arr[:, 0]) - g_acs)
        kd_off[role] = float(np.mean(arr[:, 1]) - g_kd)
        adr_off[role] = float(np.mean(arr[:, 2]) - g_adr)
        hs_off[role] = float(np.mean(arr[:, 3]) - g_hs)

    return RoleBaselines(
        acs_offset=acs_off,
        kd_offset=kd_off,
        adr_offset=adr_off,
        hs_offset=hs_off,
    )

# Minimum scale floors prevent tiny baseline stds from blowing up z-scores
SCALE_FLOORS: dict[str, float] = {
    "acs": 28.0,
    "role_adj_acs": 28.0,
    "kd": 0.22,
    "role_adj_kd": 0.22,
    "adr": 18.0,
    "hs_pct": 0.035,
}

FEATURE_GROUPS: dict[str, list[str]] = {
    "performance": [
        "acs_delta_z",
        "acs_abs_delta_z",
        "role_adj_acs_delta_z",
        "role_adj_acs_topq_z",
        "role_adj_acs_p90_z",
        "best_3game_acs_z",
        "short_4game_acs_z",
        "short_4game_kd_z",
        "kd_delta_z",
        "role_adj_kd_delta_z",
        "adr_delta_z",
        "hs_delta_z",
        "perf_composite_z",
        "sync_perf_spike_rate",
        "multi_metric_consensus",
    ],
    "toggling": [
        "acs_std_ratio",
        "acs_iqr_ratio",
        "kd_std_ratio",
        "acs_bimodality",
        "acs_block_oscillation",
        "acs_block_regime_ratio",
        "acs_two_regime_r2",
        "acs_seq_cusum_z",
    ],
    "schedule": [
        "hour_js_div",
        "hour_circular_shift_hrs",
        "hour_concentration_diff",
    ],
    "repertoire": [
        "agent_js_div",
        "role_js_div",
        "unseen_agent_rate",
    ],
    "outcome_rank": [
        "win_rate_surprise_delta",
        "cusum_win_surprise",
        "rank_velocity_delta",
        "round_diff_shift",
        "surrender_rate_a",
        "short_loss_rate_a",
        "derank_surge_interaction",
    ],
}

FEATURE_NAMES: list[str] = [
    feat for group_feats in FEATURE_GROUPS.values() for feat in group_feats
]


def _safe_z_shift(
    vals_a: np.ndarray, vals_b: np.ndarray, floor: float
) -> tuple[float, float]:
    mu_a = float(np.mean(vals_a))
    std_a = max(float(np.std(vals_a, ddof=1)) if len(vals_a) > 1 else floor, floor)
    mu_b = float(np.mean(vals_b))
    q75_a = float(np.percentile(vals_a, 75))
    q75_b = float(np.percentile(vals_b, 75))
    return (mu_b - mu_a) / std_a, (q75_b - q75_a) / std_a


def _sarle_bimodality(vals: np.ndarray) -> float:
    n = len(vals)
    if n < 5:
        return 0.0
    centered = vals - float(np.mean(vals))
    m2 = float(np.mean(centered * centered))
    if m2 < 1e-12:
        return 0.0
    m3 = float(np.mean(centered**3))
    m4 = float(np.mean(centered**4))
    g1_pop = m3 / (m2**1.5)
    g1 = g1_pop * math.sqrt(n * (n - 1)) / (n - 2)
    k_pop = (m4 / (m2 * m2)) - 3.0
    k_excess = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * k_pop + 6.0)
    denom = k_excess + 3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3))
    if denom <= 1e-6:
        return 0.0
    return float(np.clip((g1**2 + 1.0) / denom, 0.0, 1.0))


def _js_distance_base2(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(np.where(p > 0, p * np.log2(p / m), 0.0)))
    kl_qm = float(np.sum(np.where(q > 0, q * np.log2(q / m), 0.0)))
    return math.sqrt(max(0.0, 0.5 * (kl_pm + kl_qm)))


def _circular_hour_hist(hours: np.ndarray, n_bins: int = 12) -> np.ndarray:
    counts = np.zeros(n_bins, dtype=float)
    bin_width = 24.0 / n_bins
    for h in hours:
        idx = int(h // bin_width) % n_bins
        counts[idx] += 1.0
    # Circular smoothing kernel [0.2, 0.6, 0.2] + Laplace prior
    smoothed = (
        0.2 * np.roll(counts, 1) + 0.6 * counts + 0.2 * np.roll(counts, -1) + 0.35
    )
    return smoothed / np.sum(smoothed)


def _circular_stats(hours: np.ndarray) -> tuple[float, float]:
    angles = (hours / 24.0) * 2.0 * math.pi
    sin_m = float(np.mean(np.sin(angles)))
    cos_m = float(np.mean(np.cos(angles)))
    r = math.hypot(sin_m, cos_m)
    mean_angle = math.atan2(sin_m, cos_m) % (2.0 * math.pi)
    mean_hour = (mean_angle / (2.0 * math.pi)) * 24.0
    return mean_hour, r


def _circular_hour_distance(h1: float, h2: float) -> float:
    diff = abs(h1 - h2) % 24.0
    return min(diff, 24.0 - diff)


def _categorical_js_div(items_a: Sequence[str], items_b: Sequence[str]) -> float:
    vocab = sorted(set(items_a) | set(items_b))
    if len(vocab) <= 1:
        return 0.0
    ca = Counter(items_a)
    cb = Counter(items_b)
    pa = np.array([ca[k] + 0.35 for k in vocab], dtype=float)
    pb = np.array([cb[k] + 0.35 for k in vocab], dtype=float)
    pa /= np.sum(pa)
    pb /= np.sum(pb)
    js = _js_distance_base2(pa, pb)
    return 0.0 if math.isnan(js) else js


def _expected_win_prob(m: MatchRecord) -> float:
    gap = float(m.competitive_tier) - float(m.lobby_avg_tier)
    return 1.0 / (1.0 + math.exp(-0.42 * gap))


def _cusum_max_excursion(residuals: np.ndarray, slack: float = 0.08) -> float:
    """One-sided upward CUSUM / Page-Hinkley excursion on outcome surprises."""
    s_pos = 0.0
    s_neg = 0.0
    max_excursion = 0.0
    for r in residuals:
        s_pos = max(0.0, s_pos + (float(r) - slack))
        s_neg = max(0.0, s_neg + (-float(r) - slack))
        max_excursion = max(max_excursion, s_pos, s_neg)
    return max_excursion


def extract_window_pair_features(
    window_a: Sequence[MatchRecord],
    window_b: Sequence[MatchRecord],
    role_baselines: RoleBaselines | None = None,
) -> dict[str, float]:
    """Compute behavioral divergence features between baseline window_a and candidate window_b."""
    if len(window_a) < 5 or len(window_b) < 4:
        raise ValueError("Windows must contain at least 5 (baseline) and 4 (candidate) matches.")

    acs_map = role_baselines.acs_offset if role_baselines else ROLE_ACS_BASE
    kd_map = role_baselines.kd_offset if role_baselines else ROLE_KD_BASE
    adr_map = role_baselines.adr_offset if role_baselines else {}
    hs_map = role_baselines.hs_offset if role_baselines else {}

    acs_a = np.array([m.acs for m in window_a], dtype=float)
    acs_b = np.array([m.acs for m in window_b], dtype=float)

    radj_acs_a = np.array(
        [m.acs - acs_map.get(m.role, 0.0) for m in window_a], dtype=float
    )
    radj_acs_b = np.array(
        [m.acs - acs_map.get(m.role, 0.0) for m in window_b], dtype=float
    )

    kd_a = np.array([m.kd for m in window_a], dtype=float)
    kd_b = np.array([m.kd for m in window_b], dtype=float)

    radj_kd_a = np.array(
        [m.kd - kd_map.get(m.role, 0.0) for m in window_a], dtype=float
    )
    radj_kd_b = np.array(
        [m.kd - kd_map.get(m.role, 0.0) for m in window_b], dtype=float
    )

    adr_a = np.array([m.adr - adr_map.get(m.role, 0.0) for m in window_a], dtype=float)
    adr_b = np.array([m.adr - adr_map.get(m.role, 0.0) for m in window_b], dtype=float)

    hs_a = np.array([m.hs_pct - hs_map.get(m.role, 0.0) for m in window_a], dtype=float)
    hs_b = np.array([m.hs_pct - hs_map.get(m.role, 0.0) for m in window_b], dtype=float)

    # 1. Performance shifts
    acs_dz, _ = _safe_z_shift(acs_a, acs_b, SCALE_FLOORS["acs"])
    radj_acs_dz, radj_acs_topq = _safe_z_shift(
        radj_acs_a, radj_acs_b, SCALE_FLOORS["role_adj_acs"]
    )
    kd_dz, _ = _safe_z_shift(kd_a, kd_b, SCALE_FLOORS["kd"])
    radj_kd_dz, _ = _safe_z_shift(radj_kd_a, radj_kd_b, SCALE_FLOORS["role_adj_kd"])
    adr_dz, _ = _safe_z_shift(adr_a, adr_b, SCALE_FLOORS["adr"])
    hs_dz, _ = _safe_z_shift(hs_a, hs_b, SCALE_FLOORS["hs_pct"])

    perf_composite = float(
        np.mean([abs(radj_acs_dz), abs(radj_kd_dz), abs(adr_dz), abs(hs_dz)])
    )

    std_acs_a = max(float(np.std(acs_a, ddof=1)), SCALE_FLOORS["acs"])
    std_radj_acs_a = max(float(np.std(radj_acs_a, ddof=1)), SCALE_FLOORS["role_adj_acs"])
    std_radj_kd_a = max(float(np.std(radj_kd_a, ddof=1)), SCALE_FLOORS["role_adj_kd"])

    radj_acs_p90_z = float(
        (np.percentile(radj_acs_b, 90) - np.percentile(radj_acs_a, 75)) / std_radj_acs_a
    )
    if len(radj_acs_b) >= 3:
        roll3_radj = np.convolve(radj_acs_b, np.ones(3) / 3.0, mode="valid")
        best_3game_acs_z = float(
            (np.max(roll3_radj) - np.mean(radj_acs_a)) / (std_radj_acs_a / math.sqrt(3.0))
        )
    else:
        best_3game_acs_z = float(radj_acs_dz)

    if len(radj_acs_b) >= 4:
        roll4_acs = np.convolve(radj_acs_b, np.ones(4) / 4.0, mode="valid")
        short_4game_acs_z = float(
            (np.max(roll4_acs) - np.mean(radj_acs_a)) / (std_radj_acs_a / 2.0)
        )
        roll4_kd = np.convolve(radj_kd_b, np.ones(4) / 4.0, mode="valid")
        short_4game_kd_z = float(
            (np.max(roll4_kd) - np.mean(radj_kd_a)) / (std_radj_kd_a / 2.0)
        )
    else:
        short_4game_acs_z = float(radj_acs_dz)
        short_4game_kd_z = float(radj_kd_dz)

    # Sequential upward CUSUM on role-adjusted ACS relative to baseline window
    z_seq = (radj_acs_b - float(np.mean(radj_acs_a))) / std_radj_acs_a
    s_acs = 0.0
    acs_seq_cusum_z = 0.0
    for zv in z_seq:
        s_acs = max(0.0, s_acs + float(zv) - 0.45)
        if s_acs > acs_seq_cusum_z:
            acs_seq_cusum_z = s_acs

    acs_thr = float(np.mean(radj_acs_a)) + 0.85 * std_radj_acs_a
    kd_thr = float(np.mean(radj_kd_a)) + 0.70 * std_radj_kd_a
    sync_perf_spike_rate = float(
        np.mean((radj_acs_b > acs_thr) & (radj_kd_b > kd_thr))
    )
    multi_metric_consensus = float(
        min(max(radj_acs_dz, 0.0), max(radj_kd_dz, 0.0))
        + 0.45 * max(hs_dz, 0.0)
        + 0.35 * max(adr_dz, 0.0)
    )

    # 2. Variance & Toggling signals
    std_acs_b = float(np.std(acs_b, ddof=1))
    iqr_acs_a = max(
        float(np.percentile(acs_a, 75) - np.percentile(acs_a, 25)), SCALE_FLOORS["acs"]
    )
    iqr_acs_b = float(np.percentile(acs_b, 75) - np.percentile(acs_b, 25))
    std_kd_a = max(float(np.std(kd_a, ddof=1)), SCALE_FLOORS["kd"])
    std_kd_b = float(np.std(kd_b, ddof=1))

    # Block oscillation & two-regime split variance reduction inside candidate window
    if len(acs_b) >= 6:
        roll3 = np.convolve(radj_acs_b, np.ones(3) / 3.0, mode="valid")
        roll3_std = float(np.std(roll3))
        block_osc = roll3_std / max(std_radj_acs_a, 1.0)
        diff_std = max(float(np.std(np.diff(radj_acs_b))), 1.0)
        block_regime_ratio = roll3_std / diff_std

        n_b = len(radj_acs_b)
        mu_all = float(np.mean(radj_acs_b))
        tot_ss = float(np.sum((radj_acs_b - mu_all) ** 2))
        best_between = 0.0
        for k in range(3, n_b - 2):
            left = radj_acs_b[:k]
            right = radj_acs_b[k:]
            bss = float(len(left) * (np.mean(left) - mu_all) ** 2 + len(right) * (np.mean(right) - mu_all) ** 2)
            if bss > best_between:
                best_between = bss
        noise_pad = (SCALE_FLOORS["role_adj_acs"] ** 2) * 4.0
        two_regime_r2 = float(np.clip(best_between / (tot_ss + noise_pad), 0.0, 1.0))
    else:
        block_osc = 0.0
        block_regime_ratio = 0.0
        two_regime_r2 = 0.0

    # 3. Play Schedule shift
    hours_a = np.array([m.hour_of_day for m in window_a], dtype=float)
    hours_b = np.array([m.hour_of_day for m in window_b], dtype=float)
    hist_a = _circular_hour_hist(hours_a)
    hist_b = _circular_hour_hist(hours_b)
    hour_js = _js_distance_base2(hist_a, hist_b)
    if math.isnan(hour_js):
        hour_js = 0.0
    mean_ha, conc_a = _circular_stats(hours_a)
    mean_hb, conc_b = _circular_stats(hours_b)
    # Weight circular shift by geometric mean concentration so uniform schedules don't noise-spike
    hour_shift = _circular_hour_distance(mean_ha, mean_hb) * math.sqrt(max(conc_a * conc_b, 0.0))

    # 4. Repertoire / Agent Pool shift
    agents_a = [m.character_id for m in window_a]
    agents_b = [m.character_id for m in window_b]
    roles_a = [m.role for m in window_a]
    roles_b = [m.role for m in window_b]
    agent_js = _categorical_js_div(agents_a, agents_b)
    role_js = _categorical_js_div(roles_a, roles_b)
    seen_agents = set(agents_a)
    unseen_agent_rate = float(sum(1 for a in agents_b if a not in seen_agents)) / len(agents_b)

    # 5. Outcome Surprise, CUSUM & Rank Velocity
    exp_a = np.array([_expected_win_prob(m) for m in window_a], dtype=float)
    act_a = np.array([1.0 if m.won else 0.0 for m in window_a], dtype=float)
    exp_b = np.array([_expected_win_prob(m) for m in window_b], dtype=float)
    act_b = np.array([1.0 if m.won else 0.0 for m in window_b], dtype=float)

    res_a = act_a - exp_a
    res_b = act_b - exp_b
    win_surprise_delta = float(np.mean(res_b) - np.mean(res_a))
    cusum_surprise = _cusum_max_excursion(res_b)

    vel_a = (window_a[-1].competitive_tier - window_a[0].competitive_tier) / max(len(window_a) - 1, 1)
    vel_b = (window_b[-1].competitive_tier - window_b[0].competitive_tier) / max(len(window_b) - 1, 1)
    rank_vel_delta = float(vel_b - vel_a)

    rdiff_a = np.mean([(m.rounds_won - (m.rounds_played - m.rounds_won)) / m.rounds_played for m in window_a])
    rdiff_b = np.mean([(m.rounds_won - (m.rounds_played - m.rounds_won)) / m.rounds_played for m in window_b])

    # Tail end of baseline window (last 10 games) catches derank-before-boost streaks
    tail_a = window_a[-min(10, len(window_a)) :]
    surrender_rate_a = float(sum(1 for m in tail_a if m.surrendered)) / len(tail_a)
    short_loss_rate_a = float(
        sum(1 for m in tail_a if (not m.won and m.rounds_played <= 16))
    ) / len(tail_a)
    derank_surge = float(max(surrender_rate_a, short_loss_rate_a) * max(radj_acs_dz, 0.0))

    return {
        "acs_delta_z": float(acs_dz),
        "acs_abs_delta_z": float(abs(acs_dz)),
        "role_adj_acs_delta_z": float(radj_acs_dz),
        "role_adj_acs_topq_z": float(radj_acs_topq),
        "role_adj_acs_p90_z": radj_acs_p90_z,
        "best_3game_acs_z": best_3game_acs_z,
        "short_4game_acs_z": short_4game_acs_z,
        "short_4game_kd_z": short_4game_kd_z,
        "kd_delta_z": float(kd_dz),
        "role_adj_kd_delta_z": float(radj_kd_dz),
        "adr_delta_z": float(adr_dz),
        "hs_delta_z": float(hs_dz),
        "perf_composite_z": perf_composite,
        "sync_perf_spike_rate": sync_perf_spike_rate,
        "multi_metric_consensus": multi_metric_consensus,
        "acs_std_ratio": float(std_acs_b / std_acs_a),
        "acs_iqr_ratio": float(iqr_acs_b / iqr_acs_a),
        "kd_std_ratio": float(std_kd_b / std_kd_a),
        "acs_bimodality": _sarle_bimodality(radj_acs_b),
        "acs_block_oscillation": block_osc,
        "acs_block_regime_ratio": block_regime_ratio,
        "acs_two_regime_r2": two_regime_r2,
        "acs_seq_cusum_z": float(acs_seq_cusum_z),
        "hour_js_div": hour_js,
        "hour_circular_shift_hrs": float(hour_shift),
        "hour_concentration_diff": float(abs(conc_b - conc_a)),
        "agent_js_div": agent_js,
        "role_js_div": role_js,
        "unseen_agent_rate": unseen_agent_rate,
        "win_rate_surprise_delta": win_surprise_delta,
        "cusum_win_surprise": cusum_surprise,
        "rank_velocity_delta": rank_vel_delta,
        "round_diff_shift": float(rdiff_b - rdiff_a),
        "surrender_rate_a": surrender_rate_a,
        "short_loss_rate_a": short_loss_rate_a,
        "derank_surge_interaction": derank_surge,
    }


def vectorize_features(feat_dict: dict[str, float]) -> np.ndarray:
    """Convert feature dict to ordered float64 vector matching FEATURE_NAMES."""
    return np.array([feat_dict[name] for name in FEATURE_NAMES], dtype=np.float64)
