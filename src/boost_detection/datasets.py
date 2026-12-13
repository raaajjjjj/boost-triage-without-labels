"""Self-supervised window-pair dataset construction (zero ban labels needed)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from boost_detection.features import (
    RoleBaselines,
    extract_window_pair_features,
    vectorize_features,
)
from boost_detection.schema import AccountTrajectory, MatchRecord


@dataclass
class SelfSupervisedPairDataset:
    """Training matrix of (Window A, Window B) pairs labeled purely by identity."""

    X: np.ndarray
    y: np.ndarray  # 0 = same account adjacent windows, 1 = different account swap/mix
    pair_meta: list[dict[str, str]]


def _splice_toggling_window(
    rng: np.random.Generator,
    owner_matches: list[MatchRecord],
    other_matches: list[MatchRecord],
) -> list[MatchRecord]:
    """Mix alternating 3-5 match blocks to teach the verifier bimodal toggling."""
    n = min(len(owner_matches), len(other_matches))
    mixed: list[MatchRecord] = []
    use_other = True
    i = 0
    while i < n:
        blk = int(rng.integers(3, 6))
        src = other_matches if use_other else owner_matches
        mixed.extend(src[i : min(i + blk, n)])
        i += blk
        use_other = not use_other
    return mixed


def _anchor_tier_context(
    source_matches: list[MatchRecord],
    owner_template: list[MatchRecord],
) -> list[MatchRecord]:
    """Keep competitive_tier and lobby_avg_tier on the owner's rank track (no rank teleport)."""
    anchored: list[MatchRecord] = []
    n_tpl = len(owner_template)
    for idx, m in enumerate(source_matches):
        tpl = owner_template[idx % n_tpl]
        anchored.append(
            m.model_copy(
                update={
                    "competitive_tier": tpl.competitive_tier,
                    "lobby_avg_tier": tpl.lobby_avg_tier,
                }
            )
        )
    return anchored


def _align_repertoire_only(
    source_matches: list[MatchRecord],
    template_matches: list[MatchRecord],
) -> list[MatchRecord]:
    """Copy only agent and role from template (simulates clean meta switch)."""
    aligned: list[MatchRecord] = []
    n_tpl = len(template_matches)
    for idx, m in enumerate(source_matches):
        tpl = template_matches[idx % n_tpl]
        aligned.append(
            m.model_copy(update={"character_id": tpl.character_id, "role": tpl.role})
        )
    return aligned


def _align_schedule_only(
    source_matches: list[MatchRecord],
    template_matches: list[MatchRecord],
) -> list[MatchRecord]:
    """Copy only timestamps from template (simulates clean schedule shift)."""
    aligned: list[MatchRecord] = []
    n_tpl = len(template_matches)
    for idx, m in enumerate(source_matches):
        tpl = template_matches[idx % n_tpl]
        aligned.append(m.model_copy(update={"timestamp": tpl.timestamp}))
    return aligned


def _align_repertoire_and_schedule(
    source_matches: list[MatchRecord],
    template_matches: list[MatchRecord],
) -> list[MatchRecord]:
    """Copy agent, role, and timestamp from template while keeping source combat/win stats."""
    aligned: list[MatchRecord] = []
    n_tpl = len(template_matches)
    for idx, m in enumerate(source_matches):
        tpl = template_matches[idx % n_tpl]
        aligned.append(
            m.model_copy(
                update={
                    "character_id": tpl.character_id,
                    "role": tpl.role,
                    "timestamp": tpl.timestamp,
                }
            )
        )
    return aligned


def build_self_supervised_pairs(
    accounts: list[AccountTrajectory],
    baseline_len: int = 25,
    candidate_len: int = 12,
    pairs_per_account: int = 8,
    seed: int = 42,
    role_baselines: RoleBaselines | None = None,
    solo_only: bool = True,
) -> SelfSupervisedPairDataset:
    """Construct hardened same-account vs. spliced-account pairs from unlabeled data.

    When solo_only=True, filters out partyId matches so party-carry variance never
    contaminates Pillar 1's solo operator-consistency training pairs.
    """
    rng = np.random.default_rng(seed)
    min_required = baseline_len + candidate_len + 2
    sorted_by_acct: list[list[MatchRecord]] = []
    usable: list[AccountTrajectory] = []
    for a in accounts:
        ms = a.sorted_matches()
        if solo_only:
            ms = [m for m in ms if m.party_id is None]
        if len(ms) >= min_required:
            usable.append(a)
            sorted_by_acct.append(ms)
    if len(usable) < 2:
        raise ValueError("Need at least 2 accounts with sufficient solo matches.")
    acct_tiers = np.array(
        [float(np.median([m.competitive_tier for m in ms])) for ms in sorted_by_acct]
    )

    rows: list[np.ndarray] = []
    labels: list[int] = []
    meta: list[dict[str, str]] = []

    for idx_a, matches_a in enumerate(sorted_by_acct):
        max_split = len(matches_a) - candidate_len
        splits = rng.integers(baseline_len, max_split + 1, size=pairs_per_account)

        for sp in splits:
            win_a = matches_a[sp - baseline_len : sp]
            win_b_same = matches_a[sp : sp + candidate_len]

            # 30% hard negatives (10% repertoire drift, 10% schedule drift, 10% mild form surge)
            # so normal meta/weekend shifts and natural hot streaks don't false-flag.
            neg_type = "same_account"
            win_b_neg = win_b_same
            r_neg = rng.random()
            if r_neg < 0.30:
                idx_tpl = int(rng.integers(0, len(sorted_by_acct) - 1))
                if idx_tpl >= idx_a:
                    idx_tpl += 1
                ms_tpl = sorted_by_acct[idx_tpl]
                st_tpl = int(rng.integers(0, len(ms_tpl) - candidate_len + 1))
                tpl_slice = ms_tpl[st_tpl : st_tpl + candidate_len]
                if r_neg < 0.10:
                    win_b_neg = _align_repertoire_only(win_b_same, tpl_slice)
                    neg_type = "same_account_repertoire_drift"
                elif r_neg < 0.20:
                    win_b_neg = _align_schedule_only(win_b_same, tpl_slice)
                    neg_type = "same_account_schedule_drift"
                else:
                    win_b_neg = [
                        m.model_copy(
                            update={
                                "acs": float(min(480.0, m.acs * 1.12 + 12.0)),
                                "adr": float(min(320.0, m.adr * 1.10 + 8.0)),
                            }
                        )
                        for m in win_b_same
                    ]
                    neg_type = "same_account_form_surge"

            feats_same = extract_window_pair_features(
                win_a, win_b_neg, role_baselines=role_baselines
            )
            rows.append(vectorize_features(feats_same))
            labels.append(0)
            meta.append(
                {
                    "acct_a": usable[idx_a].account_id,
                    "acct_b": usable[idx_a].account_id,
                    "pair_type": neg_type,
                }
            )

            # Sample a different account (bias 70% toward higher-tier swap)
            tier_a = acct_tiers[idx_a]
            higher_candidates = np.where(acct_tiers >= tier_a + 1.5)[0]
            if len(higher_candidates) > 0 and rng.random() < 0.70:
                idx_b = int(rng.choice(higher_candidates))
            else:
                idx_b = int(rng.integers(0, len(sorted_by_acct) - 1))
                if idx_b >= idx_a:
                    idx_b += 1

            matches_b = sorted_by_acct[idx_b]
            start_b = int(rng.integers(0, len(matches_b) - candidate_len + 1))
            win_b_other = _anchor_tier_context(
                matches_b[start_b : start_b + candidate_len], win_b_same
            )

            r_pos = rng.random()
            if r_pos < 0.30:
                # Toggling splice (half of them stealth-aligned)
                other_src = (
                    _align_repertoire_and_schedule(win_b_other, win_b_same)
                    if rng.random() < 0.40
                    else win_b_other
                )
                win_b_swap = _splice_toggling_window(rng, win_b_same, other_src)
                ptype = "self_sup_toggling_splice"
            elif r_pos < 0.55:
                # Hard positive: stealth swap wearing owner's agent/schedule
                win_b_swap = _align_repertoire_and_schedule(win_b_other, win_b_same)
                ptype = "self_sup_stealth_swap"
            else:
                win_b_swap = win_b_other
                ptype = "self_sup_swap"

            feats_swap = extract_window_pair_features(
                win_a, win_b_swap, role_baselines=role_baselines
            )
            rows.append(vectorize_features(feats_swap))
            labels.append(1)
            meta.append(
                {
                    "acct_a": usable[idx_a].account_id,
                    "acct_b": usable[idx_b].account_id,
                    "pair_type": ptype,
                }
            )

    return SelfSupervisedPairDataset(
        X=np.vstack(rows),
        y=np.array(labels, dtype=np.int64),
        pair_meta=meta,
    )
