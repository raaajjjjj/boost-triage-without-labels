"""UTB (Unboosting the Boosting): Finetuned XGBoost + Hybrid Behavioral Verifier.

Combines complementary models (GroupKFold-tuned XGBoost, MLPClassifier,
LogisticRegression, and an Unsupervised Behavioral Divergence & CUSUM Prior)
and calibrates both component blending and sliding-window aggregation
(peak vs. sustained regime) directly at the account level using strictly
self-supervised account splices from the unlabeled training split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from boost_detection.datasets import (
    SelfSupervisedPairDataset,
    _align_repertoire_and_schedule,
    _anchor_tier_context,
    _splice_toggling_window,
    build_self_supervised_pairs,
)
from boost_detection.features import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    ROLE_ACS_BASE,
    RoleBaselines,
    _expected_win_prob,
)
from boost_detection.model import (
    AccountScanResult,
    WindowScanPoint,
    _compute_group_scores,
    make_abstained_scan,
    precompute_account_windows,
)
from boost_detection.schema import AccountTrajectory

XGB_TUNING_CANDIDATES: list[dict[str, float | int]] = [
    {"n_estimators": 220, "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 1, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.0, "reg_lambda": 2.0},
    {"n_estimators": 220, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 3, "subsample": 0.85, "colsample_bytree": 0.80, "reg_alpha": 0.2, "reg_lambda": 3.0},
    {"n_estimators": 280, "max_depth": 4, "learning_rate": 0.04, "min_child_weight": 4, "subsample": 0.80, "colsample_bytree": 0.75, "reg_alpha": 0.5, "reg_lambda": 4.0},
    {"n_estimators": 320, "max_depth": 4, "learning_rate": 0.035, "min_child_weight": 2, "subsample": 0.85, "colsample_bytree": 0.85, "reg_alpha": 0.1, "reg_lambda": 2.0},
    {"n_estimators": 240, "max_depth": 5, "learning_rate": 0.04, "min_child_weight": 5, "subsample": 0.80, "colsample_bytree": 0.70, "reg_alpha": 0.5, "reg_lambda": 5.0},
    {"n_estimators": 350, "max_depth": 3, "learning_rate": 0.03, "min_child_weight": 2, "subsample": 0.90, "colsample_bytree": 0.85, "reg_alpha": 0.2, "reg_lambda": 2.5},
]

_FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _clip_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def _recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, fpr: float) -> float:
    neg = y_score[y_true == 0]
    thr = float(np.quantile(neg, 1.0 - fpr))
    pos = y_score[y_true == 1]
    return float(np.mean(pos > thr)) if len(pos) > 0 else 0.0


def _unsupervised_stat_divergence(X: np.ndarray) -> np.ndarray:
    """Unbounded multi-signal behavioral divergence + toggling + CUSUM score."""
    return (
        0.38 * np.clip(X[:, _FEAT_IDX["perf_composite_z"]], 0.0, 4.5)
        + 0.25 * np.clip(X[:, _FEAT_IDX["multi_metric_consensus"]], 0.0, 4.0)
        + 0.25 * np.clip(X[:, _FEAT_IDX["best_3game_acs_z"]], 0.0, 4.5) * 0.35
        + 0.20 * np.clip(X[:, _FEAT_IDX["short_4game_acs_z"]], 0.0, 4.5) * 0.35
        + 0.24 * np.clip(X[:, _FEAT_IDX["hour_js_div"]] * 3.5, 0.0, 2.0)
        + 0.20 * np.clip(X[:, _FEAT_IDX["agent_js_div"]] * 2.5, 0.0, 2.0)
        + 0.28 * np.clip(X[:, _FEAT_IDX["cusum_win_surprise"]], 0.0, 3.5)
        + 0.28 * np.clip(X[:, _FEAT_IDX["acs_std_ratio"]] - 1.0, 0.0, 2.2)
        + 0.22 * np.clip(X[:, _FEAT_IDX["acs_block_regime_ratio"]] - 0.5, 0.0, 2.0)
        + 0.35 * np.clip(X[:, _FEAT_IDX["acs_two_regime_r2"]], 0.0, 1.0)
        + 0.25 * np.clip(X[:, _FEAT_IDX["acs_seq_cusum_z"]], 0.0, 4.0)
        + 0.30 * np.clip(X[:, _FEAT_IDX["derank_surge_interaction"]], 0.0, 3.0)
    )


def _trajectory_sequential_cusum(
    account: AccountTrajectory,
    baseline_len: int,
    role_baselines: RoleBaselines | None = None,
    solo_only: bool = True,
) -> float:
    """Sequential CUSUM changepoint statistic across an account's solo trajectory."""
    ms = account.sorted_matches()
    if solo_only:
        ms = [m for m in ms if m.party_id is None]
    if len(ms) < baseline_len + 4:
        return 0.0
    acs_map = role_baselines.acs_offset if role_baselines else ROLE_ACS_BASE
    radj = np.array([m.acs - acs_map.get(m.role, 0.0) for m in ms], dtype=float)
    mu_0 = float(np.mean(radj[:baseline_len]))
    std_0 = max(float(np.std(radj[:baseline_len], ddof=1)), 28.0)

    s_acs = 0.0
    max_acs = 0.0
    s_wr = 0.0
    max_wr = 0.0
    for idx in range(baseline_len, len(ms)):
        z_acs = (radj[idx] - mu_0) / std_0
        s_acs = max(0.0, s_acs + float(z_acs) - 0.45)
        if s_acs > max_acs:
            max_acs = s_acs
        res_wr = (1.0 if ms[idx].won else 0.0) - _expected_win_prob(ms[idx])
        s_wr = max(0.0, s_wr + res_wr - 0.08)
        if s_wr > max_wr:
            max_wr = s_wr
    return float(0.55 * max_acs + 0.90 * max_wr)


def _causal_smooth_logits(raw_logits: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """Edge-safe exponential smoothing (avoids boundary shrinkage from zero-padded convolve)."""
    if len(raw_logits) < 2:
        return raw_logits
    out = np.empty_like(raw_logits, dtype=float)
    out[0] = float(raw_logits[0])
    beta = 1.0 - alpha
    for idx in range(1, len(raw_logits)):
        out[idx] = alpha * float(raw_logits[idx]) + beta * out[idx - 1]
    return out


@dataclass
class UTBTuningSummary:
    """Diagnostics recorded during zero-leakage self-supervised tuning."""

    best_xgb_params: dict[str, float | int]
    cv_xgb_score: float
    oof_component_aucs: dict[str, float]
    oof_utb_roc_auc: float
    oof_utb_pr_auc: float
    meta_weights: dict[str, float]
    agg_policy: tuple[float, int]


class UTBVerifier:
    """UTB (Unboosting the Boosting): Finetuned Hybrid Behavioral Verifier."""

    def __init__(
        self,
        baseline_len: int = 25,
        candidate_len: int = 12,
        stride: int = 2,
        n_cv_splits: int = 3,
        random_state: int = 42,
    ) -> None:
        self.baseline_len = baseline_len
        self.candidate_len = candidate_len
        self.stride = stride
        self.n_cv_splits = n_cv_splits
        self.random_state = random_state

        self.best_xgb_params: dict[str, float | int] = dict(XGB_TUNING_CANDIDATES[0])
        self.xgb_model: XGBClassifier | None = None
        self.short_xgb_model: XGBClassifier | None = None
        self.logreg_model: Pipeline | None = None
        self.mlp_model: Pipeline | None = None
        self.stat_mean: float = 0.0
        self.stat_std: float = 1.0
        self.seq_mean: float = 1.5
        self.seq_std: float = 1.0

        self.meta_w: np.ndarray = np.array([0.7, 0.0, 0.3, 0.0], dtype=float)
        self.meta_b: float = 0.0
        self.peak_weight: float = 0.70
        self.top_k: int = 3
        self.short_len: int = 6
        self.short_weight: float = 0.0
        self.seq_weight: float = 0.0
        self.role_baselines: RoleBaselines | None = None
        self.tuning_summary: UTBTuningSummary | None = None

    def _make_xgb(self, params: dict[str, float | int], seed_offset: int = 0) -> XGBClassifier:
        return XGBClassifier(
            **params,
            eval_metric="logloss",
            random_state=self.random_state + seed_offset,
            n_jobs=1,
        )

    def _make_logreg(self) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=0.4, max_iter=1200, random_state=self.random_state
                    ),
                ),
            ]
        )

    def _make_mlp(self, seed_offset: int = 0) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        alpha=0.05,
                        learning_rate_init=0.002,
                        max_iter=350,
                        early_stopping=True,
                        n_iter_no_change=15,
                        random_state=self.random_state + seed_offset,
                    ),
                ),
            ]
        )

    def _tune_xgb_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
    ) -> tuple[dict[str, float | int], float]:
        gkf = GroupKFold(n_splits=self.n_cv_splits)
        best_params = dict(XGB_TUNING_CANDIDATES[0])
        best_score = -1.0

        for idx, params in enumerate(XGB_TUNING_CANDIDATES):
            oof = np.zeros(len(y), dtype=float)
            for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
                clf = self._make_xgb(params, seed_offset=idx * 10 + fold)
                clf.fit(X[tr_idx], y[tr_idx])
                oof[va_idx] = clf.predict_proba(X[va_idx])[:, 1]
            auc = float(roc_auc_score(y, oof))
            r2 = _recall_at_fpr(y, oof, 0.02)
            obj = 0.50 * auc + 0.50 * r2
            if obj > best_score:
                best_score = obj
                best_params = dict(params)

        return best_params, best_score

    def _fit_meta_weights(
        self,
        Z_oof: np.ndarray,
        y: np.ndarray,
        comp_aucs: list[float],
    ) -> tuple[np.ndarray, float]:
        """Fit non-negative stacking weights, pruning weak components automatically."""
        l2 = 3e-2
        best_auc = max(comp_aucs)
        upper_bounds = [
            5.0 if (auc >= best_auc - 0.03 or idx == 0) else 0.0
            for idx, auc in enumerate(comp_aucs)
        ]

        def loss_fn(theta: np.ndarray) -> float:
            w = theta[:-1]
            b = theta[-1]
            logits = Z_oof @ w + b
            bce = np.mean(np.logaddexp(0.0, logits) - y * logits)
            return float(bce + l2 * np.sum(w * w))

        init = np.array(
            [1.0] + [min(0.4, ub) for ub in upper_bounds[1:]] + [-0.5],
            dtype=float,
        )
        bounds = [(0.40, upper_bounds[0])] + [(0.0, ub) for ub in upper_bounds[1:]] + [(-6.0, 6.0)]
        res = minimize(loss_fn, init, method="L-BFGS-B", bounds=bounds)
        return res.x[:-1], float(res.x[-1])

    def _calibrate_account_policy(
        self,
        dataset: SelfSupervisedPairDataset,
        train_accounts: list[AccountTrajectory],
        role_baselines: RoleBaselines | None,
    ) -> tuple[np.ndarray, float, float, int, float, float]:
        """Select multi-scale blend, sequential CUSUM weight & policy on held-out solo accounts."""
        rng = np.random.default_rng(self.random_state + 7)
        usable = [
            a
            for a in train_accounts
            if sum(1 for m in a.matches if m.party_id is None)
            >= self.baseline_len + self.candidate_len + 2
        ]
        if len(usable) < 12:
            return self.meta_w, self.meta_b, self.peak_weight, self.top_k, 0.0, 0.0

        # Hold out up to 24 solo-eligible accounts for self-supervised account-level validation
        n_val = min(24, max(8, len(usable) // 3))
        perm = rng.permutation(len(usable))
        val_accts = [usable[int(i)] for i in perm[:n_val]]
        val_ids = {a.account_id for a in val_accts}
        tr_accts_fold = [usable[int(i)] for i in perm[n_val:]]

        tr_mask = np.array([m["acct_a"] not in val_ids and m["acct_b"] not in val_ids for m in dataset.pair_meta])
        if np.sum(tr_mask) < 40:
            return self.meta_w, self.meta_b, self.peak_weight, self.top_k, 0.0, 0.0

        X_tr, y_tr = dataset.X[tr_mask], dataset.y[tr_mask]
        xgb_v = self._make_xgb(self.best_xgb_params, seed_offset=99).fit(X_tr, y_tr)
        lr_v = self._make_logreg().fit(X_tr, y_tr)
        mlp_v = self._make_mlp(seed_offset=99).fit(X_tr, y_tr)

        short_xgb_v: XGBClassifier | None = None
        if len(tr_accts_fold) >= 4:
            short_ds_v = build_self_supervised_pairs(
                tr_accts_fold,
                baseline_len=self.baseline_len,
                candidate_len=self.short_len,
                pairs_per_account=6,
                seed=self.random_state + 109,
                role_baselines=role_baselines,
                solo_only=True,
            )
            short_xgb_v = self._make_xgb(self.best_xgb_params, seed_offset=109).fit(
                short_ds_v.X, short_ds_v.y
            )

        # Build self-supervised account splices purely inside solo matches of val_accts
        sorted_val = [
            (a.account_id, [m for m in a.sorted_matches() if m.party_id is None])
            for a in val_accts
        ]
        tiers = np.array([float(np.median([m.competitive_tier for m in ms])) for _, ms in sorted_val])
        val_trajs: list[AccountTrajectory] = []
        val_labels: list[int] = []

        for idx, (aid, ms) in enumerate(sorted_val):
            val_trajs.append(AccountTrajectory(account_id=aid, matches=ms))
            val_labels.append(0)

            higher = np.where(tiers >= tiers[idx] + 1.5)[0]
            donor_idx = int(rng.choice(higher)) if len(higher) > 0 else (idx + 1) % len(sorted_val)
            _, donor_ms = sorted_val[donor_idx]
            cp = max(self.baseline_len + 2, len(ms) - min(24, max(16, len(ms) // 3)))
            tail_len = len(ms) - cp
            d_start = int(rng.integers(0, max(1, len(donor_ms) - tail_len + 1)))
            owner_tail = ms[cp:]
            donor_tail = _anchor_tier_context(donor_ms[d_start : d_start + tail_len], owner_tail)

            mode = idx % 3
            if mode == 1:
                mixed = _splice_toggling_window(rng, owner_tail, donor_tail)
                tail = [m.model_copy(update={"timestamp": owner_tail[i].timestamp}) for i, m in enumerate(mixed)]
            elif mode == 2:
                tail = _align_repertoire_and_schedule(donor_tail, owner_tail)
            else:
                tail = [
                    m.model_copy(
                        update={
                            "timestamp": owner_tail[i].timestamp.replace(
                                hour=m.timestamp.hour, minute=m.timestamp.minute, second=m.timestamp.second
                            )
                        }
                    )
                    for i, m in enumerate(donor_tail)
                ]
            fixed = []
            prev_ts = ms[cp - 1].timestamp
            for m in tail:
                ts = m.timestamp if m.timestamp > prev_ts else prev_ts + (ms[1].timestamp - ms[0].timestamp)
                if ts <= prev_ts:
                    from datetime import timedelta
                    ts = prev_ts + timedelta(minutes=40)
                prev_ts = ts
                fixed.append(m.model_copy(update={"timestamp": ts}))
            val_trajs.append(AccountTrajectory(account_id=f"{aid}_valswap", matches=ms[:cp] + fixed))
            val_labels.append(1)

        y_val = np.array(val_labels, dtype=np.int64)
        comp_logits_list: list[np.ndarray] = []
        short_scores: list[float] = []
        seq_raw: list[float] = []
        for traj in val_trajs:
            _, _, X_w = precompute_account_windows(
                traj,
                baseline_len=self.baseline_len,
                candidate_len=self.candidate_len,
                stride=self.stride,
                role_baselines=role_baselines,
                solo_only=True,
            )
            stat_z = (_unsupervised_stat_divergence(X_w) - self.stat_mean) / self.stat_std
            Z = np.column_stack(
                [
                    _clip_logit(xgb_v.predict_proba(X_w)[:, 1]),
                    _clip_logit(lr_v.predict_proba(X_w)[:, 1]),
                    _clip_logit(mlp_v.predict_proba(X_w)[:, 1]),
                    np.clip(stat_z, -3.0, 6.0),
                ]
            )
            comp_logits_list.append(Z)

            if short_xgb_v is not None:
                _, _, X_s = precompute_account_windows(
                    traj,
                    baseline_len=self.baseline_len,
                    candidate_len=self.short_len,
                    stride=self.stride,
                    role_baselines=role_baselines,
                    solo_only=True,
                )
                if len(X_s) > 0:
                    ls = _clip_logit(short_xgb_v.predict_proba(X_s)[:, 1])
                    kk_s = min(3, len(ls))
                    short_scores.append(0.55 * float(np.max(ls)) + 0.45 * float(np.mean(np.sort(ls)[-kk_s:])))
                else:
                    short_scores.append(0.0)
            else:
                short_scores.append(0.0)

            seq_raw.append(
                _trajectory_sequential_cusum(
                    traj, baseline_len=self.baseline_len, role_baselines=role_baselines, solo_only=True
                )
            )

        clean_seq = np.array([seq_raw[i] for i in range(len(y_val)) if y_val[i] == 0], dtype=float)
        self.seq_mean = float(np.mean(clean_seq)) if len(clean_seq) > 0 else 1.5
        self.seq_std = max(float(np.std(clean_seq, ddof=1)) if len(clean_seq) > 1 else 1.0, 0.35)
        seq_z = np.clip((np.array(seq_raw) - self.seq_mean) / self.seq_std, -2.0, 5.0)
        short_arr = np.array(short_scores, dtype=float)

        w_meta = self.meta_w / max(float(np.sum(self.meta_w)), 1e-9)
        blend_candidates = [
            w_meta,
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.array([0.85, 0.15, 0.0, 0.0]),
            np.array([0.75, 0.0, 0.25, 0.0]),
        ]
        if float(roc_auc_score(y_val, [float(np.max(Z[:, 3])) for Z in comp_logits_list])) >= 0.72:
            blend_candidates.append(np.array([0.80, 0.0, 0.0, 0.20]))
            blend_candidates.append(np.array([0.65, 0.0, 0.20, 0.15]))
        agg_candidates = [(1.0, 1), (0.80, 2), (0.55, 4)]
        short_cands = (0.0, 0.25, 0.40) if short_xgb_v is not None else (0.0,)
        seq_cands = (0.0, 0.15)

        best_score = -1.0
        best_w, best_pw, best_k, best_sw, best_qw = w_meta, 0.70, 3, 0.0, 0.0
        best_raw_scores = np.zeros(len(val_trajs), dtype=float)

        for w_cand in blend_candidates:
            for pw, k_cand in agg_candidates:
                base_scores = []
                for Z in comp_logits_list:
                    raw_l = Z @ w_cand
                    sm = _causal_smooth_logits(raw_l)
                    peak = float(np.max(sm))
                    kk = min(k_cand, len(sm))
                    sust = float(np.mean(np.sort(sm)[-kk:]))
                    base_scores.append(pw * peak + (1.0 - pw) * sust)
                base_arr = np.array(base_scores, dtype=float)
                for sw in short_cands:
                    for qw in seq_cands:
                        sc = (1.0 - sw) * base_arr + sw * short_arr + qw * seq_z
                        auc = float(roc_auc_score(y_val, sc))
                        r5 = _recall_at_fpr(y_val, sc, 0.05)
                        r1 = _recall_at_fpr(y_val, sc, 0.01)
                        obj = 0.45 * auc + 0.35 * r5 + 0.20 * r1
                        if obj > best_score:
                            best_score = obj
                            best_w, best_pw, best_k, best_sw, best_qw = w_cand, pw, k_cand, sw, qw
                            best_raw_scores = sc

        def _intercept_loss(b_arr: np.ndarray) -> float:
            lg = best_raw_scores + float(b_arr[0])
            return float(np.mean(np.logaddexp(0.0, lg) - y_val * lg) + 1e-3 * float(b_arr[0]) ** 2)

        b_opt = minimize(_intercept_loss, np.array([self.meta_b]), method="L-BFGS-B", bounds=[(-6.0, 6.0)])
        return best_w, float(b_opt.x[0]), best_pw, best_k, best_sw, best_qw

    def fit(
        self,
        dataset: SelfSupervisedPairDataset,
        train_accounts: list[AccountTrajectory] | None = None,
        role_baselines: RoleBaselines | None = None,
    ) -> UTBVerifier:
        self.role_baselines = role_baselines
        X = dataset.X
        y = dataset.y
        groups = np.array([m["acct_a"] for m in dataset.pair_meta])
        is_natural_clean = np.array(
            [m["pair_type"] == "same_account" for m in dataset.pair_meta]
        )

        unique_groups = len(set(groups))
        n_splits = min(self.n_cv_splits, unique_groups)
        gkf = GroupKFold(n_splits=max(2, n_splits))

        # 1. Tune XGBoost on GroupKFold self-supervised pairs
        if unique_groups >= 3:
            self.best_xgb_params, cv_xgb_score = self._tune_xgb_cv(X, y, groups)
        else:
            self.best_xgb_params = dict(XGB_TUNING_CANDIDATES[0])
            cv_xgb_score = 0.0

        # 2. Generate honest out-of-fold component predictions for meta-stacking
        oof_xgb = np.zeros(len(y), dtype=float)
        oof_lr = np.zeros(len(y), dtype=float)
        oof_mlp = np.zeros(len(y), dtype=float)
        raw_stat = _unsupervised_stat_divergence(X)

        clean_idx = np.where(is_natural_clean)[0]
        if len(clean_idx) < 10:
            clean_idx = np.where(y == 0)[0]
        self.stat_mean = float(np.mean(raw_stat[clean_idx]))
        self.stat_std = max(float(np.std(raw_stat[clean_idx], ddof=1)), 0.25)
        stat_z = (raw_stat - self.stat_mean) / self.stat_std

        for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
            xgb_f = self._make_xgb(self.best_xgb_params, seed_offset=fold)
            xgb_f.fit(X[tr_idx], y[tr_idx])
            oof_xgb[va_idx] = xgb_f.predict_proba(X[va_idx])[:, 1]

            lr_f = self._make_logreg()
            lr_f.fit(X[tr_idx], y[tr_idx])
            oof_lr[va_idx] = lr_f.predict_proba(X[va_idx])[:, 1]

            mlp_f = self._make_mlp(seed_offset=fold)
            mlp_f.fit(X[tr_idx], y[tr_idx])
            oof_mlp[va_idx] = mlp_f.predict_proba(X[va_idx])[:, 1]

        Z_oof = np.column_stack(
            [
                _clip_logit(oof_xgb),
                _clip_logit(oof_lr),
                _clip_logit(oof_mlp),
                np.clip(stat_z, -3.0, 6.0),
            ]
        )
        comp_aucs = [
            float(roc_auc_score(y, oof_xgb)),
            float(roc_auc_score(y, oof_lr)),
            float(roc_auc_score(y, oof_mlp)),
            float(roc_auc_score(y, raw_stat)),
        ]
        self.meta_w, self.meta_b = self._fit_meta_weights(Z_oof, y, comp_aucs)

        # 3. Optional account-level multi-scale calibration & short-window head
        if train_accounts is not None:
            (
                self.meta_w,
                self.meta_b,
                self.peak_weight,
                self.top_k,
                self.short_weight,
                self.seq_weight,
            ) = self._calibrate_account_policy(dataset, train_accounts, role_baselines)
            solo_usable = [
                a
                for a in train_accounts
                if sum(1 for m in a.matches if m.party_id is None)
                >= self.baseline_len + self.short_len + 2
            ]
            if len(solo_usable) >= 2 and self.short_weight > 0.0:
                short_ds = build_self_supervised_pairs(
                    solo_usable,
                    baseline_len=self.baseline_len,
                    candidate_len=self.short_len,
                    pairs_per_account=6,
                    seed=self.random_state + 13,
                    role_baselines=role_baselines,
                    solo_only=True,
                )
                self.short_xgb_model = self._make_xgb(self.best_xgb_params, seed_offset=13).fit(
                    short_ds.X, short_ds.y
                )
            else:
                self.short_xgb_model = None

        oof_logits = Z_oof @ self.meta_w + self.meta_b
        oof_utb = 1.0 / (1.0 + np.exp(-oof_logits))

        # 4. Refit supervised components on full self-supervised dataset
        self.xgb_model = self._make_xgb(self.best_xgb_params).fit(X, y)
        self.logreg_model = self._make_logreg().fit(X, y)
        self.mlp_model = self._make_mlp().fit(X, y)

        w_norm = self.meta_w / max(float(np.sum(self.meta_w)), 1e-9)
        self.tuning_summary = UTBTuningSummary(
            best_xgb_params=self.best_xgb_params,
            cv_xgb_score=cv_xgb_score,
            oof_component_aucs={
                "xgb_tuned": comp_aucs[0],
                "logreg": comp_aucs[1],
                "mlp": comp_aucs[2],
                "stat_divergence": comp_aucs[3],
            },
            oof_utb_roc_auc=float(roc_auc_score(y, oof_utb)),
            oof_utb_pr_auc=float(average_precision_score(y, oof_utb)),
            meta_weights={
                "xgb_tuned": float(w_norm[0]),
                "logreg": float(w_norm[1]),
                "mlp": float(w_norm[2]),
                "stat_divergence": float(w_norm[3]),
            },
            agg_policy=(self.peak_weight, self.top_k),
        )
        return self

    def predict_pair_logits(self, X: np.ndarray) -> np.ndarray:
        assert self.xgb_model is not None
        assert self.logreg_model is not None
        assert self.mlp_model is not None

        p_xgb = self.xgb_model.predict_proba(X)[:, 1]
        p_lr = self.logreg_model.predict_proba(X)[:, 1]
        p_mlp = self.mlp_model.predict_proba(X)[:, 1]
        stat_z = (_unsupervised_stat_divergence(X) - self.stat_mean) / self.stat_std

        Z = np.column_stack(
            [
                _clip_logit(p_xgb),
                _clip_logit(p_lr),
                _clip_logit(p_mlp),
                np.clip(stat_z, -3.0, 6.0),
            ]
        )
        return Z @ self.meta_w + self.meta_b

    def predict_pair_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.predict_pair_logits(X)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    def xgb_group_importances(self) -> dict[str, float]:
        assert self.xgb_model is not None
        imp = self.xgb_model.feature_importances_
        fi = {name: float(val) for name, val in zip(FEATURE_NAMES, imp)}
        return {
            grp: float(sum(fi[f] for f in feats))
            for grp, feats in FEATURE_GROUPS.items()
        }

    def scan_account(
        self,
        account: AccountTrajectory,
        precomputed: tuple[list[int], list[dict[str, float]], np.ndarray] | None = None,
    ) -> AccountScanResult:
        """Scan solo-queue trajectory in log-odds space using multi-scale + CUSUM policy."""
        matches = account.sorted_matches()
        n_solo = sum(1 for m in matches if m.party_id is None)
        if precomputed is not None:
            split_indices, feat_dicts, X_scan = precomputed
        else:
            split_indices, feat_dicts, X_scan = precompute_account_windows(
                account,
                baseline_len=self.baseline_len,
                candidate_len=self.candidate_len,
                stride=self.stride,
                role_baselines=self.role_baselines,
                solo_only=True,
            )

        if len(split_indices) == 0:
            return make_abstained_scan(account, self.baseline_len, self.candidate_len, n_solo)

        raw_logits = self.predict_pair_logits(X_scan) - self.meta_b
        raw_probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logits + self.meta_b, -30.0, 30.0)))

        smoothed_logits = _causal_smooth_logits(raw_logits)

        best_pos = int(np.argmax(smoothed_logits))
        peak_logit = float(smoothed_logits[best_pos])
        k = min(self.top_k, len(smoothed_logits))
        sustained_logit = float(np.mean(np.sort(smoothed_logits)[-k:]))
        base_logit = self.peak_weight * peak_logit + (1.0 - self.peak_weight) * sustained_logit

        short_logit = 0.0
        if self.short_xgb_model is not None and self.short_weight > 0.0:
            _, _, X_short = precompute_account_windows(
                account,
                baseline_len=self.baseline_len,
                candidate_len=self.short_len,
                stride=self.stride,
                role_baselines=self.role_baselines,
                solo_only=True,
            )
            if len(X_short) > 0:
                ls = _clip_logit(self.short_xgb_model.predict_proba(X_short)[:, 1])
                kk_s = min(3, len(ls))
                short_logit = 0.55 * float(np.max(ls)) + 0.45 * float(np.mean(np.sort(ls)[-kk_s:]))

        seq_z = 0.0
        if self.seq_weight > 0.0:
            seq_val = _trajectory_sequential_cusum(
                account,
                baseline_len=self.baseline_len,
                role_baselines=self.role_baselines,
                solo_only=True,
            )
            seq_z = float(np.clip((seq_val - self.seq_mean) / self.seq_std, -2.0, 5.0))

        agg_logit = (
            (1.0 - self.short_weight) * base_logit
            + self.short_weight * short_logit
            + self.seq_weight * seq_z
            + self.meta_b
        )
        risk_score = float(1.0 / (1.0 + np.exp(-np.clip(agg_logit, -30.0, 30.0))))

        timeline = [
            WindowScanPoint(split_idx=sp, score=float(pr), features=fd)
            for sp, pr, fd in zip(split_indices, raw_probs, feat_dicts)
        ]
        best_point = timeline[best_pos]
        cp_match = matches[best_point.split_idx]

        return AccountScanResult(
            account_id=account.account_id,
            risk_score=risk_score,
            predicted_changepoint_idx=best_point.split_idx,
            changepoint_timestamp=cp_match.timestamp.isoformat(),
            group_scores=_compute_group_scores(best_point.features),
            peak_features=best_point.features,
            timeline=timeline,
            abstained=False,
            abstain_reason=None,
            confidence=min(1.0, n_solo / 60.0),
            n_solo_matches=n_solo,
        )
