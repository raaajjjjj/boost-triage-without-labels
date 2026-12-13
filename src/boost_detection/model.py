"""Self-supervised account-swap verifier and unsupervised statistical baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from boost_detection.datasets import SelfSupervisedPairDataset
from boost_detection.features import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    RoleBaselines,
    extract_window_pair_features,
    vectorize_features,
)
from boost_detection.schema import AccountTrajectory


@dataclass
class WindowScanPoint:
    """Risk score and feature breakdown at a single candidate changepoint."""

    split_idx: int
    score: float
    features: dict[str, float]


@dataclass
class AccountScanResult:
    """Account-level anomaly summary produced by scanning sliding windows."""

    account_id: str
    risk_score: float
    predicted_changepoint_idx: int
    changepoint_timestamp: str
    group_scores: dict[str, float]
    peak_features: dict[str, float]
    timeline: list[WindowScanPoint]
    abstained: bool = False
    abstain_reason: str | None = None
    confidence: float = 1.0
    n_solo_matches: int = 0


class TrajectoryDetector(Protocol):
    """Protocol shared by baseline and ML detectors."""

    def scan_account(
        self,
        account: AccountTrajectory,
        precomputed: tuple[list[int], list[dict[str, float]], np.ndarray] | None = None,
    ) -> AccountScanResult: ...


def precompute_account_windows(
    account: AccountTrajectory,
    baseline_len: int = 25,
    candidate_len: int = 12,
    stride: int = 2,
    role_baselines: RoleBaselines | None = None,
    solo_only: bool = True,
) -> tuple[list[int], list[dict[str, float]], np.ndarray]:
    """Extract sliding-window feature dicts and matrix once per account.

    When solo_only=True (default), excludes partyId matches so friend/stack carries
    do not masquerade as solo account swaps, while mapping split_indices back to the
    full match history. Returns empty structures when solo history is too thin so
    detectors can emit an explicit abstain state instead of crashing.
    """
    full_matches = account.sorted_matches()
    if solo_only:
        indexed_solo = [(idx, m) for idx, m in enumerate(full_matches) if m.party_id is None]
    else:
        indexed_solo = list(enumerate(full_matches))

    solo_matches = [m for _, m in indexed_solo]
    orig_indices = [idx for idx, _ in indexed_solo]

    if len(solo_matches) < baseline_len + candidate_len:
        return [], [], np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)

    local_splits = list(range(baseline_len, len(solo_matches) - candidate_len + 1, stride))
    split_indices: list[int] = []
    feat_dicts: list[dict[str, float]] = []
    vectors: list[np.ndarray] = []
    for sp in local_splits:
        win_a = solo_matches[sp - baseline_len : sp]
        win_b = solo_matches[sp : sp + candidate_len]
        fd = extract_window_pair_features(win_a, win_b, role_baselines=role_baselines)
        split_indices.append(orig_indices[sp])
        feat_dicts.append(fd)
        vectors.append(vectorize_features(fd))
    return split_indices, feat_dicts, np.vstack(vectors)


def make_abstained_scan(
    account: AccountTrajectory,
    baseline_len: int,
    candidate_len: int,
    n_solo: int,
) -> AccountScanResult:
    """Construct an explicit low-confidence abstain result when solo history is too thin."""
    full_matches = account.sorted_matches()
    ts = full_matches[-1].timestamp.isoformat() if full_matches else ""
    return AccountScanResult(
        account_id=account.account_id,
        risk_score=0.0,
        predicted_changepoint_idx=0,
        changepoint_timestamp=ts,
        group_scores={grp: 0.0 for grp in FEATURE_GROUPS},
        peak_features={},
        timeline=[],
        abstained=True,
        abstain_reason=f"insufficient_solo_history (n_solo={n_solo} < {baseline_len + candidate_len})",
        confidence=0.0,
        n_solo_matches=n_solo,
    )


def _compute_group_scores(feat_dict: dict[str, float]) -> dict[str, float]:
    """Compute normalized [0, 1]-ish diagnostic sub-scores per behavioral pillar."""
    perf = float(
        np.clip(
            0.35 * max(feat_dict["role_adj_acs_delta_z"], 0.0)
            + 0.30 * max(feat_dict["role_adj_kd_delta_z"], 0.0)
            + 0.20 * max(feat_dict["adr_delta_z"], 0.0)
            + 0.15 * max(feat_dict["hs_delta_z"], 0.0),
            0.0,
            4.0,
        )
        / 2.5
    )
    toggling = float(
        np.clip(
            0.45 * max(feat_dict["acs_std_ratio"] - 1.0, 0.0)
            + 0.35 * max(feat_dict["acs_iqr_ratio"] - 1.0, 0.0)
            + 0.40 * max(feat_dict["acs_bimodality"] - 0.45, 0.0),
            0.0,
            2.0,
        )
    )
    schedule = float(
        np.clip(
            1.6 * feat_dict["hour_js_div"]
            + 0.08 * feat_dict["hour_circular_shift_hrs"],
            0.0,
            1.5,
        )
    )
    repertoire = float(
        np.clip(
            1.3 * feat_dict["agent_js_div"]
            + 0.9 * feat_dict["role_js_div"]
            + 0.7 * feat_dict["unseen_agent_rate"],
            0.0,
            1.5,
        )
    )
    outcome = float(
        np.clip(
            0.40 * max(feat_dict["cusum_win_surprise"] - 0.8, 0.0)
            + 1.2 * max(feat_dict["win_rate_surprise_delta"], 0.0)
            + 0.8 * feat_dict["derank_surge_interaction"],
            0.0,
            2.0,
        )
    )
    return {
        "performance": min(perf, 1.0),
        "toggling": min(toggling, 1.0),
        "schedule": min(schedule, 1.0),
        "repertoire": min(repertoire, 1.0),
        "outcome_rank": min(outcome, 1.0),
    }


def _scan_windows(
    account: AccountTrajectory,
    score_fn,
    baseline_len: int,
    candidate_len: int,
    stride: int,
    precomputed: tuple[list[int], list[dict[str, float]], np.ndarray] | None = None,
    role_baselines: RoleBaselines | None = None,
    solo_only: bool = True,
) -> AccountScanResult:
    matches = account.sorted_matches()
    n_solo = sum(1 for m in matches if m.party_id is None) if solo_only else len(matches)
    if precomputed is not None:
        split_indices, feat_dicts, X_scan = precomputed
    else:
        split_indices, feat_dicts, X_scan = precompute_account_windows(
            account,
            baseline_len=baseline_len,
            candidate_len=candidate_len,
            stride=stride,
            role_baselines=role_baselines,
            solo_only=solo_only,
        )

    if len(split_indices) == 0:
        return make_abstained_scan(account, baseline_len, candidate_len, n_solo)

    raw_scores = score_fn(X_scan)

    # Causal edge-safe smoothing (no zero-pad drop on latest window)
    if len(raw_scores) >= 2:
        smoothed = np.empty_like(raw_scores, dtype=float)
        smoothed[0] = float(raw_scores[0])
        for idx in range(1, len(raw_scores)):
            smoothed[idx] = 0.65 * float(raw_scores[idx]) + 0.35 * smoothed[idx - 1]
    else:
        smoothed = raw_scores

    timeline = [
        WindowScanPoint(split_idx=sp, score=float(sc), features=fd)
        for sp, sc, fd in zip(split_indices, raw_scores, feat_dicts)
    ]

    best_pos = int(np.argmax(smoothed))
    best_point = timeline[best_pos]
    risk_score = float(smoothed[best_pos])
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


class StatisticalAnomalyBaseline:
    """Unsupervised multi-signal behavioral divergence + CUSUM baseline."""

    def __init__(
        self,
        baseline_len: int = 25,
        candidate_len: int = 12,
        stride: int = 2,
    ) -> None:
        self.baseline_len = baseline_len
        self.candidate_len = candidate_len
        self.stride = stride

    def _score_matrix(self, X: np.ndarray) -> np.ndarray:
        idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
        raw = (
            0.35 * np.clip(X[:, idx["perf_composite_z"]], 0.0, 4.0)
            + 0.25 * np.clip(X[:, idx["hour_js_div"]] * 4.0, 0.0, 2.0)
            + 0.20 * np.clip(X[:, idx["agent_js_div"]] * 3.0, 0.0, 2.0)
            + 0.20 * np.clip(X[:, idx["cusum_win_surprise"]], 0.0, 3.0)
            + 0.20 * np.clip(X[:, idx["acs_std_ratio"]] - 1.0, 0.0, 2.0)
            + 0.25 * np.clip(X[:, idx["derank_surge_interaction"]], 0.0, 2.5)
        )
        # Sigmoid squash to (0, 1)
        return 1.0 / (1.0 + np.exp(-(raw - 1.6)))

    def scan_account(
        self,
        account: AccountTrajectory,
        precomputed: tuple[list[int], list[dict[str, float]], np.ndarray] | None = None,
    ) -> AccountScanResult:
        return _scan_windows(
            account,
            score_fn=self._score_matrix,
            baseline_len=self.baseline_len,
            candidate_len=self.candidate_len,
            stride=self.stride,
            precomputed=precomputed,
        )


class SingleFeatureBaseline:
    """Trivial single-feature baseline (max of standardized performance jump)."""

    def __init__(
        self,
        feature_name: str = "role_adj_acs_delta_z",
        baseline_len: int = 25,
        candidate_len: int = 12,
        stride: int = 2,
    ) -> None:
        self.feature_name = feature_name
        self.baseline_len = baseline_len
        self.candidate_len = candidate_len
        self.stride = stride

    def _score_matrix(self, X: np.ndarray) -> np.ndarray:
        idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
        val = X[:, idx[self.feature_name]]
        return 1.0 / (1.0 + np.exp(-np.clip(val - 1.0, -20.0, 20.0)))

    def scan_account(
        self,
        account: AccountTrajectory,
        precomputed: tuple[list[int], list[dict[str, float]], np.ndarray] | None = None,
    ) -> AccountScanResult:
        return _scan_windows(
            account,
            score_fn=self._score_matrix,
            baseline_len=self.baseline_len,
            candidate_len=self.candidate_len,
            stride=self.stride,
            precomputed=precomputed,
        )


class DiscontinuityBaseline:
    """Ablation baseline: detects ANY behavioral/distributional discontinuity.

    Symmetric across upward boosts, downward slumps, agent switches, and
    schedule shifts—used to test whether UTB learned directional boosting
    rather than generic non-stationarity.
    """

    def __init__(
        self,
        baseline_len: int = 25,
        candidate_len: int = 12,
        stride: int = 2,
    ) -> None:
        self.baseline_len = baseline_len
        self.candidate_len = candidate_len
        self.stride = stride

    def _score_matrix(self, X: np.ndarray) -> np.ndarray:
        idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
        std_ratio = np.clip(X[:, idx["acs_std_ratio"]], 0.25, 4.0)
        sym_var_shift = np.maximum(std_ratio, 1.0 / std_ratio) - 1.0
        raw = (
            0.35 * np.clip(np.abs(X[:, idx["role_adj_acs_delta_z"]]), 0.0, 4.0)
            + 0.25 * np.clip(np.abs(X[:, idx["role_adj_kd_delta_z"]]), 0.0, 4.0)
            + 0.20 * np.clip(np.abs(X[:, idx["hs_delta_z"]]), 0.0, 4.0)
            + 0.35 * np.clip(X[:, idx["hour_js_div"]] * 2.5, 0.0, 2.0)
            + 0.35 * np.clip(X[:, idx["agent_js_div"]] * 2.0, 0.0, 2.0)
            + 0.25 * np.clip(X[:, idx["role_js_div"]] * 2.0, 0.0, 2.0)
            + 0.30 * np.clip(np.abs(X[:, idx["win_rate_surprise_delta"]]) * 3.0, 0.0, 2.0)
            + 0.25 * np.clip(sym_var_shift, 0.0, 2.0)
        )
        return 1.0 / (1.0 + np.exp(-(raw - 2.0)))

    def scan_account(
        self,
        account: AccountTrajectory,
        precomputed: tuple[list[int], list[dict[str, float]], np.ndarray] | None = None,
    ) -> AccountScanResult:
        return _scan_windows(
            account,
            score_fn=self._score_matrix,
            baseline_len=self.baseline_len,
            candidate_len=self.candidate_len,
            stride=self.stride,
            precomputed=precomputed,
        )


class SingleFeatureBaseline:
    """Trivial single-feature baseline (max of standardized performance jump)."""

    def __init__(
        self,
        feature_name: str = "role_adj_acs_delta_z",
        baseline_len: int = 25,
        candidate_len: int = 12,
        stride: int = 2,
    ) -> None:
        self.feature_name = feature_name
        self.baseline_len = baseline_len
        self.candidate_len = candidate_len
        self.stride = stride

    def _score_matrix(self, X: np.ndarray) -> np.ndarray:
        idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
        val = X[:, idx[self.feature_name]]
        return 1.0 / (1.0 + np.exp(-np.clip(val - 1.0, -20.0, 20.0)))

    def scan_account(
        self,
        account: AccountTrajectory,
        precomputed: tuple[list[int], list[dict[str, float]], np.ndarray] | None = None,
    ) -> AccountScanResult:
        return _scan_windows(
            account,
            score_fn=self._score_matrix,
            baseline_len=self.baseline_len,
            candidate_len=self.candidate_len,
            stride=self.stride,
            precomputed=precomputed,
        )


class SelfSupervisedSwapVerifier:
    """ML verifier trained solely on self-supervised same-vs-spliced window pairs."""

    def __init__(
        self,
        model_type: str = "xgboost",
        baseline_len: int = 25,
        candidate_len: int = 12,
        stride: int = 2,
        random_state: int = 42,
    ) -> None:
        self.model_type = model_type
        self.baseline_len = baseline_len
        self.candidate_len = candidate_len
        self.stride = stride
        self.random_state = random_state

        if model_type == "xgboost":
            self.estimator = XGBClassifier(
                n_estimators=220,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                eval_metric="logloss",
                random_state=random_state,
            )
        elif model_type == "logreg":
            self.estimator = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=random_state)),
                ]
            )
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        self.pair_train_roc_auc: float | None = None
        self.role_baselines: RoleBaselines | None = None

    def fit(
        self,
        dataset: SelfSupervisedPairDataset,
        role_baselines: RoleBaselines | None = None,
    ) -> SelfSupervisedSwapVerifier:
        self.role_baselines = role_baselines
        self.estimator.fit(dataset.X, dataset.y)
        probs = self.estimator.predict_proba(dataset.X)[:, 1]
        self.pair_train_roc_auc = float(roc_auc_score(dataset.y, probs))
        return self

    def predict_pair_proba(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]

    def feature_importances(self) -> dict[str, float]:
        if self.model_type == "xgboost":
            imp = self.estimator.feature_importances_
        else:
            coefs = np.abs(self.estimator.named_steps["clf"].coef_[0])
            imp = coefs / max(float(np.sum(coefs)), 1e-9)
        return dict(
            sorted(
                {name: float(val) for name, val in zip(FEATURE_NAMES, imp)}.items(),
                key=lambda kv: kv[1],
                reverse=True,
            )
        )

    def group_importances(self) -> dict[str, float]:
        fi = self.feature_importances()
        return {
            grp: float(sum(fi[f] for f in feats))
            for grp, feats in FEATURE_GROUPS.items()
        }

    def scan_account(
        self,
        account: AccountTrajectory,
        precomputed: tuple[list[int], list[dict[str, float]], np.ndarray] | None = None,
    ) -> AccountScanResult:
        return _scan_windows(
            account,
            score_fn=self.predict_pair_proba,
            baseline_len=self.baseline_len,
            candidate_len=self.candidate_len,
            stride=self.stride,
            precomputed=precomputed,
            role_baselines=self.role_baselines,
        )
