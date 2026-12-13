"""Evaluation metrics with stratified bootstrap 95% CIs, FPR curves, and 1:100 prevalence queue sizing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from boost_detection.model import AccountScanResult, TrajectoryDetector
from boost_detection.schema import AccountTrajectory, BoostArchetype

FPR_CURVE_POINTS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05, 0.10)


@dataclass
class MetricCI:
    """Point estimate with 95% stratified bootstrap confidence interval."""

    estimate: float
    ci_low: float
    ci_high: float

    def fmt(self, decimals: int = 4) -> str:
        return f"{self.estimate:.{decimals}f} [{self.ci_low:.{decimals}f}, {self.ci_high:.{decimals}f}]"


@dataclass
class OperatingPointMetrics:
    """Detector behavior at a specific FPR operating point & 1:100 prevalence."""

    fpr_target: float
    threshold: float
    recall: MetricCI
    precision_at_1pct_prev: MetricCI
    tp_per_10k: float
    fp_per_10k: float
    queue_size_per_10k: float


@dataclass
class PairedDiffReport:
    """Paired bootstrap difference (model A minus model B) on the same test cohort."""

    name_a: str
    name_b: str
    delta_roc_auc: MetricCI
    roc_p_value: float
    delta_pr_auc: MetricCI
    pr_p_value: float
    delta_recall_at_5pct_fpr: MetricCI
    r5_p_value: float


def paired_bootstrap_comparison(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    name_a: str,
    name_b: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> PairedDiffReport:
    """Compute paired stratified bootstrap 95% CIs & two-sided p-values for (A - B)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    roc_diff_est = float(roc_auc_score(y_true, scores_a) - roc_auc_score(y_true, scores_b))
    pr_diff_est = float(
        average_precision_score(y_true, scores_a) - average_precision_score(y_true, scores_b)
    )
    r5_a, _, _ = _recall_at_fpr(y_true, scores_a, 0.05)
    r5_b, _, _ = _recall_at_fpr(y_true, scores_b, 0.05)
    r5_diff_est = float(r5_a - r5_b)

    d_roc = np.empty(n_boot, dtype=float)
    d_pr = np.empty(n_boot, dtype=float)
    d_r5 = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        p_s = rng.choice(pos_idx, size=n_pos, replace=True)
        n_s = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([n_s, p_s])
        yt = y_true[idx]
        sa = scores_a[idx]
        sb = scores_b[idx]
        d_roc[b] = float(roc_auc_score(yt, sa) - roc_auc_score(yt, sb))
        d_pr[b] = float(average_precision_score(yt, sa) - average_precision_score(yt, sb))
        ra, _, _ = _recall_at_fpr(yt, sa, 0.05)
        rb, _, _ = _recall_at_fpr(yt, sb, 0.05)
        d_r5[b] = float(ra - rb)

    def _two_sided_p(diffs: np.ndarray) -> float:
        p_neg = float(np.mean(diffs <= 0.0))
        p_pos = float(np.mean(diffs >= 0.0))
        return min(1.0, 2.0 * min(p_neg, p_pos))

    return PairedDiffReport(
        name_a=name_a,
        name_b=name_b,
        delta_roc_auc=MetricCI(roc_diff_est, float(np.quantile(d_roc, 0.025)), float(np.quantile(d_roc, 0.975))),
        roc_p_value=_two_sided_p(d_roc),
        delta_pr_auc=MetricCI(pr_diff_est, float(np.quantile(d_pr, 0.025)), float(np.quantile(d_pr, 0.975))),
        pr_p_value=_two_sided_p(d_pr),
        delta_recall_at_5pct_fpr=MetricCI(r5_diff_est, float(np.quantile(d_r5, 0.025)), float(np.quantile(d_r5, 0.975))),
        r5_p_value=_two_sided_p(d_r5),
    )


@dataclass
class EvaluationReport:
    """Summary benchmark metrics across clean vs. boosted account cohorts."""

    detector_name: str
    n_clean: int
    n_positive: int
    roc_auc: float
    roc_auc_ci: MetricCI
    pr_auc: float
    pr_auc_ci: MetricCI
    recall_at_1pct_fpr: float
    recall_at_5pct_fpr: float
    threshold_at_5pct_fpr: float
    fpr_curve: list[OperatingPointMetrics]
    archetype_recall_at_5pct_fpr: dict[str, float]
    changepoint_mae_matches: float | None
    changepoint_within_5_rate: float | None
    scan_results: list[AccountScanResult]
    abstained_count: int = 0


def _recall_at_fpr(
    y_true: np.ndarray, y_score: np.ndarray, target_fpr: float
) -> tuple[float, float, float]:
    neg_scores = y_score[y_true == 0]
    q = max(0.0, min(1.0, 1.0 - target_fpr))
    threshold = float(np.quantile(neg_scores, q))
    actual_fpr = float(np.mean(neg_scores > threshold))
    pos_scores = y_score[y_true == 1]
    recall = float(np.mean(pos_scores > threshold)) if len(pos_scores) > 0 else 0.0
    return recall, threshold, actual_fpr


def _precision_at_prevalence(
    recall: float, fpr: float, prevalence: float = 0.01
) -> float:
    tp = prevalence * recall
    fp = (1.0 - prevalence) * fpr
    denom = tp + fp
    return float(tp / denom) if denom > 0.0 else 0.0


def _stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, MetricCI]:
    """Compute stratified bootstrap 95% CIs preserving class counts."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    roc_est = float(roc_auc_score(y_true, y_score))
    pr_est = float(average_precision_score(y_true, y_score))

    roc_boots = np.empty(n_boot, dtype=float)
    pr_boots = np.empty(n_boot, dtype=float)
    rec_boots = {f: np.empty(n_boot, dtype=float) for f in FPR_CURVE_POINTS}
    prec_boots = {f: np.empty(n_boot, dtype=float) for f in FPR_CURVE_POINTS}

    for b in range(n_boot):
        p_s = rng.choice(pos_idx, size=n_pos, replace=True)
        n_s = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([n_s, p_s])
        yt = y_true[idx]
        ys = y_score[idx]
        roc_boots[b] = float(roc_auc_score(yt, ys))
        pr_boots[b] = float(average_precision_score(yt, ys))
        for f in FPR_CURVE_POINTS:
            rec_b, _, fpr_b = _recall_at_fpr(yt, ys, f)
            # Use max(fpr_b, f) to avoid zero-variance collapse on small discrete sets
            eff_fpr = fpr_b if fpr_b > 0.0 else f
            rec_boots[f][b] = rec_b
            prec_boots[f][b] = _precision_at_prevalence(rec_b, eff_fpr, prevalence=0.01)

    out: dict[str, MetricCI] = {
        "roc_auc": MetricCI(
            estimate=roc_est,
            ci_low=float(np.quantile(roc_boots, 0.025)),
            ci_high=float(np.quantile(roc_boots, 0.975)),
        ),
        "pr_auc": MetricCI(
            estimate=pr_est,
            ci_low=float(np.quantile(pr_boots, 0.025)),
            ci_high=float(np.quantile(pr_boots, 0.975)),
        ),
    }

    for f in FPR_CURVE_POINTS:
        rec_est, _, actual_fpr = _recall_at_fpr(y_true, y_score, f)
        eff_fpr = actual_fpr if actual_fpr > 0.0 else f
        prec_est = _precision_at_prevalence(rec_est, eff_fpr, prevalence=0.01)
        out[f"rec_{f}"] = MetricCI(
            estimate=rec_est,
            ci_low=float(np.quantile(rec_boots[f], 0.025)),
            ci_high=float(np.quantile(rec_boots[f], 0.975)),
        )
        out[f"prec_{f}"] = MetricCI(
            estimate=prec_est,
            ci_low=float(np.quantile(prec_boots[f], 0.025)),
            ci_high=float(np.quantile(prec_boots[f], 0.975)),
        )

    return out


def evaluate_detector(
    detector: TrajectoryDetector,
    accounts: list[AccountTrajectory],
    detector_name: str = "Detector",
    precomputed_by_id: dict[str, tuple[list[int], list[dict[str, float]], np.ndarray]]
    | None = None,
    n_boot: int = 1000,
) -> EvaluationReport:
    """Evaluate detector with stratified 95% CIs, FPR curve, and 1:100 queue sizing."""
    scans: list[AccountScanResult] = []
    y_true_list: list[int] = []
    y_score_list: list[float] = []
    archetypes: list[BoostArchetype] = []
    true_cps: list[int | None] = []

    for acct in accounts:
        if acct.eval_label is None:
            raise ValueError(f"Evaluation account {acct.account_id} is missing eval_label.")
        cached = precomputed_by_id.get(acct.account_id) if precomputed_by_id else None
        scan = detector.scan_account(acct, precomputed=cached)
        scans.append(scan)
        if scan.abstained:
            continue
        is_pos = 0 if acct.eval_label.archetype == BoostArchetype.CLEAN else 1
        y_true_list.append(is_pos)
        y_score_list.append(scan.risk_score)
        archetypes.append(acct.eval_label.archetype)
        true_cps.append(acct.eval_label.changepoint_idx)

    abstained_count = sum(1 for s in scans if s.abstained)
    y_true = np.array(y_true_list, dtype=np.int64)
    y_score = np.array(y_score_list, dtype=float)

    cis = _stratified_bootstrap_ci(y_true, y_score, n_boot=n_boot, seed=42)
    roc = cis["roc_auc"].estimate
    pr = cis["pr_auc"].estimate

    curve: list[OperatingPointMetrics] = []
    thr5 = 0.5
    r1 = 0.0
    r5 = 0.0
    for f in FPR_CURVE_POINTS:
        rec, thr, actual_fpr = _recall_at_fpr(y_true, y_score, f)
        eff_fpr = actual_fpr if actual_fpr > 0.0 else f
        tp_10k = 100.0 * rec
        fp_10k = 9900.0 * eff_fpr
        curve.append(
            OperatingPointMetrics(
                fpr_target=f,
                threshold=thr,
                recall=cis[f"rec_{f}"],
                precision_at_1pct_prev=cis[f"prec_{f}"],
                tp_per_10k=tp_10k,
                fp_per_10k=fp_10k,
                queue_size_per_10k=tp_10k + fp_10k,
            )
        )
        if abs(f - 0.01) < 1e-6:
            r1 = rec
        if abs(f - 0.05) < 1e-6:
            r5 = rec
            thr5 = thr

    arch_recall: dict[str, float] = {}
    for arch in (
        BoostArchetype.ACCOUNT_SWAP,
        BoostArchetype.TOGGLING,
        BoostArchetype.DERANK_BOOST,
        BoostArchetype.STEALTH_BOOST,
    ):
        mask = np.array([a == arch for a in archetypes])
        if np.any(mask):
            arch_recall[arch.value] = float(np.mean(y_score[mask] > thr5))

    non_abstained_scans = [s for s in scans if not s.abstained]
    cp_errors: list[int] = []
    for scan, is_pos, true_cp in zip(non_abstained_scans, y_true_list, true_cps):
        if is_pos == 1 and true_cp is not None and scan.risk_score > thr5:
            cp_errors.append(abs(scan.predicted_changepoint_idx - true_cp))

    cp_mae = float(np.mean(cp_errors)) if cp_errors else None
    cp_within_5 = (
        float(np.mean([e <= 5 for e in cp_errors])) if cp_errors else None
    )

    return EvaluationReport(
        detector_name=detector_name,
        n_clean=int(np.sum(y_true == 0)),
        n_positive=int(np.sum(y_true == 1)),
        roc_auc=roc,
        roc_auc_ci=cis["roc_auc"],
        pr_auc=pr,
        pr_auc_ci=cis["pr_auc"],
        recall_at_1pct_fpr=r1,
        recall_at_5pct_fpr=r5,
        threshold_at_5pct_fpr=thr5,
        fpr_curve=curve,
        archetype_recall_at_5pct_fpr=arch_recall,
        changepoint_mae_matches=cp_mae,
        changepoint_within_5_rate=cp_within_5,
        scan_results=scans,
        abstained_count=abstained_count,
    )
