"""Human-readable investigation dossiers for flagged account trajectories."""

from __future__ import annotations

import json
from pathlib import Path

from boost_detection.model import AccountScanResult


def _risk_tier(score: float, threshold_5pct: float) -> str:
    if score >= max(0.92, threshold_5pct + 0.08):
        return "CRITICAL"
    if score >= threshold_5pct:
        return "HIGH"
    if score >= threshold_5pct * 0.75:
        return "MEDIUM"
    return "LOW"


def _build_evidence_bullets(scan: AccountScanResult) -> list[str]:
    if scan.abstained:
        return [f"Abstained from solo-swap scoring: {scan.abstain_reason}."]
    f = scan.peak_features
    bullets: list[str] = []

    if f["role_adj_acs_delta_z"] >= 0.8 or f["role_adj_kd_delta_z"] >= 0.7:
        bullets.append(
            f"Performance jump: role-adjusted ACS {f['role_adj_acs_delta_z']:+.2f} SD, "
            f"role-adjusted K/D {f['role_adj_kd_delta_z']:+.2f} SD, "
            f"HS% {f['hs_delta_z']:+.2f} SD vs. account's prior baseline."
        )
    if f["acs_std_ratio"] >= 1.30 or f["acs_bimodality"] >= 0.55:
        bullets.append(
            f"Bimodal / toggling variance: ACS std ratio {f['acs_std_ratio']:.2f}x, "
            f"Sarle bimodality index {f['acs_bimodality']:.2f}."
        )
    if f["hour_circular_shift_hrs"] >= 1.5 or f["hour_js_div"] >= 0.25:
        bullets.append(
            f"Play-schedule shift: {f['hour_circular_shift_hrs']:.1f}h circular mean shift "
            f"(hour JS-divergence {f['hour_js_div']:.2f})."
        )
    if f["agent_js_div"] >= 0.28 or f["unseen_agent_rate"] >= 0.25:
        bullets.append(
            f"Repertoire shift: agent JS-divergence {f['agent_js_div']:.2f}, "
            f"role JS-divergence {f['role_js_div']:.2f}, "
            f"{f['unseen_agent_rate'] * 100:.0f}% matches on previously unplayed agents."
        )
    if f["cusum_win_surprise"] >= 1.2 or f["win_rate_surprise_delta"] >= 0.15:
        bullets.append(
            f"Outcome surprise: win-rate residual {f['win_rate_surprise_delta'] * 100:+.1f}% "
            f"(CUSUM excursion {f['cusum_win_surprise']:.2f}, "
            f"rank velocity delta {f['rank_velocity_delta']:+.2f} tiers/match)."
        )
    if f["derank_surge_interaction"] >= 0.25 or f["short_loss_rate_a"] >= 0.25:
        bullets.append(
            f"Pre-surge derank pattern: prior short-loss rate {f['short_loss_rate_a'] * 100:.0f}%, "
            f"surrender rate {f['surrender_rate_a'] * 100:.0f}%."
        )

    if not bullets:
        bullets.append("Mild composite divergence across trajectory dimensions.")
    return bullets


def build_dossier_dict(scan: AccountScanResult, threshold_5pct: float) -> dict:
    """Return structured JSON-serializable investigation dossier."""
    return {
        "account_id": scan.account_id,
        "risk_score": round(scan.risk_score, 4),
        "risk_tier": "ABSTAINED" if scan.abstained else _risk_tier(scan.risk_score, threshold_5pct),
        "abstained": scan.abstained,
        "abstain_reason": scan.abstain_reason,
        "confidence": round(scan.confidence, 3),
        "n_solo_matches": scan.n_solo_matches,
        "predicted_changepoint_match_idx": scan.predicted_changepoint_idx,
        "changepoint_timestamp": scan.changepoint_timestamp,
        "pillar_subscores": {k: round(v, 3) for k, v in scan.group_scores.items()},
        "evidence": _build_evidence_bullets(scan),
    }


def render_dossier_markdown(dossier: dict) -> str:
    """Format a single account dossier into readable Markdown."""
    lines = [
        f"### Account `{dossier['account_id']}` — **{dossier['risk_tier']}** (Risk Score: `{dossier['risk_score']:.3f}`)",
        f"- **Estimated Changepoint:** Match `#{dossier['predicted_changepoint_match_idx']}` (`{dossier['changepoint_timestamp']}`)",
        "- **Pillar Sub-Scores:** "
        + ", ".join(f"{k}=`{v:.2f}`" for k, v in dossier["pillar_subscores"].items()),
        "- **Key Behavioral Evidence:**",
    ]
    for item in dossier["evidence"]:
        lines.append(f"  - {item}")
    return "\n".join(lines)


def write_dossier_report(
    scans: list[AccountScanResult],
    threshold_5pct: float,
    output_dir: str | Path,
    top_k: int = 8,
) -> tuple[Path, Path]:
    """Write top-k flagged account dossiers to JSON and Markdown files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ranked = sorted(scans, key=lambda s: s.risk_score, reverse=True)[:top_k]
    dossiers = [build_dossier_dict(s, threshold_5pct) for s in ranked]

    json_path = out / "top_flagged_dossiers.json"
    md_path = out / "top_flagged_dossiers.md"

    json_path.write_text(json.dumps(dossiers, indent=2), encoding="utf-8")
    md_body = "# Pillar 1 Investigation Dossiers (Top Flagged Accounts)\n\n" + "\n\n".join(
        render_dossier_markdown(d) for d in dossiers
    )
    md_path.write_text(md_body, encoding="utf-8")
    return json_path, md_path
