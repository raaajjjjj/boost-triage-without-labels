"""Adapters for loading real match trajectories (Valorant MatchDto JSON / CSV)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from boost_detection.schema import AccountLabel, AccountTrajectory, MatchRecord


def load_trajectories_from_jsonl(
    path: str | Path,
    labels_path: str | Path | None = None,
) -> list[AccountTrajectory]:
    """Load account trajectories from an NDJSON/JSONL file of MatchRecord rows."""
    by_account: dict[str, list[MatchRecord]] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            record = MatchRecord.model_validate(json.loads(line))
            by_account.setdefault(record.account_id, []).append(record)

    labels_map: dict[str, AccountLabel] = {}
    if labels_path is not None and Path(labels_path).exists():
        raw_labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        labels_map = {k: AccountLabel.model_validate(v) for k, v in raw_labels.items()}

    return [
        AccountTrajectory(
            account_id=acct,
            matches=sorted(recs, key=lambda m: m.timestamp),
            eval_label=labels_map.get(acct),
        )
        for acct, recs in sorted(by_account.items())
    ]


def save_frozen_cohort(
    trajectories: Iterable[AccountTrajectory],
    jsonl_path: str | Path,
    labels_path: str | Path,
) -> None:
    """Freeze a deterministic evaluation cohort (matches + eval labels) on disk."""
    traj_list = list(trajectories)
    save_trajectories_to_jsonl(traj_list, jsonl_path)
    lbls = {
        t.account_id: t.eval_label.model_dump()
        for t in traj_list
        if t.eval_label is not None
    }
    out_lbl = Path(labels_path)
    out_lbl.parent.mkdir(parents=True, exist_ok=True)
    out_lbl.write_text(json.dumps(lbls, indent=2), encoding="utf-8")


def save_trajectories_to_jsonl(
    trajectories: Iterable[AccountTrajectory], path: str | Path
) -> None:
    """Persist account trajectories as newline-delimited JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for traj in trajectories:
            for match in traj.sorted_matches():
                fh.write(match.model_dump_json() + "\n")


def trajectories_to_dataframe(trajectories: Iterable[AccountTrajectory]) -> pd.DataFrame:
    """Flatten trajectories into a sorted pandas DataFrame for quick inspection."""
    rows = []
    for traj in trajectories:
        for m in traj.sorted_matches():
            d = m.model_dump()
            d["kd"] = m.kd
            d["hour_of_day"] = m.hour_of_day
            rows.append(d)
    return pd.DataFrame(rows)
