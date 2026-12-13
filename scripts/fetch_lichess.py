"""Fetch real Lichess clean and tosViolation trajectories for external ban validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.lichess import LichessCollector
from boost_detection.loader import load_trajectories_from_jsonl, save_trajectories_to_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Lichess clean & tosViolation trajectories.")
    parser.add_argument("--target-tos", type=int, default=25)
    parser.add_argument("--target-clean", type=int, default=100)
    parser.add_argument("--reset", action="store_true", help="Ignore existing cache and fetch clean telemetry.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "real")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "lichess_labeled.jsonl"
    labels_path = args.out_dir / "lichess_labels.json"

    trajs = [] if args.reset or not jsonl_path.exists() else load_trajectories_from_jsonl(jsonl_path)
    labels: dict[str, bool] = (
        {}
        if args.reset or not labels_path.exists()
        else json.loads(labels_path.read_text(encoding="utf-8"))
    )
    seen_ids = {t.account_id for t in trajs}
    tos_count = sum(1 for t in trajs if labels.get(t.account_id, False))
    clean_count = sum(1 for t in trajs if not labels.get(t.account_id, False))
    print(f"Cached Lichess trajectories: {clean_count} clean, {tos_count} tosViolation")

    collector = LichessCollector(min_interval_sec=0.75)
    try:
        clean_names: list[str] = []
        tos_names: list[str] = []
        if clean_count < args.target_clean or tos_count < args.target_tos:
            print("1. Discovering clean & tosViolation accounts from recent Lichess tournaments...")
            clean_names, tos_names = collector.discover_labeled_usernames(
                max_tournaments=25, per_tournament=150
            )
            print(f"   Found {len(clean_names)} clean candidates and {len(tos_names)} tosViolation candidates.")

        if len(tos_names) < args.target_tos and tos_count < args.target_tos:
            seed_names = clean_names[:55] or [t.account_id.removeprefix("li_") for t in trajs[:55]]
            print(f"2. Scanning past opponents of {len(seed_names)} active players for tosViolation bans...")
            opp_tos = collector.discover_tos_from_opponents(
                seed_names, target_tos=args.target_tos - tos_count, games_per_seed=150
            )
            tos_names = list(dict.fromkeys(tos_names + opp_tos))
            print(f"   Discovered {len(tos_names)} total tosViolation candidates.")

        for uname in tos_names:
            if tos_count >= args.target_tos:
                break
            if f"li_{uname.lower()}" in seen_ids:
                continue
            t = collector.fetch_user_trajectory(uname, is_tos_violation=True, max_games=90, min_games=50)
            if t is not None:
                trajs.append(t)
                labels[t.account_id] = True
                seen_ids.add(t.account_id)
                tos_count += 1
                if tos_count % 10 == 0:
                    print(f"   Fetched tosViolation: {tos_count}/{args.target_tos}")

        for uname in clean_names:
            if clean_count >= args.target_clean:
                break
            if f"li_{uname.lower()}" in seen_ids:
                continue
            t = collector.fetch_user_trajectory(uname, is_tos_violation=False, max_games=90, min_games=50)
            if t is not None:
                trajs.append(t)
                labels[t.account_id] = False
                seen_ids.add(t.account_id)
                clean_count += 1
                if clean_count % 15 == 0:
                    print(f"   Fetched clean: {clean_count}/{args.target_clean}")

        save_trajectories_to_jsonl(trajs, jsonl_path)
        labels_path.write_text(json.dumps(labels, indent=2), encoding="utf-8")
        print(f"Done. Saved {clean_count} clean + {tos_count} tosViolation trajectories -> {jsonl_path}")
    finally:
        collector.close()


if __name__ == "__main__":
    main()
