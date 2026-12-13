"""Fetch real 5v5 ranked player trajectories from the OpenDota public API."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.loader import load_trajectories_from_jsonl, save_trajectories_to_jsonl
from boost_detection.opendota import OpenDotaCollector


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real 5v5 trajectories from OpenDota.")
    parser.add_argument("--target-accounts", type=int, default=80, help="Usable accounts to collect.")
    parser.add_argument("--min-matches", type=int, default=55, help="Min ranked matches per account.")
    parser.add_argument("--limit", type=int, default=90, help="Recent matches requested per player.")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "real" / "opendota_ranked.jsonl",
        help="Output JSONL path.",
    )
    args = parser.parse_args()

    existing = load_trajectories_from_jsonl(args.out) if args.out.exists() else []
    collected = list(existing)
    seen_ids = {t.account_id for t in collected}
    print(f"Existing cached accounts in {args.out}: {len(collected)}")

    if len(collected) >= args.target_accounts:
        print("Target account count already cached; nothing to fetch.")
        return

    collector = OpenDotaCollector(min_interval_sec=1.15)
    try:
        print("1. Fetching hero metadata from OpenDota (/heroes)...")
        heroes = collector.fetch_heroes()
        print(f"   Loaded {len(heroes)} heroes.")

        needed = args.target_accounts - len(collected)
        candidate_target = max(needed * 2 + 40, 100)
        print(f"2. Sampling up to {candidate_target} candidate public ranked accounts...")
        cand_ids = collector.sample_ranked_account_ids(
            target_accounts=candidate_target,
            max_match_lookups=max(45, candidate_target // 2),
            seed=42,
        )
        print(f"   Discovered {len(cand_ids)} unique public account IDs.")

        print(f"3. Fetching ranked match histories (need {needed} usable accounts >= {args.min_matches} matches)...")
        for idx, aid in enumerate(cand_ids, start=1):
            if len(collected) >= args.target_accounts:
                break
            acct_key = f"od_{aid}"
            if acct_key in seen_ids:
                continue
            try:
                traj = collector.fetch_player_trajectory(
                    aid,
                    heroes_by_id=heroes,
                    limit=args.limit,
                    min_matches=args.min_matches,
                )
            except Exception as exc:
                print(f"   [{idx}/{len(cand_ids)}] skip od_{aid}: {exc}")
                continue

            if traj is not None:
                collected.append(traj)
                seen_ids.add(acct_key)
                if len(collected) % 10 == 0 or len(collected) == args.target_accounts:
                    save_trajectories_to_jsonl(collected, args.out)
                    print(
                        f"   Saved {len(collected)}/{args.target_accounts} accounts "
                        f"(latest: {acct_key}, {len(traj.matches)} matches)"
                    )
            else:
                print(f"   [{idx}/{len(cand_ids)}] od_{aid}: too few complete ranked matches")

        save_trajectories_to_jsonl(collected, args.out)
        print(f"Done. Total real OpenDota accounts stored: {len(collected)} -> {args.out}")
    finally:
        collector.close()


if __name__ == "__main__":
    main()
