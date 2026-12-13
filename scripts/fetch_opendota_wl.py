"""Fetch external lifetime W/L game counts for OpenDota accounts (non-leaking smurf proxy)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from boost_detection.loader import load_trajectories_from_jsonl
from boost_detection.opendota import OpenDotaCollector


def main() -> None:
    accts = load_trajectories_from_jsonl(ROOT / "data" / "real" / "opendota_ranked.jsonl")
    out_path = ROOT / "data" / "real" / "opendota_lifetime_wl.json"
    cached: dict[str, dict[str, int]] = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    )
    print(f"Cached lifetime W/L records: {len(cached)} / {len(accts)}")

    collector = OpenDotaCollector(min_interval_sec=1.12)
    try:
        for idx, acct in enumerate(accts, start=1):
            if acct.account_id in cached:
                continue
            num_id = int(acct.account_id.removeprefix("od_"))
            try:
                wl = collector.fetch_player_lifetime_wl(num_id)
                cached[acct.account_id] = wl
                if idx % 15 == 0:
                    out_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
                    print(f"   Fetched {len(cached)}/{len(accts)} W/L records...")
            except Exception as exc:
                print(f"   [warn] skip {acct.account_id}: {exc}")
        out_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
        print(f"Done. Saved {len(cached)} lifetime W/L records -> {out_path}")
    finally:
        collector.close()


if __name__ == "__main__":
    main()
