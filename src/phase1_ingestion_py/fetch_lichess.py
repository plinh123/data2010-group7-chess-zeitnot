import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
import requests

from src.phase1_ingestion_py import PROJECT_ROOT, load_config


def get_headers(accept: str = "application/x-ndjson") -> dict:
    headers = {"Accept": accept}
    token = os.getenv("LICHESS_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def to_epoch_ms(date_str: str, end_of_day: bool = False) -> int:
    """Convert 'YYYY-MM-DD' to UTC Unix timestamp in milliseconds for Lichess API."""
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59, microsecond=999000)
    return int(dt.timestamp() * 1000)


def load_player_list(csv_path: Path) -> list[str]:
    """Load stratified Lichess usernames from CSV (column: player_id)."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run seed_players.py first to generate it."
        )
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row["player_id"].strip() for row in reader if row.get("player_id")]


def fetch_player_profiles(base_url: str, players: list[str], out_path: Path) -> None:
    """Fetch player baseline ratings & rating deviations in batches of 300."""
    profiles = []
    for i in range(0, len(players), 300):
        batch = players[i : i + 300]
        r = requests.post(
            f"{base_url}/users",
            data=",".join(batch),
            headers=get_headers(accept="application/json"),
            timeout=30,
        )
        if r.status_code == 200:
            profiles.extend(r.json())
        time.sleep(0.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)
    print(f"Saved {len(profiles)} player profiles to {out_path}")


def main() -> None:
    cfg = load_config()
    api_cfg = cfg["lichess_api"]
    base_url = api_cfg["base_url"]

    players_csv = PROJECT_ROOT / cfg["paths"]["seed_players_csv"]
    raw_ndjson = PROJECT_ROOT / cfg["paths"]["raw_ndjson"]
    profiles_json = PROJECT_ROOT / cfg["paths"]["interim_dir"] / "players_profiles.json"

    players = load_player_list(players_csv)[: api_cfg.get("target_players", 360)]
    since_ms = to_epoch_ms(api_cfg["since_date"], end_of_day=False)
    until_ms = to_epoch_ms(api_cfg["until_date"], end_of_day=True)

    print(
        f"Fetching Oct 2026 games ({api_cfg['since_date']} to {api_cfg['until_date']}) "
        f"for {len(players)} players..."
    )

    # 1. Fetch player profiles
    fetch_player_profiles(base_url, players, profiles_json)

    # 2. Stream October 2026 games per player
    raw_ndjson.parent.mkdir(parents=True, exist_ok=True)
    seen_game_ids = set()
    total_games = 0

    with open(raw_ndjson, "w", encoding="utf-8") as out_f:
        for idx, player in enumerate(players, start=1):
            params = {
                "since": since_ms,
                "until": until_ms,
                "max": api_cfg.get("games_per_player", 65),
                "rated": "true",
                "analysed": "true",
                "perfType": api_cfg.get("perf_types", "blitz,rapid"),
                "evals": str(api_cfg.get("evals", True)).lower(),
                "clocks": str(api_cfg.get("clocks", True)).lower(),
                "pgnInJson": str(api_cfg.get("pgn_in_json", True)).lower(),
            }

            url = f"{base_url}/games/user/{player}"
            r = requests.get(
                url,
                params=params,
                headers=get_headers(accept="application/x-ndjson"),
                stream=True,
                timeout=60,
            )

            if r.status_code == 429:
                print(f"[{idx}/{len(players)}] 429 Rate Limit on {player}. Sleeping 60s...")
                time.sleep(60)
                r = requests.get(
                    url,
                    params=params,
                    headers=get_headers(accept="application/x-ndjson"),
                    stream=True,
                    timeout=60,
                )

            if r.status_code != 200:
                print(f"[{idx}/{len(players)}] {player}: HTTP {r.status_code} (skipped)")
                continue

            player_added = 0
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                game = json.loads(line)
                gid = game.get("id")
                if gid and gid not in seen_game_ids:
                    seen_game_ids.add(gid)
                    out_f.write(line + "\n")
                    player_added += 1
                    total_games += 1

            print(f"[{idx}/{len(players)}] {player}: +{player_added} games (total={total_games})")
            time.sleep(api_cfg.get("request_delay_sec", 0.5))

    print(f"Ingestion complete: {total_games} unique Oct 2026 games written to {raw_ndjson}")


if __name__ == "__main__":
    main()