import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
import requests
from dotenv import load_dotenv

from src.phase1_ingestion_py import PROJECT_ROOT, load_config

load_dotenv(PROJECT_ROOT / ".env")


def get_headers(accept: str = "application/x-ndjson") -> dict:
    headers = {"Accept": accept}
    token = os.getenv("LICHESS_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def to_epoch_ms(date_val: str, end_of_day: bool = False) -> int:
    """Convert 'YYYY-MM-DD' to UTC Unix timestamp in milliseconds for Lichess API."""
    dt = datetime.strptime(str(date_val), "%Y-%m-%d").replace(tzinfo=timezone.utc)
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


def load_existing_game_ids(ndjson_path: Path) -> set[str]:
    """Load game IDs already saved on disk so resuming never duplicates games."""
    seen = set()
    if not ndjson_path.exists():
        return seen
    with open(ndjson_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                gid = json.loads(line).get("id")
                if gid:
                    seen.add(gid)
            except json.JSONDecodeError:
                continue
    return seen


def fetch_player_profiles(base_url: str, players: list[str], out_path: Path) -> None:
    """Fetch player baseline ratings & rating deviations in batches of 300."""
    profiles = []
    for i in range(0, len(players), 300):
        batch = players[i : i + 300]
        try:
            r = requests.post(
                f"{base_url}/users",
                data=",".join(batch),
                headers=get_headers(accept="application/json"),
                timeout=30,
            )
            if r.status_code == 200:
                profiles.extend(r.json())
        except requests.RequestException as e:
            print(f"[Profile fetch warning] {e}")
        time.sleep(0.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)
    print(f"Saved {len(profiles)} player profiles to {out_path}")


def safe_stream_games(
    session: requests.Session,
    url: str,
    params: dict,
    label: str,
    retries: int = 5,
) -> requests.Response | None:
    """Stream games with automatic retry on 429 rate limits and network drops."""
    for attempt in range(1, retries + 1):
        try:
            r = session.get(
                url,
                params=params,
                headers=get_headers(accept="application/x-ndjson"),
                stream=True,
                timeout=60,
            )
            if r.status_code == 429:
                session.close()
                wait = 65 * attempt
                print(f"{label} [429 Rate Limit ({attempt}/{retries})] Sleeping {wait}s...")
                time.sleep(wait)
                continue
            return r
        except Exception as e:
            session.close()
            wait = 5 * attempt
            print(f"{label} [Network error ({attempt}/{retries})] {e} -> retrying in {wait}s...")
            time.sleep(wait)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch stratified Lichess games.")
    parser.add_argument(
        "--start",
        type=int,
        default=1,
        help="1-based player index to start/resume from (default: 1).",
    )
    args = parser.parse_args()
    start_idx = max(1, args.start)

    cfg = load_config()
    api_cfg = cfg["lichess_api"]
    base_url = api_cfg["base_url"]

    players_csv = PROJECT_ROOT / cfg["paths"]["seed_players_csv"]
    raw_ndjson = PROJECT_ROOT / cfg["paths"]["raw_ndjson"]
    profiles_json = PROJECT_ROOT / cfg["paths"]["interim_dir"] / "players_profiles.json"

    players = load_player_list(players_csv)[: api_cfg.get("target_players", 360)]
    since_date = api_cfg.get("since_date", "2026-10-01")
    until_date = api_cfg.get("until_date", "2026-10-31")
    since_ms = to_epoch_ms(since_date, end_of_day=False)
    until_ms = to_epoch_ms(until_date, end_of_day=True)

    token_status = "with API token" if os.getenv("LICHESS_API_TOKEN", "").strip() else "WITHOUT API token"
    print(
        f"Fetching Oct 2026 games ({since_date} to {until_date}) "
        f"from player {start_idx}/{len(players)} ({token_status})..."
    )

    # 1. Fetch player profiles (skip if resuming and file already exists)
    if start_idx == 1 or not profiles_json.exists():
        fetch_player_profiles(base_url, players, profiles_json)
    else:
        print(f"Resuming: keeping existing {profiles_json}")

    # 2. Resume or start fresh
    raw_ndjson.parent.mkdir(parents=True, exist_ok=True)
    if start_idx > 1 and raw_ndjson.exists():
        seen_game_ids = load_existing_game_ids(raw_ndjson)
        file_mode = "a"
        print(f"Resuming: loaded {len(seen_game_ids)} existing games from {raw_ndjson}")
    else:
        seen_game_ids = set()
        file_mode = "w"

    total_games = len(seen_game_ids)
    session = requests.Session()

    with open(raw_ndjson, file_mode, encoding="utf-8") as out_f:
        for idx, player in enumerate(players[start_idx - 1 :], start=start_idx):
            label = f"[{idx}/{len(players)}] {player}:"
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
            r = safe_stream_games(session, url, params, label)

            if r is None:
                print(f"{label} failed after retries (skipped)")
                continue
            if r.status_code != 200:
                print(f"{label} HTTP {r.status_code} (skipped)")
                continue

            player_added = 0
            try:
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
            except Exception as e:
                session.close()
                print(f"{label} stream interrupted ({type(e).__name__}: {e}); kept {player_added} games")

            out_f.flush()
            print(f"{label} +{player_added} games (total={total_games})")
            time.sleep(api_cfg.get("request_delay_sec", 0.5))

    print(f"Ingestion complete: {total_games} unique Oct 2026 games written to {raw_ndjson}")


if __name__ == "__main__":
    main()