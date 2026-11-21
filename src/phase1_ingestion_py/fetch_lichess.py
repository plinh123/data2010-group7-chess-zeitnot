import csv
import json
import os
import time
from pathlib import Path
import requests

from src.phase1_ingestion_py import PROJECT_ROOT, load_config


def get_headers() -> dict:
    headers = {"Accept": "application/x-ndjson"}
    token = os.getenv("LICHESS_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def load_player_list(csv_path: Path) -> list[str]:
    """Load stratified Lichess usernames from CSV (column: player_id)."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Create a CSV with a 'player_id' column "
            "containing ~300-400 stratified Lichess usernames."
        )
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row["player_id"].strip() for row in reader if row.get("player_id")]


def fetch_player_profile(username: str, base_url: str, headers: dict) -> dict:
    """Fetch baseline Blitz/Rapid rating and rating deviation for Players table."""
    url = f"{base_url}/user/{username}"
    resp = requests.get(url, headers={"Authorization": headers.get("Authorization", "")}, timeout=15)
    if resp.status_code != 200:
        return {"player_id": username, "baseline_rating": 1500, "rating_deviation": None}

    data = resp.json()
    perfs = data.get("perfs", {})
    # Prefer blitz rating, fallback to rapid
    perf = perfs.get("blitz") or perfs.get("rapid") or {}
    return {
        "player_id": username.lower(),
        "baseline_rating": int(perf.get("rating", 1500)),
        "rating_deviation": perf.get("rd"),
    }


def fetch_games_for_user(
    username: str,
    base_url: str,
    headers: dict,
    max_games: int,
    perf_types: str,
) -> list[dict]:
    """Stream evaluated games with clocks for a single user."""
    url = f"{base_url}/games/user/{username}"
    params = {
        "max": max_games,
        "rated": "true",
        "perfType": perf_types,
        "evals": "true",
        "clocks": "true",
        "opening": "true",
        "pgnInJson": "true",
        "analysed": "true",  # Only return games that already have Stockfish evals
    }

    for attempt in range(4):
        resp = requests.get(url, headers=headers, params=params, stream=True, timeout=60)
        if resp.status_code == 200:
            games = []
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                game_obj = json.loads(line)
                # Keep only games containing both clocks and PGN eval annotations
                if "clocks" in game_obj and "pgn" in game_obj and "[%eval" in game_obj["pgn"]:
                    game_obj["_focal_player_id"] = username.lower()
                    games.append(game_obj)
            return games

        if resp.status_code == 429:
            wait = int(resp.headers.get("Retry-After", 60))
            print(f"[429 Rate Limit] Sleeping {wait}s before retrying {username}...")
            time.sleep(wait)
        else:
            print(f"[HTTP {resp.status_code}] Skipping {username} (attempt {attempt + 1})")
            time.sleep(2 ** attempt)

    return []


def main() -> None:
    cfg = load_config()
    api_cfg = cfg["lichess_api"]
    raw_ndjson_path = PROJECT_ROOT / cfg["paths"]["raw_ndjson"]
    players_csv = PROJECT_ROOT / cfg["paths"]["seed_players_csv"]
    profiles_out = PROJECT_ROOT / cfg["paths"]["interim_dir"] / "players_profiles.json"

    raw_ndjson_path.parent.mkdir(parents=True, exist_ok=True)
    profiles_out.parent.mkdir(parents=True, exist_ok=True)

    usernames = load_player_list(players_csv)[: api_cfg["target_players"]]
    headers = get_headers()

    total_games = 0
    profiles = []

    with open(raw_ndjson_path, "w", encoding="utf-8") as out_f:
        for idx, username in enumerate(usernames, start=1):
            profile = fetch_player_profile(username, api_cfg["base_url"], headers)
            profiles.append(profile)

            games = fetch_games_for_user(
                username=username,
                base_url=api_cfg["base_url"],
                headers=headers,
                max_games=api_cfg["games_per_player"],
                perf_types=api_cfg["perf_types"],
            )

            for g in games:
                out_f.write(json.dumps(g) + "\n")

            total_games += len(games)
            print(f"[{idx}/{len(usernames)}] {username}: +{len(games)} games (total={total_games})")
            time.sleep(api_cfg["request_delay_sec"])

    with open(profiles_out, "w", encoding="utf-8") as pf:
        json.dump(profiles, pf, indent=2)

    print(f"Ingestion complete: {total_games} games written to {raw_ndjson_path}")


if __name__ == "__main__":
    main()