import csv
import json
import os
import time
from datetime import datetime, timezone
import requests

from src.phase1_ingestion_py import PROJECT_ROOT, load_config

from dotenv import load_dotenv
load_dotenv()

# Stratified Lichess brackets from 1300 Elo upward -> 360 players total
TIER_QUOTAS = {
    "1300-1599": 90,
    "1600-1899": 90,
    "1900-2199": 90,
    "2200+": 90,
}


def get_tier(rating: int) -> str | None:
    if rating < 1300:
        return None
    if rating < 1600:
        return "1300-1599"
    if rating < 1900:
        return "1600-1899"
    if rating < 2200:
        return "1900-2199"
    return "2200+"


def to_epoch_ms(date_str: str, end_of_day: bool = False) -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    if end_of_day:
        dt = dt.replace(hour=23, minute=59, second=59, microsecond=999000)
    return int(dt.timestamp() * 1000)


def get_headers(ndjson: bool = False) -> dict:
    headers = {}
    if ndjson:
        headers["Accept"] = "application/x-ndjson"
    token = os.getenv("LICHESS_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def safe_get(
    session: requests.Session,
    url: str,
    params: dict | None = None,
    ndjson: bool = False,
    timeout: int = 30,
    retries: int = 5,
) -> requests.Response | None:
    """GET with automatic retry on DNS/network drops and 429 rate limits."""
    for attempt in range(1, retries + 1):
        try:
            r = session.get(
                url,
                params=params,
                headers=get_headers(ndjson=ndjson),
                timeout=timeout,
            )
            if r.status_code == 429:
                print("[429 Rate Limit] Sleeping 60s...")
                time.sleep(60)
                continue
            return r
        except requests.RequestException as e:
            wait = 5 * attempt
            print(f"[Network/DNS error ({attempt}/{retries})] {e} -> retrying in {wait}s...")
            time.sleep(wait)
    return None


def all_full(buckets: dict) -> bool:
    return all(len(buckets[t]) >= TIER_QUOTAS[t] for t in TIER_QUOTAS)


def try_add_player(user: str, rating: int, buckets: dict, seen_users: set) -> bool:
    uid = user.lower()
    if uid in seen_users:
        return False
    tier = get_tier(rating)
    if tier is None:
        return False
    if len(buckets[tier]) < TIER_QUOTAS[tier]:
        buckets[tier].append((user, tier, rating))
        seen_users.add(uid)
        return True
    return False


def snowball_from_opponents(
    session: requests.Session,
    base_url: str,
    buckets: dict,
    seen_users: set,
    since_ms: int,
    until_ms: int,
    perf_types: str,
) -> None:
    """Fill under-quota brackets by harvesting matched Oct 2026 opponents."""
    scanned_seeds = set()
    tier_order = list(TIER_QUOTAS.keys())

    while not all_full(buckets):
        missing_tiers = [t for t in tier_order if len(buckets[t]) < TIER_QUOTAS[t]]
        target_tier = missing_tiers[0]

        seed_user = None
        for candidate_tier in [target_tier] + tier_order:
            for user, _, _ in buckets[candidate_tier]:
                if user.lower() not in scanned_seeds:
                    seed_user = user
                    break
            if seed_user:
                break

        if not seed_user:
            break

        scanned_seeds.add(seed_user.lower())
        r = safe_get(
            session,
            f"{base_url}/games/user/{seed_user}",
            params={
                "since": since_ms,
                "until": until_ms,
                "max": 40,
                "rated": "true",
                "perfType": perf_types,
                "moves": "false",
            },
            ndjson=True,
            timeout=30,
        )
        if r is None or r.status_code != 200:
            continue

        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            game = json.loads(line)
            for color in ("white", "black"):
                p = game.get("players", {}).get(color, {})
                u = p.get("user", {}).get("name") or p.get("user", {}).get("id")
                rating = p.get("rating")
                if u and rating is not None:
                    try_add_player(u, int(rating), buckets, seen_users)

        counts = {t: len(v) for t, v in buckets.items()}
        print(f"Snowballed via {seed_user} -> tier counts: {counts}")
        time.sleep(0.5)


def main() -> None:
    cfg = load_config()
    api_cfg = cfg["lichess_api"]
    base_url = api_cfg["base_url"]
    perf_types = api_cfg.get("perf_types", "blitz,rapid")
    since_date = api_cfg.get("since_date", "2026-10-01")
    until_date = api_cfg.get("until_date", "2026-10-31")
    since_ms = to_epoch_ms(since_date, end_of_day=False)
    until_ms = to_epoch_ms(until_date, end_of_day=True)

    out_csv = PROJECT_ROOT / cfg["paths"]["seed_players_csv"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"Seeding 360 players (1300+ Elo, snowball window: {since_date} to {until_date})...")

    session = requests.Session()

    # Pass 1: Seed from live ('started') and 'finished' Blitz/Rapid arenas
    resp = safe_get(session, f"{base_url}/tournament", timeout=20)
    if resp is None or resp.status_code != 200:
        raise RuntimeError("Could not reach Lichess /api/tournament. Check your internet connection.")

    data = resp.json()
    tournaments = data.get("started", []) + data.get("finished", [])
    allowed_perfs = {p.strip() for p in perf_types.split(",")}
    blitz_rapid = [
        t for t in tournaments
        if t.get("perf", {}).get("key") in allowed_perfs
    ]
    blitz_rapid.sort(key=lambda t: 1 if t.get("maxRating") else 0)

    buckets = {tier: [] for tier in TIER_QUOTAS}
    seen_users = set()

    for t in blitz_rapid:
        if all_full(buckets):
            break

        tid = t["id"]
        r = safe_get(
            session,
            f"{base_url}/tournament/{tid}/results",
            params={"nb": 5000},
            ndjson=True,
            timeout=45,
        )
        if r is None or r.status_code != 200:
            continue

        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            entry = json.loads(line)
            user = entry.get("username")
            rating = entry.get("rating")
            if user and rating is not None:
                try_add_player(user, int(rating), buckets, seen_users)

        counts = {tier: len(v) for tier, v in buckets.items()}
        print(f"Scanned {t.get('fullName', tid)} -> tier counts: {counts}")
        time.sleep(0.5)

    # Pass 2: Top off any remaining brackets via October 2026 opponents
    if not all_full(buckets):
        print("Arenas exhausted; snowballing matched Oct 2026 opponents...")
        snowball_from_opponents(session, base_url, buckets, seen_users, since_ms, until_ms, perf_types)

    # Write final stratified CSV
    rows = [row for tier_rows in buckets.values() for row in tier_rows]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["player_id", "rating_tier", "seed_rating"])
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} stratified players to {out_csv}")
    for tier, tier_rows in buckets.items():
        print(f"  {tier:>10}: {len(tier_rows)} players")


if __name__ == "__main__":
    main()