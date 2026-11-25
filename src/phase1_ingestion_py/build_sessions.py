from collections import defaultdict
from datetime import datetime


def get_time_of_day(dt_utc: datetime) -> str:
    """Bucket UTC start hour into macro time-of-day categories."""
    hour = dt_utc.hour
    if 6 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "afternoon"
    if 18 <= hour < 24:
        return "evening"
    return "night"


def build_sessions_and_enrich_games(
    games_meta: list[dict],
    focal_player_ids: set[str],
    gap_minutes: int = 30,
) -> tuple[list[dict], list[dict]]:
    """
    Group each focal player's chronological games into sessions (<= 30 min gap)
    and compute consecutive_game_count, prior_loss_streak, and time_of_day.
    """
    gap_ms_threshold = gap_minutes * 60 * 1000
    games_by_player: dict[str, list[dict]] = defaultdict(list)

    # Assign each unique game to its focal sampled player
    for g in games_meta:
        w_id = g["white_player_id"]
        b_id = g["black_player_id"]

        if w_id in focal_player_ids:
            focal_id = w_id
            focal_color = "white"
        elif b_id in focal_player_ids:
            focal_id = b_id
            focal_color = "black"
        else:
            focal_id = w_id
            focal_color = "white"

        g_copy = dict(g)
        g_copy["focal_player_id"] = focal_id
        g_copy["focal_color"] = focal_color
        games_by_player[focal_id].append(g_copy)

    sessions_out: list[dict] = []
    enriched_games: list[dict] = []

    for player_id, player_games in games_by_player.items():
        # Sort chronologically by game start timestamp
        player_games.sort(key=lambda x: x["created_at_ms"])

        session_seq = 0
        current_session_id = None
        session_start_utc = None
        session_end_utc = None
        prev_end_ms = None
        consecutive_count = 0
        loss_streak = 0

        for g in player_games:
            start_ms = g["created_at_ms"]
            end_ms = max(g["last_move_at_ms"], start_ms)

            # Start a new session if first game or gap > 30 minutes
            if prev_end_ms is None or (start_ms - prev_end_ms) > gap_ms_threshold:
                if current_session_id is not None:
                    sessions_out.append(
                        {
                            "session_id": current_session_id,
                            "player_id": player_id,
                            "session_start_utc": session_start_utc,
                            "session_end_utc": session_end_utc,
                            "total_games_in_session": consecutive_count,
                        }
                    )

                session_seq += 1
                current_session_id = f"{player_id}_S{session_seq:04d}"
                session_start_utc = g["created_at_utc"]
                consecutive_count = 0
                loss_streak = 0

            consecutive_count += 1
            session_end_utc = g["last_move_at_utc"]

            # Record macro fatigue features BEFORE updating streak with this game's result
            enriched_games.append(
                {
                    "game_id": g["game_id"],
                    "session_id": current_session_id,
                    "focal_player_id": player_id,
                    "focal_color": g["focal_color"],
                    "white_player_id": g["white_player_id"],
                    "black_player_id": g["black_player_id"],
                    "white_rating": g["white_rating"],
                    "black_rating": g["black_rating"],
                    "perf_type": g["perf_type"],
                    "initial_time_sec": g["initial_time_sec"],
                    "increment_sec": g["increment_sec"],
                    "status": g["status"],
                    "winner": g["winner"],
                    "created_at_utc": g["created_at_utc"],
                    "last_move_at_utc": g["last_move_at_utc"],
                    "total_plies": g["total_plies"],
                    "consecutive_game_count": consecutive_count,
                    "prior_loss_streak": loss_streak,
                    "time_of_day": get_time_of_day(g["created_at_utc"]),
                }
            )

            # Update prior_loss_streak for the NEXT game in this session
            winner = g["winner"]
            if winner is not None and winner != g["focal_color"]:
                loss_streak += 1
            else:
                loss_streak = 0

            prev_end_ms = end_ms

        # Flush final session for this player
        if current_session_id is not None:
            sessions_out.append(
                {
                    "session_id": current_session_id,
                    "player_id": player_id,
                    "session_start_utc": session_start_utc,
                    "session_end_utc": session_end_utc,
                    "total_games_in_session": consecutive_count,
                }
            )

    print(f"Session tracking complete: {len(sessions_out):,} sessions across {len(games_by_player):,} players.")
    return sessions_out, enriched_games