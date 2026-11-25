import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
import chess
import chess.pgn

from src.phase1_ingestion_py import PROJECT_ROOT, load_config

logging.getLogger("chess.pgn").setLevel(logging.ERROR)


def format_eval(pov_score) -> str | None:
    """Convert python-chess PovScore to White-perspective centipawns or '#n' mate string."""
    if pov_score is None:
        return None
    white_score = pov_score.white()
    if white_score.is_mate():
        mate_in = white_score.mate()
        return f"#{mate_in}" if mate_in is not None else None
    cp = white_score.score()
    return str(cp) if cp is not None else None


def fallback_json_eval(analysis_list: list | None, ply: int) -> str | None:
    """Fallback to Lichess JSON 'analysis' array (0-indexed by ply - 1) if PGN eval is missing."""
    if not analysis_list or ply - 1 >= len(analysis_list):
        return None
    entry = analysis_list[ply - 1]
    if "mate" in entry:
        return f"#{entry['mate']}"
    if "eval" in entry:
        return str(entry["eval"])
    return None


def fallback_json_clock(clocks_list: list | None, ply: int) -> float | None:
    """Fallback to Lichess JSON 'clocks' array (centiseconds -> seconds)."""
    if not clocks_list or ply - 1 >= len(clocks_list):
        return None
    return round(clocks_list[ply - 1] / 100.0, 2)


def extract_player_id(player_obj: dict) -> tuple[str, str]:
    """Return (canonical_lowercase_id, display_username) for a Lichess player dict."""
    user = player_obj.get("user", {})
    name = user.get("name") or user.get("id") or "anonymous"
    return name.strip().lower(), name.strip()


def parse_single_game(raw_game: dict) -> tuple[dict | None, list[dict]]:
    """Parse one NDJSON game object into a game metadata dict and ply-level move dicts."""
    game_id = raw_game.get("id")
    pgn_str = raw_game.get("pgn")
    if not game_id or not pgn_str:
        return None, []

    pgn_game = chess.pgn.read_game(io.StringIO(pgn_str))
    if pgn_game is None:
        return None, []

    players_obj = raw_game.get("players", {})
    white_obj = players_obj.get("white", {})
    black_obj = players_obj.get("black", {})

    white_id, white_name = extract_player_id(white_obj)
    black_id, black_name = extract_player_id(black_obj)

    created_ms = int(raw_game.get("createdAt", 0))
    last_move_ms = int(raw_game.get("lastMoveAt", created_ms))
    clock_cfg = raw_game.get("clock", {})

    analysis_list = raw_game.get("analysis")
    clocks_list = raw_game.get("clocks")

    board = pgn_game.board()
    prev_eval = format_eval(pgn_game.eval()) or "0"
    moves_out = []

    for node in pgn_game.mainline():
        move = node.move
        ply = node.ply()
        is_white_turn = board.turn == chess.WHITE
        player_color = "white" if is_white_turn else "black"
        player_id = white_id if is_white_turn else black_id

        # Tactical board complexity BEFORE the move is played
        legal_moves_count = board.legal_moves.count()
        move_san = board.san(move)
        move_uci = move.uci()

        # Advance board state
        board.push(move)

        # Clock remaining after move (seconds)
        clk_sec = node.clock()
        if clk_sec is None:
            clk_sec = fallback_json_clock(clocks_list, ply)

        # Raw Stockfish evaluation after move (centipawns or '#n')
        eval_after = format_eval(node.eval())
        if eval_after is None:
            eval_after = fallback_json_eval(analysis_list, ply)

        moves_out.append(
            {
                "game_id": game_id,
                "ply": ply,
                "player_id": player_id,
                "player_color": player_color,
                "move_uci": move_uci,
                "move_san": move_san,
                "clock_remaining_sec": clk_sec,
                "eval_before": prev_eval,
                "eval_after": eval_after,
                "legal_moves_count": legal_moves_count,
            }
        )
        prev_eval = eval_after

    game_meta = {
        "game_id": game_id,
        "white_player_id": white_id,
        "white_username": white_name,
        "black_player_id": black_id,
        "black_username": black_name,
        "white_rating": white_obj.get("rating"),
        "black_rating": black_obj.get("rating"),
        "perf_type": raw_game.get("perf") or raw_game.get("speed"),
        "initial_time_sec": clock_cfg.get("initial"),
        "increment_sec": clock_cfg.get("increment"),
        "status": raw_game.get("status"),
        "winner": raw_game.get("winner"),  # 'white', 'black', or None (draw)
        "created_at_ms": created_ms,
        "last_move_at_ms": last_move_ms,
        "created_at_utc": datetime.fromtimestamp(created_ms / 1000.0, tz=timezone.utc).replace(tzinfo=None),
        "last_move_at_utc": datetime.fromtimestamp(last_move_ms / 1000.0, tz=timezone.utc).replace(tzinfo=None),
        "total_plies": len(moves_out),
    }

    return game_meta, moves_out


def parse_all_games(ndjson_path: Path) -> tuple[list[dict], list[dict]]:
    """Stream-parse all games in lichess_games.ndjson into game and move records."""
    games_meta = []
    all_moves = []
    seen_ids = set()

    with open(ndjson_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw_game = json.loads(line)
            except json.JSONDecodeError:
                continue

            gid = raw_game.get("id")
            if not gid or gid in seen_ids:
                continue
            seen_ids.add(gid)

            meta, moves = parse_single_game(raw_game)
            if meta and moves:
                games_meta.append(meta)
                all_moves.extend(moves)

            if line_num % 1000 == 0:
                print(f"  Parsed {line_num} games ({len(all_moves):,} plies)...")

    print(f"Parsing complete: {len(games_meta):,} games, {len(all_moves):,} plies.")
    return games_meta, all_moves


if __name__ == "__main__":
    cfg = load_config()
    ndjson_path = PROJECT_ROOT / cfg["paths"]["raw_ndjson"]
    games, moves = parse_all_games(ndjson_path)
    if moves:
        print("Sample ply:", moves[0])