import csv
import json
import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    event,
    insert,
    text,
)

from src.phase1_ingestion_py import PROJECT_ROOT, load_config
from src.phase1_ingestion_py.parse_moves import parse_all_games
from src.phase1_ingestion_py.build_sessions import build_sessions_and_enrich_games

load_dotenv(PROJECT_ROOT / ".env")


def define_schema(metadata: MetaData) -> dict[str, Table]:
    """Define the 4 normalized 3NF/BCNF tables matching sql/schema.sql."""
    players = Table(
        "Players",
        metadata,
        Column("player_id", String(64), primary_key=True),
        Column("username", String(64), nullable=False),
        Column("is_focal_player", Boolean, nullable=False, default=False),
        Column("rating_tier", String(16), nullable=True),
        Column("seed_rating", Integer, nullable=True),
        Column("blitz_rating", Integer, nullable=True),
        Column("blitz_rd", Integer, nullable=True),
        Column("rapid_rating", Integer, nullable=True),
        Column("rapid_rd", Integer, nullable=True),
    )

    sessions = Table(
        "Sessions",
        metadata,
        Column("session_id", String(80), primary_key=True),
        Column("player_id", String(64), ForeignKey("Players.player_id"), nullable=False, index=True),
        Column("session_start_utc", DateTime, nullable=False),
        Column("session_end_utc", DateTime, nullable=False),
        Column("total_games_in_session", Integer, nullable=False),
    )

    games = Table(
        "Games",
        metadata,
        Column("game_id", String(16), primary_key=True),
        Column("session_id", String(80), ForeignKey("Sessions.session_id"), nullable=False, index=True),
        Column("focal_player_id", String(64), ForeignKey("Players.player_id"), nullable=False, index=True),
        Column("focal_color", String(5), nullable=False),
        Column("white_player_id", String(64), ForeignKey("Players.player_id"), nullable=False),
        Column("black_player_id", String(64), ForeignKey("Players.player_id"), nullable=False),
        Column("white_rating", Integer, nullable=True),
        Column("black_rating", Integer, nullable=True),
        Column("perf_type", String(16), nullable=True),
        Column("initial_time_sec", Integer, nullable=True),
        Column("increment_sec", Integer, nullable=True),
        Column("status", String(24), nullable=True),
        Column("winner", String(5), nullable=True),
        Column("created_at_utc", DateTime, nullable=False),
        Column("last_move_at_utc", DateTime, nullable=False),
        Column("total_plies", Integer, nullable=False),
        Column("consecutive_game_count", Integer, nullable=False),
        Column("prior_loss_streak", Integer, nullable=False),
        Column("time_of_day", String(16), nullable=False),
    )

    move_decisions = Table(
        "Move_Decisions",
        metadata,
        Column("game_id", String(16), ForeignKey("Games.game_id"), primary_key=True),
        Column("ply", Integer, primary_key=True),
        Column("player_id", String(64), ForeignKey("Players.player_id"), nullable=False, index=True),
        Column("player_color", String(5), nullable=False),
        Column("move_uci", String(10), nullable=False),
        Column("move_san", String(16), nullable=False),
        Column("clock_remaining_sec", Float, nullable=True),
        Column("eval_before", String(16), nullable=True),
        Column("eval_after", String(16), nullable=True),
        Column("legal_moves_count", Integer, nullable=False),
    )

    return {
        "Players": players,
        "Sessions": sessions,
        "Games": games,
        "Move_Decisions": move_decisions,
    }


def build_players_table_rows(
    seed_csv: Path,
    profiles_json: Path,
    games_meta: list[dict],
) -> tuple[list[dict], set[str]]:
    """Combine focal roster, Lichess profiles, and opponent stubs for FK integrity."""
    players_map: dict[str, dict] = {}
    focal_ids: set[str] = set()

    # 1. Load stratified focal players from CSV
    with open(seed_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            uname = row["player_id"].strip()
            pid = uname.lower()
            focal_ids.add(pid)
            players_map[pid] = {
                "player_id": pid,
                "username": uname,
                "is_focal_player": True,
                "rating_tier": row.get("rating_tier"),
                "seed_rating": int(row["seed_rating"]) if row.get("seed_rating") else None,
                "blitz_rating": None,
                "blitz_rd": None,
                "rapid_rating": None,
                "rapid_rd": None,
            }

    # 2. Enrich with /api/users profile ratings & RDs
    if profiles_json.exists():
        with open(profiles_json, "r", encoding="utf-8") as f:
            for prof in json.load(f):
                pid = (prof.get("id") or prof.get("username", "")).strip().lower()
                if pid in players_map:
                    perfs = prof.get("perfs", {})
                    blitz = perfs.get("blitz", {})
                    rapid = perfs.get("rapid", {})
                    players_map[pid]["blitz_rating"] = blitz.get("rating")
                    players_map[pid]["blitz_rd"] = blitz.get("rd")
                    players_map[pid]["rapid_rating"] = rapid.get("rating")
                    players_map[pid]["rapid_rd"] = rapid.get("rd")

    # 3. Add non-focal opponents appearing in games so foreign keys never fail
    for g in games_meta:
        for id_key, name_key in (
            ("white_player_id", "white_username"),
            ("black_player_id", "black_username"),
        ):
            pid = g[id_key]
            if pid not in players_map:
                players_map[pid] = {
                    "player_id": pid,
                    "username": g[name_key],
                    "is_focal_player": False,
                    "rating_tier": None,
                    "seed_rating": None,
                    "blitz_rating": None,
                    "blitz_rd": None,
                    "rapid_rating": None,
                    "rapid_rd": None,
                }

    return list(players_map.values()), focal_ids


def bulk_insert_batches(conn, table: Table, rows: list[dict], batch_size: int = 10_000) -> None:
    """Insert rows in batches using SQLAlchemy 2.0 Core bulk insert."""
    total = len(rows)
    for start in range(0, total, batch_size):
        batch = rows[start : start + batch_size]
        conn.execute(insert(table), batch)
    print(f"  Inserted {total:,} rows into {table.name}")


def get_engine(interim_dir: Path):
    """Connect to DATABASE_URL from .env, or fall back to local SQLite."""
    db_url = os.getenv("DATABASE_URL", "").strip()
    if not db_url:
        sqlite_path = (interim_dir / "chess_zeitnot.db").resolve()
        db_url = f"sqlite:///{sqlite_path.as_posix()}"

    engine = create_engine(db_url, future=True)

    # Enforce foreign keys in SQLite
    if db_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine, db_url


def export_raw_moves_parquet(engine, out_parquet: Path) -> None:
    """Export joined move-level snapshot from SQL to data/interim/raw_moves.parquet."""
    query = text(
        """
        SELECT
            m.game_id,
            m.ply,
            m.player_id,
            m.player_color,
            m.move_uci,
            m.move_san,
            m.clock_remaining_sec,
            m.eval_before,
            m.eval_after,
            m.legal_moves_count,
            g.session_id,
            g.focal_player_id,
            g.focal_color,
            g.white_rating,
            g.black_rating,
            g.perf_type,
            g.initial_time_sec,
            g.increment_sec,
            g.status,
            g.winner,
            g.created_at_utc,
            g.total_plies,
            g.consecutive_game_count,
            g.prior_loss_streak,
            g.time_of_day,
            s.total_games_in_session,
            p.rating_tier,
            p.is_focal_player
        FROM Move_Decisions m
        JOIN Games g ON m.game_id = g.game_id
        JOIN Sessions s ON g.session_id = s.session_id
        JOIN Players p ON m.player_id = p.player_id
        """
    )
    print(f"Exporting joined snapshot to {out_parquet}...")
    df = pd.read_sql(query, engine)
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_parquet, index=False)
    print(f"Saved {len(df):,} rows ({df.shape[1]} cols) to {out_parquet}")


def main() -> None:
    cfg = load_config()
    seed_csv = PROJECT_ROOT / cfg["paths"]["seed_players_csv"]
    raw_ndjson = PROJECT_ROOT / cfg["paths"]["raw_ndjson"]
    interim_dir = PROJECT_ROOT / cfg["paths"]["interim_dir"]
    profiles_json = interim_dir / "players_profiles.json"
    out_parquet = interim_dir / "raw_moves.parquet"

    # Step 1: Parse move trees & tactical complexity
    print("Step 1/4: Parsing PGN move trees with python-chess...")
    games_meta, move_rows = parse_all_games(raw_ndjson)

    # Step 2: Prepare Players + Session Aggregation & Tilt features
    print("Step 2/4: Building Players, Sessions, and Tilt features...")
    player_rows, focal_ids = build_players_table_rows(seed_csv, profiles_json, games_meta)
    session_rows, game_rows = build_sessions_and_enrich_games(
        games_meta, focal_ids, gap_minutes=30
    )

    # Step 3: Create 3NF/BCNF schema and bulk load via SQLAlchemy
    engine, db_url = get_engine(interim_dir)
    print(f"Step 3/4: Bulk loading into database ({db_url.split('@')[-1]})...")
    metadata = MetaData()
    tables = define_schema(metadata)

    metadata.drop_all(engine)
    metadata.create_all(engine)

    with engine.begin() as conn:
        bulk_insert_batches(conn, tables["Players"], player_rows)
        bulk_insert_batches(conn, tables["Sessions"], session_rows)
        bulk_insert_batches(conn, tables["Games"], game_rows)
        bulk_insert_batches(conn, tables["Move_Decisions"], move_rows)

    # Step 4: Export initial Phase 2 snapshot
    print("Step 4/4: Exporting data/interim/raw_moves.parquet...")
    export_raw_moves_parquet(engine, out_parquet)
    print("Track 1 pipeline complete.")


if __name__ == "__main__":
    main()