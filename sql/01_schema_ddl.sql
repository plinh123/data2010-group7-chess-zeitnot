# Players, Sessions, Games, Move Decisions

CREATE TABLE IF NOT EXISTS Players (
    player_id VARCHAR(64) PRIMARY KEY,
    baseline_rating INT NOT NULL,
    rating_deviation INT
);

CREATE TABLE IF NOT EXISTS Sessions (
    session_id VARCHAR(96) PRIMARY KEY,
    player_id VARCHAR(64) NOT NULL,
    session_start_utc TIMESTAMP NOT NULL,
    consecutive_game_count INT NOT NULL,
    prior_loss_streak INT NOT NULL DEFAULT 0,
    time_of_day VARCHAR(16) NOT NULL,
    CONSTRAINT fk_sessions_player
        FOREIGN KEY (player_id) REFERENCES Players(player_id)
);

CREATE TABLE IF NOT EXISTS Games (
    game_id VARCHAR(32) PRIMARY KEY,
    session_id VARCHAR(96) NOT NULL,
    focal_player_id VARCHAR(64) NOT NULL,
    focal_player_color CHAR(1) NOT NULL,         -- 'W'  'B'
    white_player_id VARCHAR(64) NOT NULL,
    black_player_id VARCHAR(64) NOT NULL,
    time_control_category VARCHAR(16) NOT NULL,  -- 'blitz' or 'rapid'
    clock_initial_sec INT NOT NULL,
    clock_increment_sec INT NOT NULL,            -- Increment (I)
    opening_code VARCHAR(16),                    -- ECO code
    termination_type VARCHAR(32) NOT NULL,       -- mate, resign, outoftime, draw
    game_start_utc TIMESTAMP NOT NULL,
    CONSTRAINT fk_games_session
        FOREIGN KEY (session_id) REFERENCES Sessions(session_id),
    CONSTRAINT fk_games_focal_player
        FOREIGN KEY (focal_player_id) REFERENCES Players(player_id)
);

CREATE TABLE IF NOT EXISTS Move_Decisions (
    move_id VARCHAR(64) PRIMARY KEY,             -- '{game_id}_{ply}'
    game_id VARCHAR(32) NOT NULL,
    player_id VARCHAR(64) NOT NULL,
    player_color CHAR(1) NOT NULL,               -- 'W' or 'B'
    ply INT NOT NULL,
    clock_remaining_sec DOUBLE PRECISION,
    time_spent_sec DOUBLE PRECISION,             -- Computed/cleaned in Phase 2
    legal_moves_count INT NOT NULL,              -- Tactical board complexity
    eval_before_raw VARCHAR(16),                 -- Centipawns or '#n' mate string
    eval_after_raw VARCHAR(16),                  -- Centipawns or '#n' mate string
    win_prob_loss DOUBLE PRECISION,              -- delta_WP
    is_blunder SMALLINT,                         -- Y_blunder: 0 or 1
    CONSTRAINT fk_moves_game
        FOREIGN KEY (game_id) REFERENCES Games(game_id)
);
