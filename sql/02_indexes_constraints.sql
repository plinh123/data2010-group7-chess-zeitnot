CREATE INDEX idx_sessions_player_time ON Sessions (player_id, session_start_utc);
CREATE INDEX idx_games_session ON Games (session_id);
CREATE INDEX idx_games_time_control ON Games (time_control_category);
CREATE INDEX idx_moves_game_ply ON Move_Decisions (game_id, ply);
CREATE INDEX idx_moves_player ON Move_Decisions (player_id);
