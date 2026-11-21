CREATE OR REPLACE VIEW vw_move_analysis_base AS
SELECT
    m.move_id,
    m.game_id,
    m.player_id,
    m.player_color,
    m.ply,
    m.clock_remaining_sec,
    m.time_spent_sec,
    m.legal_moves_count,
    m.eval_before_raw,
    m.eval_after_raw,
    m.win_prob_loss,
    m.is_blunder,
    g.session_id,
    g.focal_player_id,
    g.focal_player_color,
    g.time_control_category,
    g.clock_initial_sec,
    g.clock_increment_sec,
    g.opening_code,
    g.termination_type,
    g.game_start_utc,
    s.consecutive_game_count,
    s.prior_loss_streak,
    s.time_of_day,
    p.baseline_rating,
    p.rating_deviation
FROM Move_Decisions m
JOIN Games g ON m.game_id = g.game_id
JOIN Sessions s ON g.session_id = s.session_id
JOIN Players p ON s.player_id = p.player_id;
