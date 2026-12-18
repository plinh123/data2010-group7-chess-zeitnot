"""Prepare Track 3 inputs from the team's cleaned move-level parquet."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ['game_id', 'focal_player_id']
GROUPS = ['rating_tier', 'perf_type', 'player_color', 'board_posture',
          'is_zeitnot_30s', 'consecutive_game_group', 'prior_loss_streak_group']
TILT = ['consecutive_game_count', 'prior_loss_streak']
TIMING = ['time_spent_sec', 'burn_rate']
COVARIATES = ['legal_moves_count', 'clock_prev_sec', 'is_defending', *TILT]
REQUIRED = {
    *KEYS, 'ply', 'is_blunder', 'delta_WP', *GROUPS[:5], *TIMING, *COVARIATES,
}
WP_SCALING = 0.00368208
BLUNDER_CUTOFF = 0.20
BOARD_POSTURE_CP = 100


def add_analysis_features(moves: pd.DataFrame) -> None:
    """Add missing analysis features in place from evaluations and clocks.

    Derive win-probability loss, the blunder and time-pressure flags, and
    posture from pre-move evaluation. Fill missing burn rates at zero clock.
    """
    if 'delta_WP' not in moves and {'eval_before_cp_self', 'eval_after_cp_self', 'move_san'} <= set(moves):
        before = moves['eval_before_cp_self']
        after = moves['eval_after_cp_self']
        terminal_mate = after.isna() & moves['move_san'].str.endswith('#', na=False)
        after = after.mask(terminal_mate, 10_000)
        wp_before = 1 / (1 + np.exp(-WP_SCALING * before))
        wp_after = 1 / (1 + np.exp(-WP_SCALING * after))
        moves['delta_WP'] = (wp_before - wp_after).clip(lower=0)
    if 'is_blunder' not in moves and 'delta_WP' in moves:
        loss = moves['delta_WP']
        moves['is_blunder'] = loss.ge(BLUNDER_CUTOFF).where(loss.notna())
    if 'board_posture' not in moves and 'eval_before_cp_self' in moves:
        evaluation = moves['eval_before_cp_self']
        posture = pd.Series('equal', index=moves.index, dtype='string')
        posture = posture.mask(evaluation.le(-BOARD_POSTURE_CP), 'defending')
        posture = posture.mask(evaluation.ge(BOARD_POSTURE_CP), 'initiative')
        moves['board_posture'] = posture.where(evaluation.notna())
    if 'is_defending' not in moves and 'board_posture' in moves:
        moves['is_defending'] = moves['board_posture'].eq('defending')
    if 'clock_prev_sec' in moves:
        clock = moves['clock_prev_sec']
        if 'is_zeitnot_30s' not in moves:
            moves['is_zeitnot_30s'] = clock.le(30).where(clock.notna())
        if {'burn_rate', 'time_spent_sec'} <= set(moves):
            zero_clock = clock.eq(0) & moves['burn_rate'].isna()
            moves.loc[zero_clock, 'burn_rate'] = moves.loc[zero_clock, 'time_spent_sec'] / 0.5
    if 'is_black' not in moves and 'player_color' in moves:
        moves['is_black'] = moves['player_color'].eq('black')


def load_moves(path: Path) -> pd.DataFrame:
    """Read and validate focal moves, sort by game and ply, and bucket tilt measures."""
    moves = pd.read_parquet(path, engine='pyarrow')
    add_analysis_features(moves)
    missing = REQUIRED.difference(moves.columns)
    if missing:
        raise ValueError(f'Missing Track 2 columns in {path}: {sorted(missing)}')
    if moves.empty or moves[list(REQUIRED)].isna().any().any():
        raise ValueError('Expected nonempty data with complete required columns')
    for name in ['is_blunder', 'is_defending', 'is_zeitnot_30s']:
        if not moves[name].isin([0, 1]).all():
            raise ValueError(f'{name} must contain only 0/1 values')
    if not moves['delta_WP'].between(0, 1).all():
        raise ValueError('delta_WP must be between 0 and 1')
    for name in ['ply', 'legal_moves_count', *TILT]:
        values = moves[name]
        minimum = int(name in ('ply', 'consecutive_game_count'))
        if not (values.ge(minimum) & values.mod(1).eq(0)).all():
            raise ValueError(f'{name} must contain integers >= {minimum}')
    for name in ['clock_prev_sec', *TIMING]:
        if not (np.isfinite(moves[name]) & moves[name].ge(0)).all():
            raise ValueError(f'{name} must contain finite nonnegative values')
    if 'player_id' in moves and not moves['player_id'].eq(moves['focal_player_id']).all():
        raise ValueError('Expected focal-player rows only')
    if moves.duplicated(['game_id', 'ply']).any():
        raise ValueError('Found duplicate game/ply rows')
    game_fields = ['focal_player_id', 'rating_tier', 'perf_type', 'player_color', *TILT]
    if moves.groupby('game_id', observed=True)[game_fields].nunique().gt(1).any().any():
        raise ValueError('Found inconsistent game-level fields within a game')
    moves = moves.sort_values(['game_id', 'ply'], ignore_index=True)
    moves['ply'] = moves['ply'].astype('int64')
    moves['consecutive_game_group'] = pd.cut(
        moves['consecutive_game_count'], [0, 1, 3, np.inf], labels=['1', '2-3', '4+'],
    )
    moves['prior_loss_streak_group'] = pd.cut(
        moves['prior_loss_streak'], [-1, 0, 1, np.inf], labels=['0', '1', '2+'],
    )
    return moves


def descriptive_stats(moves: pd.DataFrame) -> pd.DataFrame:
    """Summarize move, game, player, and blunder counts overall and by each stratum."""
    measures = dict(
        n_moves=('ply', 'size'), n_games=('game_id', 'nunique'),
        n_players=('focal_player_id', 'nunique'), mean_delta_WP=('delta_WP', 'mean'),
        median_delta_WP=('delta_WP', 'median'), n_blunders=('is_blunder', 'sum'),
        blunder_rate=('is_blunder', 'mean'),
    )
    tables = [moves.assign(level='All').groupby('level').agg(**measures)
              .reset_index().assign(stratum='overall')]
    for column in GROUPS:
        summary = moves.groupby(column, observed=True).agg(**measures).reset_index()
        tables.append(summary.rename(columns={column: 'level'}).assign(stratum=column))
    result = pd.concat(tables, ignore_index=True)
    return result[['stratum', 'level', *measures]]


def survival_panel(moves: pd.DataFrame) -> pd.DataFrame:
    """Build positive-length ply intervals through each game's first blunder.

    Games without an event end at the last observed focal move with event=0.
    """
    optional = [name for name in ['is_black', 'player_rating', 'is_berserk'] if name in moves]
    columns = [*KEYS, 'ply', 'perf_type', 'rating_tier', 'player_color', *COVARIATES,
               'consecutive_game_group', 'prior_loss_streak_group', *optional]
    survival = moves[columns].rename(columns={'ply': 'ply_stop'}).copy()
    prior_ply = survival.groupby('game_id', sort=False)['ply_stop'].shift()
    survival['ply_start'] = prior_ply.fillna(survival['ply_stop'] - 1).astype('int64')
    survival['event'] = moves['is_blunder'].astype('int8')
    events = survival.groupby('game_id', sort=False)['event'].cumsum()
    survival = survival.loc[events.eq(survival['event'])].reset_index(drop=True)
    expected_events = moves.loc[moves['is_blunder'].eq(1), 'game_id'].nunique()
    if survival['event'].sum() != expected_events:
        raise ValueError('Survival event count disagrees with games containing a blunder')
    if survival['ply_start'].ge(survival['ply_stop']).any():
        raise ValueError('Found nonpositive survival intervals')
    if survival['game_id'].nunique() != moves['game_id'].nunique():
        raise ValueError('The survival panel lost games')
    return survival


def paired_blunders(moves: pd.DataFrame) -> pd.DataFrame:
    """Match complete same-player turns at ply k-2, k, and k+2 around blunders.

    Return one row per valid blunder, with player-level medians repeated
    across that player's rows for downstream player-level analysis.
    """
    context = ['rating_tier', 'perf_type', 'player_color', 'is_zeitnot_30s']
    pairs = moves[[*KEYS, 'ply', *context]].rename(columns={'ply': 'blunder_ply'}).copy()
    turns = moves.groupby(KEYS, sort=False, observed=True)
    previous = turns['ply'].shift(1)
    following = turns['ply'].shift(-1)
    valid = moves['is_blunder'].eq(1) & previous.eq(moves['ply'] - 2)
    valid &= following.eq(moves['ply'] + 2)
    timing_columns = []
    for metric in TIMING:
        pairs[f'{metric}_pre'] = turns[metric].shift(1)
        pairs[f'{metric}_blunder'] = moves[metric]
        pairs[f'{metric}_post'] = turns[metric].shift(-1)
        timing_columns.extend(f'{metric}_{stage}' for stage in ['pre', 'blunder', 'post'])
    pairs = pairs.loc[valid].copy()
    players = pairs.groupby('focal_player_id', sort=False, observed=True)
    pairs['player_n_windows'] = players['blunder_ply'].transform('size')
    medians = players[timing_columns].transform('median').add_prefix('player_median_')
    return pairs.join(medians).reset_index(drop=True)


def main() -> None:
    """Run the preparation pipeline and write the three Task 16 tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='Project root')
    parser.add_argument('--input', type=Path, help='Override the cleaned input parquet path')
    args = parser.parse_args()
    processed = args.root / 'data' / 'processed'
    report_tables = args.root / 'reports' / 'tables'
    default_input = args.root / 'data' / 'processed' / 'moves_nulls_handled.parquet'
    moves = load_moves(args.input or default_input)
    summary = descriptive_stats(moves)
    survival = survival_panel(moves)
    pairs = paired_blunders(moves)
    processed.mkdir(parents=True, exist_ok=True)
    report_tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(report_tables / 'track3_descriptive_stats.csv', index=False)
    survival.to_parquet(processed / 'survival_first_blunder.parquet', engine='pyarrow', index=False)
    pairs.to_parquet(processed / 'paired_blunder_times.parquet', engine='pyarrow', index=False)
    print(f"Input: {len(moves):,} focal moves, {moves['game_id'].nunique():,} games, "
          f"{moves['focal_player_id'].nunique():,} focal players")
    print(f"Survival: {len(survival):,} intervals, {survival['event'].sum():,} events")
    print(f"Paired timing: {len(pairs):,} windows, {pairs['focal_player_id'].nunique():,} players")


if __name__ == '__main__':
    main()
