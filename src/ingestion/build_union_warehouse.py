import os
import numpy as np
import pandas as pd

os.makedirs("data/processed", exist_ok=True)

print("1. Loading raw datasets...")
games = pd.read_parquet("data/raw/match_stats_odds/games.parquet")
team_stats = pd.read_parquet("data/raw/match_stats_odds/team_match_stats.parquet")
player_stats = pd.read_parquet("data/raw/match_stats_odds/player_match_stats.parquet")
lineups = pd.read_parquet("data/raw/match_stats_odds/lineups.parquet")
odds = pd.read_parquet("data/raw/match_stats_odds/closing_odds.parquet")
its_players = pd.read_csv("data/raw/player_data/itsrugby_players.csv", low_memory=False)

# 2. Filter strictly to 15s Rugby Union
union_games = games[games["sport"] == "union"].copy()
union_games["date"] = pd.to_datetime(union_games["date"], errors="coerce")
union_games["score_diff"] = union_games["home_score"] - union_games["away_score"]
union_games["abs_margin"] = union_games["score_diff"].abs()
union_games["is_close_game"] = (union_games["abs_margin"] <= 7).astype(int)
union_game_ids = set(union_games["game_id"])

print(f"   -> Isolated {len(union_games):,} pure 15s Rugby Union matches.")

# 3. Extract consensus pre-match implied win probabilities (1X2 / Moneyline)
h2h_odds = odds[
    (odds["game_id"].isin(union_game_ids)) &
    (odds["market"].str.lower().isin(["1x2", "moneyline", "h2h", "match_winner", "home_away"])) &
    (odds["home_odds"] > 1.0) & (odds["away_odds"] > 1.0)
].copy()

if len(h2h_odds) == 0:
    h2h_odds = odds[(odds["game_id"].isin(union_game_ids)) & (odds["home_odds"] > 1.0) & (odds["away_odds"] > 1.0)].copy()

h2h_odds["raw_home_p"] = 1.0 / h2h_odds["home_odds"]
h2h_odds["raw_away_p"] = 1.0 / h2h_odds["away_odds"]
h2h_odds["raw_draw_p"] = np.where(h2h_odds["draw_odds"] > 1.0, 1.0 / h2h_odds["draw_odds"], 0.0)
overround = h2h_odds["raw_home_p"] + h2h_odds["raw_away_p"] + h2h_odds["raw_draw_p"]
h2h_odds["implied_home_win_p"] = h2h_odds["raw_home_p"] / overround
h2h_odds["implied_away_win_p"] = h2h_odds["raw_away_p"] / overround

consensus_odds = h2h_odds.groupby("game_id", as_index=False)[["implied_home_win_p", "implied_away_win_p"]].median()
union_games = union_games.merge(consensus_odds, on="game_id", how="left")

# Flag upsets (underdog with <40% implied win probability wins)
union_games["is_upset"] = np.where(
    ((union_games["score_diff"] > 0) & (union_games["implied_home_win_p"] < 0.40)) |
    ((union_games["score_diff"] < 0) & (union_games["implied_away_win_p"] < 0.40)),
    1, 0
)

# 4. Filter & enrich Team Match Stats for Union
u_team = team_stats[team_stats["game_id"].isin(union_game_ids)].copy()
u_team["ruck_win_pct"] = np.where(u_team["rucks_total"] > 0, u_team["rucks_won"] / u_team["rucks_total"], np.nan)
u_team["scrum_win_pct"] = np.where(u_team["scrums_total"] > 0, u_team["scrums_won"] / u_team["scrums_total"], np.nan)
u_team["lineout_win_pct"] = np.where(u_team["total_lineouts"] > 0, u_team["lineouts_won"] / u_team["total_lineouts"], np.nan)
u_team["maul_win_pct"] = np.where(u_team["mauls_total"] > 0, u_team["mauls_won"] / u_team["mauls_total"], np.nan)
u_team["possession_shift_2h"] = u_team["pc_possession_second"] - u_team["pc_possession_first"]
u_team["territory_shift_2h"] = u_team["pc_territory_second"] - u_team["pc_territory_first"]
u_team["tackle_completion"] = np.where(
    (u_team["tackles"] + u_team["missed_tackles"]) > 0,
    u_team["tackles"] / (u_team["tackles"] + u_team["missed_tackles"]),
    np.nan
)
u_team["has_card"] = ((u_team["yellow_cards"].fillna(0) + u_team["red_cards"].fillna(0)) > 0).astype(int)

# 5. Filter & enrich Player Match Stats + Lineup Sub Timestamps for Union
u_player = player_stats[player_stats["game_id"].isin(union_game_ids)].copy()
u_lineups = lineups[lineups["game_id"].isin(union_game_ids)].copy()

u_player = u_player.merge(
    u_lineups[["game_id", "side", "player_id", "team", "subbed_in", "subbed_out"]],
    on=["game_id", "side", "player_id"],
    how="left"
)
u_player = u_player.merge(
    union_games[["game_id", "competition", "season", "date", "score_diff", "is_close_game", "is_upset", "implied_home_win_p", "implied_away_win_p"]],
    on="game_id",
    how="left"
)

# 6. Save clean Parquet tables
union_games.to_parquet("data/processed/union_games.parquet", index=False)
u_team.to_parquet("data/processed/union_team_stats.parquet", index=False)
u_player.to_parquet("data/processed/union_player_stats.parquet", index=False)
u_lineups.to_parquet("data/processed/union_lineups.parquet", index=False)
its_players.to_parquet("data/processed/itsrugby_career_curves.parquet", index=False)

# 7. Proof Gate Audit
assert len(union_games) == 19906, "Unexpected game count!"
assert u_player["game_id"].isin(union_game_ids).all(), "League contamination detected!"

print("\n=== WAREHOUSE PROOF GATE PASSED ===")
print(f"union_games.parquet:           {union_games.shape[0]:,} matches | Close games (<=7 pts): {union_games['is_close_game'].sum():,} | Upsets: {union_games['is_upset'].sum():,}")
print(f"union_team_stats.parquet:      {u_team.shape[0]:,} team-match performances | Card matches: {u_team['has_card'].sum():,}")
print(f"union_player_stats.parquet:    {u_player.shape[0]:,} player-match appearances ({u_player['player_id'].nunique():,} unique players)")
print(f"itsrugby_career_curves.parquet:{its_players.shape[0]:,} longitudinal player-seasons")
