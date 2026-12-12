import pandas as pd
lineups = pd.read_parquet("data/processed/union_lineups.parquet")
games = pd.read_parquet("data/processed/union_games.parquet")
profiles = pd.read_parquet("data/processed/master_player_profiles_v4.parquet")
l_m = lineups.merge(games[["game_id", "date", "division"]], on="game_id").dropna(subset=["team", "player_id"])
rosters = l_m.groupby(["team", "division", "player_id"], as_index=False).agg(team_apps=("game_id", "count"))
rosters = rosters[rosters["team_apps"] >= 2].merge(profiles, on=["player_id", "division"])
rosters.to_parquet("data/processed/team_rosters.parquet", index=False)
print(f"Saved {len(rosters):,} player-team links across {rosters['team'].nunique():,} squads!")
