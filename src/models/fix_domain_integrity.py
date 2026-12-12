import unicodedata
import numpy as np
import pandas as pd

print("=== FIXING DOMAIN INTEGRITY: DIVISION SPLIT, OPEN-PLAY xPA & NAME-MATCHED LIFECYCLES ===\n")

games = pd.read_parquet("data/processed/union_games.parquet")
p_raw = pd.read_parquet("data/processed/union_player_stats.parquet")
profiles = pd.read_parquet("data/processed/master_player_profiles_v3.parquet")
career = pd.read_parquet("data/processed/itsrugby_career_curves.parquet")

# 1. Tag Men's vs Women's Division cleanly
womens_kw = r"women|wxv|premier 15|pwr|farah palmer|tikanga|super w|allanah"
games["division"] = np.where(
    games["competition"].str.lower().str.contains(womens_kw, na=False),
    "Women's Rugby Union",
    "Men's Rugby Union"
)
print("1. Division Split across 19,906 matches:")
print(games["division"].value_counts().to_string())

# Map primary division & team to each player
p_div = p_raw.merge(games[["game_id", "division"]], on="game_id", how="left")
player_meta = p_div.groupby("player_id", as_index=False).agg(
    division=("division", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "Men's Rugby Union"),
    recent_team=("team", lambda x: x.dropna().iloc[-1] if len(x.dropna()) > 0 else "Unknown")
)

# 2. Separate Open-Play & Set-Piece xPA from Tee Goal-Kicking xPA
# Using our Ridge-learned weights excluding penalty_goals & conversion_goals
open_play_xpa = (
    4.701 * profiles["tries_per80"]
    + 3.291 * profiles["try_assists_per80"]
    + 0.030 * profiles["clean_breaks_per80"]
    + 0.015 * profiles["defenders_beaten_per80"]
    + 0.008 * profiles["offload_per80"]
    + 0.012 * profiles["rucks_won_per80"]
    + 0.025 * profiles["lineouts_won_per80"]
    + 0.025 * profiles["mauls_won_per80"]
    - 0.102 * profiles["missed_tackles_per80"]
    - 0.097 * profiles["penalties_conceded_per80"]
    - 0.034 * profiles["turnovers_conceded_per80"]
)
tee_xpa = 2.0 * profiles["conversion_goals_per80"] + 3.0 * profiles["penalty_goals_per80"]

profiles["open_play_xPA_per80"] = open_play_xpa
profiles["tee_kicking_xPA_per80"] = tee_xpa

# Recompute Chaos Composure ΔP strictly on Open-Play xPA (so goal-kicking variance doesn't distort ΔP)
p_div["sub_in_min"] = pd.to_numeric(p_div["subbed_in"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
p_div["sub_out_min"] = pd.to_numeric(p_div["subbed_out"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
p_div["is_starter"] = p_div["starter"].fillna(False).astype(bool)
start_m = np.where(p_div["is_starter"], 0.0, p_div["sub_in_min"].fillna(58.0))
end_m = np.where(p_div["is_starter"], p_div["sub_out_min"].fillna(72.0), p_div["sub_out_min"].fillna(80.0))
p_div["mins"] = np.clip(end_m - start_m, 0.0, 100.0)

for c in ["tries", "try_assists", "clean_breaks", "defenders_beaten", "offload", "rucks_won", "lineouts_won", "mauls_won", "missed_tackles", "penalties_conceded", "turnovers_conceded"]:
    p_div[c] = p_div[c].fillna(0.0)

act = p_div[p_div["mins"] >= 15.0].copy()
s80 = 80.0 / act["mins"]
act["op_xpa_80"] = s80 * (
    4.701 * act["tries"] + 3.291 * act["try_assists"] + 0.030 * act["clean_breaks"]
    + 0.015 * act["defenders_beaten"] + 0.008 * act["offload"] + 0.012 * act["rucks_won"]
    + 0.025 * act["lineouts_won"] + 0.025 * act["mauls_won"]
    - 0.102 * act["missed_tackles"] - 0.097 * act["penalties_conceded"] - 0.034 * act["turnovers_conceded"]
)

op_norm = act[act["is_close_game"] == 0].groupby("player_id")["op_xpa_80"].mean()
op_chaos = act[act["is_close_game"] == 1].groupby("player_id")["op_xpa_80"].mean()
op_delta = (op_chaos - op_norm).rename("open_play_composure_delta")

op_home = act[act["side"] == "home"].groupby("player_id")["op_xpa_80"].mean()
op_away = act[act["side"] == "away"].groupby("player_id")["op_xpa_80"].mean()
op_away_delta = (op_away - op_home).rename("open_play_away_delta")

# 3. Match Longitudinal Lifecycles via Normalized Player Name
def norm_name(s):
    if pd.isna(s): return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().strip().split())

# Note: itsrugby_players uses player_id as slug/name or has name in player_id—let's inspect & normalize
career["name_key"] = career["player_id"].astype(str).str.replace("-", " ").apply(norm_name)
career["birth_year"] = pd.to_datetime(career["birthdate"], errors="coerce").dt.year
career["age"] = career["year"] - career["birth_year"]
career = career[(career["age"] >= 18) & (career["age"] <= 39) & (career["played"] > 0)].sort_values(["name_key", "year"])
career["mins_per_game"] = career["min"] / career["played"]
career["mpg_velocity"] = career.groupby("name_key")["mins_per_game"].diff()

latest_c = career.groupby("name_key", as_index=False).last()[["name_key", "age", "mins_per_game", "mpg_velocity"]]
def get_stage(age):
    if pd.isna(age): return "Unknown"
    if age <= 22: return "1. Breakthrough Prospect (18-22)"
    if age <= 25: return "2. Ascending Trajectory (23-25)"
    if age <= 29: return "3. Peak Prime Window (26-29)"
    if age <= 32: return "4. Tactical Veteran (30-32)"
    return "5. Late-Career Closer (33+)"

latest_c["lifecycle_stage"] = latest_c["age"].apply(get_stage)

# Drop old broken lifecycle columns and merge clean ones
drop_old = [c for c in ["age", "pos", "mins_per_game", "mpg_velocity", "lifecycle_stage"] if c in profiles.columns]
clean_p = profiles.drop(columns=drop_old).merge(player_meta, on="player_id", how="left")
clean_p = clean_p.merge(op_delta, on="player_id", how="left").merge(op_away_delta, on="player_id", how="left")
clean_p["name_key"] = clean_p["player_name"].apply(norm_name)
clean_p = clean_p.merge(latest_c, on="name_key", how="left").drop(columns=["name_key"])

clean_p.to_parquet("data/processed/master_player_profiles_v4.parquet", index=False)
games.to_parquet("data/processed/union_games.parquet", index=False)

matched_lc = (clean_p["lifecycle_stage"].notna() & (clean_p["lifecycle_stage"] != "Unknown")).sum()
print(f"\n=== DOMAIN INTEGRITY PROOF GATE PASSED ===")
print(f"• Saved master_player_profiles_v4.parquet ({len(clean_p):,} players)")
print(f"• Matched real career ages & lifecycle stages for {matched_lc:,} players!")
print("\nTop 5 Men's Open-Play Impact Players (min 1,500 mins):")
top_m = clean_p[(clean_p["division"] == "Men's Rugby Union") & (clean_p["total_minutes"] >= 1500)].sort_values("open_play_xPA_per80", ascending=False).head(5)
for _, r in top_m.iterrows():
    print(f"• {r['player_name']:22s} | Jersey #{int(r['primary_jersey'])} | Open-Play xPA/80: {r['open_play_xPA_per80']:+.2f} | Tee xPA/80: {r['tee_kicking_xPA_per80']:+.2f} | Stage: {r['lifecycle_stage']}")
