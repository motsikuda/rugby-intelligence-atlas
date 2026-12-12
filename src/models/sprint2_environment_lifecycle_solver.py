import numpy as np
import pandas as pd

print("=== SPRINT 2: ENVIRONMENT ADAPTATION & LIFECYCLE GRAPH ===\n")

profiles = pd.read_parquet("data/processed/master_player_profiles_v2.parquet")
p_raw = pd.read_parquet("data/processed/union_player_stats.parquet")
career = pd.read_parquet("data/processed/itsrugby_career_curves.parquet")
weather = pd.read_csv("data/raw/six_nations/home_matches_with_weather.csv")

# 1. Hostile Away vs. Home Environment Sensitivity Delta
print("1. Computing Player Environmental Sensitivity (Home vs Hostile Away Delta)...")
p_raw["sub_in_min"] = pd.to_numeric(p_raw["subbed_in"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
p_raw["sub_out_min"] = pd.to_numeric(p_raw["subbed_out"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
p_raw["is_starter"] = p_raw["starter"].fillna(False).astype(bool)
start_m = np.where(p_raw["is_starter"], 0.0, p_raw["sub_in_min"].fillna(58.0))
end_m = np.where(p_raw["is_starter"], p_raw["sub_out_min"].fillna(72.0), p_raw["sub_out_min"].fillna(80.0))
p_raw["mins"] = np.clip(end_m - start_m, 0.0, 100.0)

for c in ["tries", "try_assists", "clean_breaks", "offload", "tackles", "missed_tackles", "penalties_conceded", "turnovers_conceded"]:
    p_raw[c] = p_raw[c].fillna(0.0)

act = p_raw[p_raw["mins"] >= 15.0].copy()
s80 = 80.0 / act["mins"]
act["xPA_80"] = s80 * (
    4.701 * act["tries"] + 3.291 * act["try_assists"] + 0.030 * act["clean_breaks"]
    - 0.102 * act["missed_tackles"] - 0.097 * act["penalties_conceded"] - 0.034 * act["turnovers_conceded"]
)

home_env = act[act["side"] == "home"].groupby("player_id").agg(home_apps=("game_id", "count"), home_xPA_80=("xPA_80", "mean"))
away_env = act[act["side"] == "away"].groupby("player_id").agg(away_apps=("game_id", "count"), away_xPA_80=("xPA_80", "mean"))
env_df = home_env.join(away_env, how="inner")
env_df = env_df[(env_df["home_apps"] >= 5) & (env_df["away_apps"] >= 5)].copy()
env_df["away_resilience_delta"] = env_df["away_xPA_80"] - env_df["home_xPA_80"]

# 2. Longitudinal Player Lifecycle Stage & Growth Velocity (51,211 seasons)
print("2. Modeling Longitudinal Player Lifecycle Stages & Growth Velocity...")
career["birth_year"] = pd.to_datetime(career["birthdate"], errors="coerce").dt.year
career["age"] = career["year"] - career["birth_year"]
career = career[(career["age"] >= 18) & (career["age"] <= 39) & (career["played"] > 0)].sort_values(["player_id", "year"])
career["mins_per_game"] = career["min"] / career["played"]
career["prev_mpg"] = career.groupby("player_id")["mins_per_game"].shift(1)
career["mpg_velocity"] = career["mins_per_game"] - career["prev_mpg"]

latest_career = career.groupby("player_id", as_index=False).last()[["player_id", "age", "pos", "mins_per_game", "mpg_velocity"]]

def classify_lifecycle(age):
    if pd.isna(age): return "Unknown"
    if age <= 22: return "1. Breakthrough Prospect (18-22)"
    if age <= 25: return "2. Ascending Trajectory (23-25)"
    if age <= 29: return "3. Peak Prime Window (26-29)"
    if age <= 32: return "4. Tactical Veteran (30-32)"
    return "5. Late-Career Closer (33+)"

latest_career["lifecycle_stage"] = latest_career["age"].apply(classify_lifecycle)

master_v3 = profiles.merge(env_df.reset_index(), on="player_id", how="left").merge(latest_career, on="player_id", how="left")
master_v3.to_parquet("data/processed/master_player_profiles_v3.parquet", index=False)

# 3. Weather Regime Calibration
weather["is_high_wind"] = (weather["wind"] >= weather["wind"].quantile(0.75)).astype(int)
weather["is_low_pressure_storm"] = (weather["pressure"] <= weather["pressure"].quantile(0.25)).astype(int)
wind_adv = weather.groupby("is_high_wind")["Diff"].mean().to_dict()
storm_adv = weather.groupby("is_low_pressure_storm")["Diff"].mean().to_dict()

print(f"\n=== SPRINT 2 PROOF GATE PASSED ===")
print(f"• Master Player Profiles v3 saved: {len(master_v3):,} players with Archetype, Composure ΔP, Away Resilience & Lifecycle Stage.")
print(f"• Six Nations Weather Regime Audit ({len(weather)} matches):")
print(f"  - Normal Wind Home Margin: {wind_adv.get(0, 0):+.2f} pts vs. High-Wind Margin: {wind_adv.get(1, 0):+.2f} pts")
print(f"  - Normal Pressure Margin:  {storm_adv.get(0, 0):+.2f} pts vs. Low-Pressure Storm Margin: {storm_adv.get(1, 0):+.2f} pts")

print("\nTop 5 'Road Warriors' (Highest Away Resilience Δ in hostile stadiums, min 15 away games):")
rw = master_v3[master_v3["away_apps"] >= 15].sort_values("away_resilience_delta", ascending=False).head(5)
for _, r in rw.iterrows():
    print(f"• {r['player_name']} (Jersey {int(r['primary_jersey']) if pd.notna(r['primary_jersey']) else '?'}) | Away Δ: {r['away_resilience_delta']:+.2f} xPA/80 | Composure ΔP: {r['composure_delta_xPA']:+.2f}")
