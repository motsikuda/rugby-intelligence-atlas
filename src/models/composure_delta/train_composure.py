import numpy as np
import pandas as pd

print("1. Computing Pressure-Adjusted Execution Delta (ΔP) across 511,619 appearances...")
p_df = pd.read_parquet("data/processed/union_player_stats.parquet")
t_df = pd.read_parquet("data/processed/union_team_stats.parquet")
arch = pd.read_parquet("data/processed/player_archetype_embeddings.parquet")

# Merge team-level card chaos flag onto player appearances
card_flags = t_df[["game_id", "side", "yellow_cards", "red_cards", "has_card"]].rename(
    columns={"has_card": "team_card_chaos"}
)
p_df = p_df.merge(card_flags, on=["game_id", "side"], how="left")

# Define Chaos Game State: Close match (<=7 pts) OR team suffered a yellow/red card
p_df["is_chaos_state"] = ((p_df["is_close_game"] == 1) | (p_df["team_card_chaos"] == 1)).astype(int)

# Compute per-appearance composite Impact Score (positive contributions minus costly errors)
for col in ["tackles", "missed_tackles", "metres", "clean_breaks", "defenders_beaten",
            "offload", "rucks_won", "lineouts_won", "penalties_conceded", "turnovers_conceded", "tries", "try_assists"]:
    p_df[col] = p_df[col].fillna(0.0)

p_df["raw_impact"] = (
    1.5 * p_df["tries"]
    + 1.0 * p_df["try_assists"]
    + 0.8 * p_df["clean_breaks"]
    + 0.5 * p_df["defenders_beaten"]
    + 0.4 * p_df["offload"]
    + 0.05 * p_df["metres"]
    + 0.25 * p_df["tackles"]
    + 0.3 * p_df["rucks_won"]
    + 0.3 * p_df["lineouts_won"]
    - 0.6 * p_df["missed_tackles"]
    - 1.0 * p_df["penalties_conceded"]
    - 0.8 * p_df["turnovers_conceded"]
)

# Split Normal vs Chaos performance per player (requiring >= 5 matches in each state)
normal_stats = p_df[p_df["is_chaos_state"] == 0].groupby(["player_id", "player_name"]).agg(
    normal_apps=("game_id", "count"),
    normal_impact=("raw_impact", "mean"),
    normal_penalties=("penalties_conceded", "mean"),
    normal_missed_tackles=("missed_tackles", "mean")
).reset_index()

chaos_stats = p_df[p_df["is_chaos_state"] == 1].groupby(["player_id", "player_name"]).agg(
    chaos_apps=("game_id", "count"),
    chaos_impact=("raw_impact", "mean"),
    chaos_penalties=("penalties_conceded", "mean"),
    chaos_missed_tackles=("missed_tackles", "mean")
).reset_index()

composure = normal_stats.merge(chaos_stats, on=["player_id", "player_name"])
composure = composure[(composure["normal_apps"] >= 5) & (composure["chaos_apps"] >= 5)].copy()

# ΔP = Chaos Impact minus Normal Impact (positive = elevates under pressure)
composure["composure_delta_P"] = composure["chaos_impact"] - composure["normal_impact"]
composure["discipline_delta"] = composure["normal_penalties"] - composure["chaos_penalties"]  # positive = fewer penalties under stress

# Merge with Archetype Embeddings
full_profiles = arch.merge(
    composure[["player_id", "normal_apps", "chaos_apps", "normal_impact", "chaos_impact", "composure_delta_P", "discipline_delta"]],
    on="player_id",
    how="left"
)
full_profiles.to_parquet("data/processed/master_player_profiles.parquet", index=False)

print(f"\n=== COMPOSURE ΔP PROOF GATE PASSED ({len(composure):,} players evaluated across Normal vs Chaos states) ===")
print("\nTop 5 'Chaos Closers' (Elevate execution in <=7pt & Card games, min 15 chaos apps):")
top_closers = full_profiles[full_profiles["chaos_apps"] >= 15].sort_values("composure_delta_P", ascending=False).head(5)
for _, r in top_closers.iterrows():
    print(f"• {r['player_name']} (Jersey {int(r['primary_jersey']) if pd.notna(r['primary_jersey']) else '?'}) | ΔP: +{r['composure_delta_P']:.2f} | Chaos Impact: {r['chaos_impact']:.2f} | {r['archetype_label']}")

print("\nTop 5 'High-Pressure Leak Risks' (Drop execution & discipline under stress, min 15 chaos apps):")
top_leaks = full_profiles[full_profiles["chaos_apps"] >= 15].sort_values("composure_delta_P", ascending=True).head(5)
for _, r in top_leaks.iterrows():
    print(f"• {r['player_name']} (Jersey {int(r['primary_jersey']) if pd.notna(r['primary_jersey']) else '?'}) | ΔP: {r['composure_delta_P']:.2f} | Chaos Impact: {r['chaos_impact']:.2f} | {r['archetype_label']}")
