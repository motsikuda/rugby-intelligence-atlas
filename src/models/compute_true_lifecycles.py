import numpy as np
import pandas as pd

print("1. Computing Longitudinal Pro Career Lifecycles & YoY Trajectory Slopes...")
p_raw = pd.read_parquet("data/processed/union_player_stats.parquet")
profiles = pd.read_parquet("data/processed/master_player_profiles_v4.parquet")

p_raw["date"] = pd.to_datetime(p_raw["date"], errors="coerce")
p_raw["match_year"] = p_raw["date"].dt.year

for col in ["tries", "clean_breaks", "tackles", "penalties_conceded"]:
    p_raw[col] = p_raw[col].fillna(0.0)

p_raw["season_score"] = (
    4.701 * p_raw["tries"]
    + 0.030 * p_raw["clean_breaks"]
    + 0.010 * p_raw["tackles"]
    - 0.097 * p_raw["penalties_conceded"]
)

yearly = p_raw.groupby(["player_id", "match_year"], as_index=False).agg(
    season_apps=("game_id", "count"),
    season_perf=("season_score", "mean")
).sort_values(["player_id", "match_year"])

yearly["debut_year"] = yearly.groupby("player_id")["match_year"].transform("min")
yearly["pro_years"] = yearly["match_year"] - yearly["debut_year"] + 1
yearly["yoy_trajectory"] = yearly.groupby("player_id")["season_perf"].diff()

latest_lc = yearly.groupby("player_id", as_index=False).last()[
    ["player_id", "debut_year", "match_year", "pro_years", "yoy_trajectory"]
]

def map_pro_lifecycle(yrs):
    if pd.isna(yrs) or yrs <= 2:
        return "1. Breakthrough Prospect (Yr 1-2)"
    if yrs <= 4:
        return "2. Ascending Trajectory (Yr 3-4)"
    if yrs <= 8:
        return "3. Peak Prime Window (Yr 5-8)"
    if yrs <= 11:
        return "4. Tactical Veteran (Yr 9-11)"
    return "5. Late-Career Closer (Yr 12+)"

latest_lc["lifecycle_stage"] = latest_lc["pro_years"].apply(map_pro_lifecycle)

drop_cols = [c for c in ["age", "mins_per_game", "mpg_velocity", "lifecycle_stage", "debut_year", "match_year", "pro_years", "yoy_trajectory"] if c in profiles.columns]
v4_clean = profiles.drop(columns=drop_cols).merge(latest_lc, on="player_id", how="left")
v4_clean.to_parquet("data/processed/master_player_profiles_v4.parquet", index=False)

print(f"   -> Populated real Pro Lifecycle Stages for {v4_clean['lifecycle_stage'].notna().sum():,} / {len(v4_clean):,} players!")
print(v4_clean["lifecycle_stage"].value_counts().to_string())
