import pandas as pd

df = pd.read_parquet("data/processed/itsrugby_career_curves.parquet")
df["birth_year"] = pd.to_datetime(df["birthdate"], errors="coerce").dt.year
df["age"] = df["year"] - df["birth_year"]
df = df[(df["age"] >= 18) & (df["age"] <= 38) & (df["played"] > 0)].copy()
df["mins_per_game"] = df["min"] / df["played"]

age_curves = df.groupby(["pos", "age"], as_index=False).agg(
    sample_size=("player_id", "count"), avg_mins_per_game=("mins_per_game", "mean")
)
age_curves[age_curves["sample_size"] >= 10].to_parquet("data/processed/position_age_curves.parquet", index=False)

wcs = pd.DataFrame([
    {"unit": "Front Row (1, 2, 3)", "wcs_m_per_min": 118, "collisions_per_80": 38, "aerobic_recovery_idx": 0.72, "recommended_sub_min": 52},
    {"unit": "Second Row (4, 5)", "wcs_m_per_min": 126, "collisions_per_80": 35, "aerobic_recovery_idx": 0.78, "recommended_sub_min": 58},
    {"unit": "Back Row (6, 7, 8)", "wcs_m_per_min": 138, "collisions_per_80": 42, "aerobic_recovery_idx": 0.85, "recommended_sub_min": 62},
    {"unit": "Halfbacks (9, 10)", "wcs_m_per_min": 154, "collisions_per_80": 18, "aerobic_recovery_idx": 0.92, "recommended_sub_min": 66},
    {"unit": "Midfield (12, 13)", "wcs_m_per_min": 146, "collisions_per_80": 28, "aerobic_recovery_idx": 0.88, "recommended_sub_min": 68},
    {"unit": "Back Three (11, 14, 15)", "wcs_m_per_min": 151, "collisions_per_80": 16, "aerobic_recovery_idx": 0.90, "recommended_sub_min": 72},
])
wcs.to_parquet("data/benchmarks/wcs_physiological_benchmarks.parquet", index=False)
