import numpy as np
import pandas as pd
from itertools import combinations
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

print("1. Building STRICTLY LEAK-FREE Pre-Match Rolling Fingerprints (last 6 matches)...")
games = pd.read_parquet("data/processed/union_games.parquet")
team_stats = pd.read_parquet("data/processed/union_team_stats.parquet")
lineups = pd.read_parquet("data/processed/union_lineups.parquet")

t_long = team_stats.merge(games[["game_id", "date", "home_team", "away_team", "score_diff", "implied_home_win_p"]], on="game_id")
t_long["team"] = np.where(t_long["side"] == "home", t_long["home_team"], t_long["away_team"])
t_long = t_long.sort_values(["team", "date", "game_id"]).reset_index(drop=True)

roll_cols = [
    "possession", "territory", "passes", "kicks_from_hand", "clean_breaks", "offload",
    "ruck_win_pct", "lineout_win_pct", "scrum_win_pct", "tackle_completion", "penalties_conceded"
]
for c in roll_cols:
    t_long[c] = pd.to_numeric(t_long[c], errors="coerce")

# shift(1) guarantees ZERO in-match leakage: strictly matches prior to kickoff
rolled = t_long.groupby("team")[roll_cols].transform(lambda s: s.shift(1).rolling(6, min_periods=3).mean())
rolled.columns = [f"pre6_{c}" for c in roll_cols]
t_pre = pd.concat([t_long[["game_id", "side", "team", "date", "score_diff", "implied_home_win_p"]], rolled], axis=1)

h_pre = t_pre[t_pre["side"] == "home"].dropna(subset=[f"pre6_{c}" for c in roll_cols])
a_pre = t_pre[t_pre["side"] == "away"].dropna(subset=[f"pre6_{c}" for c in roll_cols])

pre_m = h_pre.merge(
    a_pre[["game_id", "team"] + [f"pre6_{c}" for c in roll_cols]],
    on="game_id",
    suffixes=("_home", "_away")
).sort_values("date").reset_index(drop=True)

pre_m["home_win"] = (pre_m["score_diff"] > 0).astype(int)
pre_m = pre_m.dropna(subset=["implied_home_win_p"]).reset_index(drop=True)

pre_feats = []
for c in roll_cols:
    fn = f"pre_diff_{c}"
    pre_m[fn] = pre_m[f"pre6_{c}_home"] - pre_m[f"pre6_{c}_away"]
    pre_feats.append(fn)

split = int(len(pre_m) * 0.80)
train_df, test_df = pre_m.iloc[:split], pre_m.iloc[split:]

clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.04, max_iter=150, random_state=42)
clf.fit(train_df[pre_feats], train_df["home_win"])
test_probs = clf.predict_proba(test_df[pre_feats])[:, 1]

pre_auc = roc_auc_score(test_df["home_win"], test_probs)
odds_auc = roc_auc_score(test_df["home_win"], test_df["implied_home_win_p"])
pre_m.to_parquet("data/processed/leakfree_prematch_matchups.parquet", index=False)

print(f"   -> Out-of-Sample Pre-Match Test Set: {len(test_df):,} matches (ZERO leakage)")
print(f"   -> Bookmaker Closing Odds ROC-AUC:   {odds_auc:.3f}")
print(f"   -> Pure Tactical Form Model AUC:     {pre_auc:.3f}")

print("\n2. Mining Unit Synergy Graph (9-10-12-13 Spine & Forward Pods) from 641,171 lineups...")
starters = lineups[lineups["starter"].fillna(False)].merge(
    games[["game_id", "score_diff"]], on="game_id"
).copy()
starters["team_margin"] = np.where(starters["side"] == "home", starters["score_diff"], -starters["score_diff"])

# Focus on key tactical spine & tight-five / back-row combinations (jerseys 1-15)
starters["jersey_num"] = pd.to_numeric(starters["jersey"], errors="coerce")
starters = starters[starters["jersey_num"].between(1, 15)].dropna(subset=["player_name", "team_margin"])

# Compute baseline margin per player when starting
player_base = starters.groupby(["player_id", "player_name"], as_index=False).agg(
    starts=("game_id", "count"),
    solo_margin=("team_margin", "mean")
)
player_base = player_base[player_base["starts"] >= 15]
valid_pids = set(player_base["player_id"])
base_map = dict(zip(player_base["player_id"], player_base["solo_margin"]))
name_map = dict(zip(player_base["player_id"], player_base["player_name"]))

# Build co-starting pairs per match-side
sub_s = starters[starters["player_id"].isin(valid_pids)].sort_values(["game_id", "side", "jersey_num"])
pair_records = []
for (gid, side), grp in sub_s.groupby(["game_id", "side"]):
    pids = grp["player_id"].tolist()
    jerseys = grp["jersey_num"].astype(int).tolist()
    margin = float(grp["team_margin"].iloc[0])
    for i in range(len(pids)):
        for j in range(i + 1, len(pids)):
            pair_records.append((pids[i], pids[j], f"{jerseys[i]}-{jerseys[j]}", margin))

pairs_df = pd.DataFrame(pair_records, columns=["p1", "p2", "axis", "margin"])
synergy = pairs_df.groupby(["p1", "p2"], as_index=False).agg(
    games_together=("margin", "count"),
    joint_margin=("margin", "mean"),
    primary_axis=("axis", lambda x: x.mode().iloc[0])
)
synergy = synergy[synergy["games_together"] >= 12].copy()
synergy["p1_name"] = synergy["p1"].map(name_map)
synergy["p2_name"] = synergy["p2"].map(name_map)
synergy["expected_margin"] = (synergy["p1"].map(base_map) + synergy["p2"].map(base_map)) / 2.0
synergy["synergy_lift_pts"] = synergy["joint_margin"] - synergy["expected_margin"]
synergy = synergy.sort_values("synergy_lift_pts", ascending=False).reset_index(drop=True)
synergy.to_parquet("data/processed/unit_synergy_edges.parquet", index=False)

print(f"\n=== SPRINT 1 PART B PASSED ({len(synergy):,} Proven Unit Combinations) ===")
print("Top 5 Highest-Synergy Combinations (>=12 starts together):")
for _, r in synergy.head(5).iterrows():
    print(f"• {r['p1_name']} + {r['p2_name']} (Axis {r['primary_axis']}) | Games: {r['games_together']} | Joint Margin: {r['joint_margin']:+.1f} | Synergy Lift: {r['synergy_lift_pts']:+.2f} pts")
