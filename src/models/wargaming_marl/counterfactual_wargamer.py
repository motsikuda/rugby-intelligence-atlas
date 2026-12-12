import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, mean_absolute_error

games = pd.read_parquet("data/processed/union_games.parquet").sort_values(["date", "game_id"]).reset_index(drop=True)
team_stats = pd.read_parquet("data/processed/union_team_stats.parquet")
elo_board = pd.read_parquet("data/processed/team_elo_ratings.parquet")

elo_dict = {}
home_elos, away_elos = [], []
for _, row in games.iterrows():
    ht, at = row["home_team"], row["away_team"]
    he, ae = elo_dict.get(ht, 1500.0), elo_dict.get(at, 1500.0)
    home_elos.append(he); away_elos.append(ae)
    if pd.notna(row["score_diff"]):
        exp_h = 1.0 / (1.0 + 10.0 ** ((ae - (he + 55.0)) / 400.0))
        act_h = 1.0 if row["score_diff"] > 0 else (0.5 if row["score_diff"] == 0 else 0.0)
        shift = 24.0 * (np.log(abs(row["score_diff"]) + 1.0) * 0.75 + 0.5) * (act_h - exp_h)
        elo_dict[ht] = he + shift; elo_dict[at] = ae - shift

games["pre_elo_diff"] = np.array(home_elos) - np.array(away_elos)
t_long = team_stats.merge(games[["game_id", "date", "home_team", "away_team", "score_diff", "pre_elo_diff"]], on="game_id")
t_long["team"] = np.where(t_long["side"] == "home", t_long["home_team"], t_long["away_team"])
t_long = t_long.sort_values(["team", "date", "game_id"]).reset_index(drop=True)

dna_cols = ["possession", "territory", "passes", "kicks_from_hand", "clean_breaks", "offload", "ruck_win_pct", "lineout_win_pct", "scrum_win_pct", "tackle_completion", "penalties_conceded", "mauls_total"]
for c in dna_cols: t_long[c] = pd.to_numeric(t_long[c], errors="coerce")

rolled = t_long.groupby("team")[dna_cols].transform(lambda s: s.shift(1).rolling(8, min_periods=3).mean())
rolled.columns = [f"dna_{c}" for c in dna_cols]
t_dna = pd.concat([t_long[["game_id", "side", "team", "date", "score_diff", "pre_elo_diff"]], rolled], axis=1)

h_d = t_dna[t_dna["side"] == "home"].dropna(subset=[f"dna_{c}" for c in dna_cols])
a_d = t_dna[t_dna["side"] == "away"].dropna(subset=[f"dna_{c}" for c in dna_cols])
ds = h_d.merge(a_d[["game_id"] + [f"dna_{c}" for c in dna_cols]], on="game_id", suffixes=("_us", "_opp")).sort_values("date").reset_index(drop=True)
ds["home_win"] = (ds["score_diff"] > 0).astype(int)

ds["inter_kick_vs_lineout"] = ds["dna_kicks_from_hand_us"] * (1.0 - ds["dna_lineout_win_pct_opp"])
ds["inter_ruck_vs_tackle"] = ds["dna_ruck_win_pct_us"] * (1.0 - ds["dna_tackle_completion_opp"])
ds["inter_maul_vs_pen"] = ds["dna_mauls_total_us"] * ds["dna_penalties_conceded_opp"]
ds["inter_tempo_vs_fitness"] = ds["dna_passes_us"] * (1.0 - ds["dna_possession_opp"] / 100.0)

f_cols = ["pre_elo_diff"] + [f"dna_{c}_us" for c in dna_cols] + [f"dna_{c}_opp" for c in dna_cols] + ["inter_kick_vs_lineout", "inter_ruck_vs_tackle", "inter_maul_vs_pen", "inter_tempo_vs_fitness"]
split = int(len(ds) * 0.80)
tr, te = ds.iloc[:split], ds.iloc[split:]

# Hybrid Ensemble: Gradient Boosting + Smooth Continuous Linear/Logistic Surface
gb_w = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, max_iter=200, random_state=42).fit(tr[f_cols], tr["home_win"])
lr_w = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500)).fit(tr[f_cols], tr["home_win"])

gb_m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.03, max_iter=200, random_state=42).fit(tr[f_cols], tr["score_diff"])
rg_m = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(tr[f_cols], tr["score_diff"])

class SmoothCounterfactualEnsemble:
    def __init__(self, gb, lr): self.gb, self.lr = gb, lr
    def predict_proba(self, X):
        return 0.55 * self.gb.predict_proba(X) + 0.45 * self.lr.predict_proba(X)

class SmoothMarginEnsemble:
    def __init__(self, gb, rg): self.gb, self.rg = gb, rg
    def predict(self, X):
        return 0.55 * self.gb.predict(X) + 0.45 * self.rg.predict(X)

win_ens = SmoothCounterfactualEnsemble(gb_w, lr_w)
mar_ens = SmoothMarginEnsemble(gb_m, rg_m)

print(f"Smooth Counterfactual Ensemble Out-of-Sample AUC: {roc_auc_score(te['home_win'], win_ens.predict_proba(te[f_cols])[:, 1]):.3f} | MAE: {mean_absolute_error(te['score_diff'], mar_ens.predict(te[f_cols])):.2f} pts")
joblib.dump({"win_model": win_ens, "margin_model": mar_ens, "feature_cols": f_cols, "dna_cols": dna_cols}, "src/models/wargaming_marl/counterfactual_models.joblib")
