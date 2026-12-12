import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

torch.manual_seed(42)
np.random.seed(42)

print("1. Computing exact minutes_played & Per-80-Minute rates...")
games = pd.read_parquet("data/processed/union_games.parquet")
team_stats = pd.read_parquet("data/processed/union_team_stats.parquet")
player_stats = pd.read_parquet("data/processed/union_player_stats.parquet")

p = player_stats.copy()
p["sub_in_min"] = pd.to_numeric(p["subbed_in"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
p["sub_out_min"] = pd.to_numeric(p["subbed_out"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
p["is_starter"] = p["starter"].fillna(False).astype(bool)

# Starters start at 0 (default sub_out = 72 if not recorded); bench starts at sub_in (default 58 if played)
start_min = np.where(p["is_starter"], 0.0, p["sub_in_min"].fillna(58.0))
end_min = np.where(p["is_starter"], p["sub_out_min"].fillna(72.0), p["sub_out_min"].fillna(80.0))
p["minutes_played"] = np.clip(end_min - start_min, 0.0, 100.0)

# Exclude unused bench players (0 stats and no sub_in)
stat_cols = [
    "runs", "metres", "clean_breaks", "defenders_beaten", "offload", "passes",
    "kicks_from_hand", "tackles", "missed_tackles", "rucks_won",
    "lineouts_won", "mauls_won", "penalties_conceded", "turnovers_conceded",
    "tries", "try_assists", "penalty_goals", "conversion_goals"
]
for c in stat_cols:
    p[c] = p[c].fillna(0.0)

has_activity = (p[stat_cols].sum(axis=1) > 0) | p["is_starter"] | p["sub_in_min"].notna()
active_p = p[has_activity & (p["minutes_played"] >= 10.0)].copy()
scale_80 = 80.0 / active_p["minutes_played"]

per80_cols = []
for c in stat_cols:
    c80 = f"{c}_per80"
    raw_rate = active_p[c] * scale_80
    active_p[c80] = np.clip(raw_rate, 0.0, np.nanpercentile(raw_rate, 99.5))
    per80_cols.append(c80)

print(f"   -> Normalized {len(active_p):,} active player appearances to Per-80-Minute rates.")

print("2. Learning data-driven Expected Points Added (xPA) weights...")
team_stat_cols = [c for c in stat_cols if c != "try_assists"]
home_ts = team_stats[team_stats["side"] == "home"].copy()
away_ts = team_stats[team_stats["side"] == "away"].copy()
m_df = games[["game_id", "score_diff"]].merge(home_ts, on="game_id").merge(away_ts, on="game_id", suffixes=("_h", "_a"))

diff_cols = []
for c in team_stat_cols:
    dc = f"diff_{c}"
    m_df[dc] = m_df[f"{c}_h"].fillna(0.0) - m_df[f"{c}_a"].fillna(0.0)
    diff_cols.append(dc)

valid_m = m_df.dropna(subset=["score_diff"] + diff_cols)
ridge = RidgeCV(alphas=np.logspace(-1, 4, 30)).fit(valid_m[diff_cols], valid_m["score_diff"])
weights = dict(zip(team_stat_cols, ridge.coef_))
weights["try_assists"] = 0.70 * weights["tries"]

print(f"   -> Learned xPA Weights (R² = {ridge.score(valid_m[diff_cols], valid_m['score_diff']):.3f}):")
for k in ["tries", "clean_breaks", "offload", "tackles", "missed_tackles", "penalties_conceded", "turnovers_conceded"]:
    print(f"      * {k:20s}: {weights[k]:+.3f} pts/action")

active_p["xPA_per80"] = sum(active_p[f"{c}_per80"] * weights[c] for c in stat_cols)

print("3. Retraining Per-80-Min PyTorch VAE & Chaos Composure (ΔP)...")
card_flags = team_stats[["game_id", "side", "has_card"]].rename(columns={"has_card": "team_card_chaos"})
active_p = active_p.merge(card_flags, on=["game_id", "side"], how="left")
active_p["is_chaos"] = ((active_p["is_close_game"] == 1) | (active_p["team_card_chaos"] == 1)).astype(int)

agg = active_p.groupby(["player_id", "player_name"], as_index=False).agg(
    appearances=("game_id", "count"),
    total_minutes=("minutes_played", "sum"),
    primary_jersey=("jersey", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan),
    mean_xPA_per80=("xPA_per80", "mean"),
    **{c80: (c80, "mean") for c80 in per80_cols}
)
agg = agg[agg["total_minutes"] >= 320].reset_index(drop=True)

X_scaled = StandardScaler().fit_transform(agg[per80_cols].values)
X_t = torch.tensor(X_scaled, dtype=torch.float32)

class VAE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU())
        self.mu, self.lv = nn.Linear(16, 6), nn.Linear(16, 6)
        self.dec = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, d))
    def forward(self, x):
        h = self.enc(x)
        mu, lv = self.mu(h), self.lv(h)
        z = mu + torch.randn_like(lv) * torch.exp(0.5 * lv)
        return self.dec(z), mu, lv

vae = VAE(len(per80_cols))
opt = torch.optim.Adam(vae.parameters(), lr=3e-3)
for _ in range(70):
    opt.zero_grad()
    rec, mu, lv = vae(X_t)
    loss = nn.functional.mse_loss(rec, X_t) - 0.025 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
    loss.backward()
    opt.step()

with torch.no_grad():
    Z = vae.mu(vae.enc(X_t)).numpy()

agg["archetype_id"] = KMeans(n_clusters=7, random_state=42, n_init=20).fit_predict(Z)
sil = silhouette_score(Z, agg["archetype_id"])

z_df = pd.DataFrame(X_scaled, columns=stat_cols)
z_df["archetype_id"] = agg["archetype_id"]
arch_names = {c: f"Archetype {c} ({' + '.join(r.sort_values(ascending=False).head(3).index)})" for c, r in z_df.groupby("archetype_id").mean().iterrows()}
agg["archetype_label"] = agg["archetype_id"].map(arch_names)

nc = active_p[active_p["is_chaos"] == 0].groupby("player_id").agg(normal_apps=("game_id", "count"), normal_xPA_per80=("xPA_per80", "mean"))
cc = active_p[active_p["is_chaos"] == 1].groupby("player_id").agg(chaos_apps=("game_id", "count"), chaos_xPA_per80=("xPA_per80", "mean"))
comp = nc.join(cc, how="inner")
comp = comp[(comp["normal_apps"] >= 5) & (comp["chaos_apps"] >= 5)].copy()
comp["composure_delta_xPA"] = comp["chaos_xPA_per80"] - comp["normal_xPA_per80"]

agg = agg.merge(comp.reset_index(), on="player_id", how="left")
agg.to_parquet("data/processed/master_player_profiles_v2.parquet", index=False)

print(f"\n=== PART A PASSED (Per-80 Silhouette: {sil:.3f} | {len(agg):,} Players) ===")
for c, lbl in arch_names.items():
    sub = agg[agg["archetype_id"] == c]
    jerseys = sub["primary_jersey"].dropna().astype(int).value_counts().head(3).to_dict()
    ex = sub.sort_values("total_minutes", ascending=False)["player_name"].head(3).tolist()
    print(f"• {lbl} | Jerseys: {jerseys} | {ex}")
