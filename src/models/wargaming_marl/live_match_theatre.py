import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from src.models.wargaming_marl.lineup_optimizer import CounterLineupOptimizer
from src.laws_neuro_symbolic.law_rag_and_ref import RefereeBiasSimulator

class RugbyFormationGNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 24):
        super().__init__()
        self.w1, self.w2 = nn.Linear(in_dim, hidden_dim), nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim * 2, 16), nn.SiLU(), nn.Linear(16, 1))
    def forward(self, x, adj):
        h1 = nn.functional.silu(torch.matmul(adj, self.w1(x)))
        h2 = nn.functional.silu(torch.matmul(adj, self.w2(h1)))
        return self.head(torch.cat((h2.mean(dim=1), h2.max(dim=1).values), dim=1))

class LiveMatchTheatreEngine:
    def __init__(self):
        self.players = pd.read_parquet("data/processed/master_player_profiles_v4.parquet")
        self.rosters = pd.read_parquet("data/processed/team_rosters.parquet")
        self.elo = pd.read_parquet("data/processed/team_elo_ratings.parquet")
        self.dna = pd.read_parquet("data/processed/team_latest_tactical_dna.parquet")
        self.gnn_ckpt = torch.load("src/models/archetypes_vae/lineup_gnn.pt", map_location="cpu", weights_only=True)
        for df in (self.players, self.rosters):
            nc, na = df["chaos_apps"].fillna(0.0), df["away_apps"].fillna(0.0)
            df["shrunk_chaos_delta"] = df["open_play_composure_delta"].fillna(0.0) * (nc / (nc + 10.0))
            df["shrunk_away_delta"] = df["open_play_away_delta"].fillna(0.0) * (na / (na + 10.0))

    def build_team_23(self, team_name: str, env_mode: str, bench_fwds: int = 6) -> pd.DataFrame:
        opt = CounterLineupOptimizer()
        sub = self.rosters[self.rosters["team"] == team_name].copy()
        opt.players = sub if len(sub) >= 23 else self.players.copy()
        opt.players["open_play_composure_delta"] = opt.players["shrunk_chaos_delta"]
        opt.players["open_play_away_delta"] = opt.players["shrunk_away_delta"]
        div_t = opt.players["division"].mode().iloc[0] if len(opt.players) > 0 else "Men's Rugby Union"
        cw = 0.90 if env_mode == "Knockout Chaos" else 0.65
        return opt.optimize_23(opt.score_players_for_context(div_t, env_mode, cw), bench_forwards=bench_fwds)

    def score_xv_gnn(self, xv_df: pd.DataFrame) -> float:
        s15 = xv_df.iloc[:15].copy()
        s15["shrunk_chaos"], s15["shrunk_away"] = s15["shrunk_chaos_delta"], s15["shrunk_away_delta"]
        for col in self.gnn_ckpt["node_cols"]:
            s15[col] = s15[col].fillna(0.0) if col in s15.columns else 0.0
        xg = (torch.tensor(s15[self.gnn_ckpt["node_cols"]].values.astype(np.float32)).unsqueeze(0) - self.gnn_ckpt["mean"]) / self.gnn_ckpt["std"]
        gnn_m = RugbyFormationGNN(len(self.gnn_ckpt["node_cols"]), 24)
        gnn_m.load_state_dict(self.gnn_ckpt["state_dict"])
        gnn_m.eval()
        with torch.no_grad():
            return float(gnn_m(xg, self.gnn_ckpt["adj"]).item())

    def find_opponent_loophole(self, opp_xv: pd.DataFrame) -> dict:
        s15 = opp_xv.iloc[:15].copy().reset_index(drop=True)
        # Defensive vulnerability = missed tackles + penalties conceded - chaos composure
        vuln = (
            s15["missed_tackles_per80"].fillna(1.5) * 1.4
            + s15["penalties_conceded_per80"].fillna(0.8) * 1.8
            - s15["shrunk_chaos_delta"].fillna(0.0) * 0.5
        )
        idx = int(vuln.idxmax())
        target = s15.iloc[idx]
        jersey = idx + 1
        channel = "Tight Pillars (1-3)" if jersey <= 3 else ("Lineout / Mid-Ruck (4-8)" if jersey <= 8 else ("10-12 Inside Channel" if jersey in (9, 10, 12) else "Wide Edge / Backfield (11-15)"))
        return {
            "jersey_idx": idx,
            "jersey_num": jersey,
            "player_name": target["player_name"],
            "channel": channel,
            "missed_tackles": round(float(target.get("missed_tackles_per80", 1.8)), 1),
            "penalties": round(float(target.get("penalties_conceded_per80", 0.9)), 1),
            "exploit_call": f"Target #{jersey} {target['player_name']} in {channel} ({target.get('missed_tackles_per80', 1.8):.1f} missed tackles/80)"
        }

if __name__ == "__main__":
    eng = LiveMatchTheatreEngine()
    us = eng.build_team_23("England", "Hostile Away", 6)
    opp = eng.build_team_23("South Africa", "Hostile Away", 6)
    print("England GNN XV:", round(eng.score_xv_gnn(us), 2), "| South Africa GNN XV:", round(eng.score_xv_gnn(opp), 2))
    print("Detected South Africa Loophole:", eng.find_opponent_loophole(opp))
