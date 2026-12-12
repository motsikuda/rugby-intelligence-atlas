import sys, os
sys.path.append(os.path.abspath("."))
import joblib, numpy as np, pandas as pd, plotly.graph_objects as go, plotly.express as px, streamlit as st, torch, torch.nn as nn
from src.laws_neuro_symbolic.law_engine import TacticalAction, WorldRugbyLawVerifier
from src.laws_neuro_symbolic.law_rag_and_ref import WorldRugbyLawRAG, RefereeBiasSimulator
from src.models.spatial_cv.local_video_tracker import process_rugby_video
from src.models.wargaming_marl.lineup_optimizer import CounterLineupOptimizer

st.set_page_config(page_title="Rugby Intelligence Atlas | Unified 15s Decision OS", layout="wide")

class SmoothCounterfactualEnsemble:
    def __init__(self, gb, lr): self.gb, self.lr = gb, lr
    def predict_proba(self, X): return 0.55 * self.gb.predict_proba(X) + 0.45 * self.lr.predict_proba(X)

class SmoothMarginEnsemble:
    def __init__(self, gb, rg): self.gb, self.rg = gb, rg
    def predict(self, X): return 0.55 * self.gb.predict(X) + 0.45 * self.rg.predict(X)

class RugbyFormationGNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 24):
        super().__init__()
        self.w1, self.w2 = nn.Linear(in_dim, hidden_dim), nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim * 2, 16), nn.SiLU(), nn.Linear(16, 1))
    def forward(self, x, adj):
        h1 = nn.functional.silu(torch.matmul(adj, self.w1(x)))
        h2 = nn.functional.silu(torch.matmul(adj, self.w2(h1)))
        return self.head(torch.cat((h2.mean(dim=1), h2.max(dim=1).values), dim=1))

@st.cache_data
def load_assets():
    players = pd.read_parquet("data/processed/master_player_profiles_v4.parquet")
    rosters = pd.read_parquet("data/processed/team_rosters.parquet")
    elo = pd.read_parquet("data/processed/team_elo_ratings.parquet")
    dna = pd.read_parquet("data/processed/team_latest_tactical_dna.parquet")
    cf_bundle = joblib.load("src/models/wargaming_marl/counterfactual_models.joblib")
    gnn_ckpt = torch.load("src/models/archetypes_vae/lineup_gnn.pt", map_location="cpu", weights_only=True)
    for df in (players, rosters):
        nc, na = df["chaos_apps"].fillna(0.0), df["away_apps"].fillna(0.0)
        df["shrunk_chaos_delta"] = df["open_play_composure_delta"].fillna(0.0) * (nc / (nc + 10.0))
        df["shrunk_away_delta"] = df["open_play_away_delta"].fillna(0.0) * (na / (na + 10.0))
    return rosters, elo, dna, cf_bundle, gnn_ckpt

rosters, elo, dna, cf_bundle, gnn_ckpt = load_assets()
st.title("Rugby Intelligence Atlas — Unified 15s Command & Wargaming OS")
teams = sorted(set(dna["team"]).intersection(set(rosters.groupby("team").filter(lambda g: len(g) >= 25)["team"])))
g1, g2, g3, g4, g5 = st.columns((1.1, 1.1, 1.1, 1.4, 0.8))
t_us = g1.selectbox("Our Squad:", teams, index=teams.index("England") if "England" in teams else 0, key="g_us")
t_opp = g2.selectbox("Opponent Squad:", teams, index=teams.index("South Africa") if "South Africa" in teams else 1, key="g_opp")
env_mode = g3.selectbox("Venue & Weather:", ("Hostile Away", "High-Wind Storm", "Knockout Chaos", "Standard Home"), key="g_env")
ref_mode = g4.selectbox("Referee Profile:", list(RefereeBiasSimulator.PROFILES.keys()), key="g_ref")
bench_fwds = g5.selectbox("Bench Split:", (6, 5, 7), format_func=lambda x: f"{x}-{8-x}", key="g_bf")

opt = CounterLineupOptimizer()
opt.players = rosters[rosters["team"] == t_us].copy()
opt.players["open_play_composure_delta"], opt.players["open_play_away_delta"] = opt.players["shrunk_chaos_delta"], opt.players["shrunk_away_delta"]
div_t = opt.players["division"].mode().iloc[0] if len(opt.players) > 0 else "Men's Rugby Union"
squad = opt.optimize_23(opt.score_players_for_context(div_t, env_mode, 0.90 if env_mode == "Knockout Chaos" else 0.65), bench_forwards=bench_fwds)

s15 = squad.iloc[:15].copy()
s15["shrunk_chaos"], s15["shrunk_away"] = s15["shrunk_chaos_delta"], s15["shrunk_away_delta"]
for col in gnn_ckpt["node_cols"]:
    s15[col] = s15[col].fillna(0.0) if col in s15.columns else 0.0
xg = (torch.tensor(s15[gnn_ckpt["node_cols"]].values.astype(np.float32)).unsqueeze(0) - gnn_ckpt["mean"]) / gnn_ckpt["std"]
gnn_m = RugbyFormationGNN(len(gnn_ckpt["node_cols"]), 24)
gnn_m.load_state_dict(gnn_ckpt["state_dict"]); gnn_m.eval()
with torch.no_grad(): gnn_xv_margin = float(gnn_m(xg, gnn_ckpt["adj"]).item())

u_row, o_row = dna[dna["team"] == t_us].iloc[0], dna[dna["team"] == t_opp].iloc[0]
ref_eval = RefereeBiasSimulator().evaluate(ref_mode, float(u_row["dna_penalties_conceded"]))
elo_gap = dict(zip(elo["team"], elo["current_elo"])).get(t_us, 1500.0) - dict(zip(elo["team"], elo["current_elo"])).get(t_opp, 1500.0)
ws1, ws2, ws3 = st.tabs(("1. Unified Match Wargamer & Law Intel", "2. Visual XV Pitch, Lifecycle & WCS Load", "3. Broadcast Film (YOLOv8) & Live Co-Pilot"))
with ws1:
    left, right = st.columns((1.35, 1))
    with left:
        c1, c2, c3 = st.columns(3)
        k_s = c1.slider("Kicks Shift (%):", -30, 50, 15, key="w_k")
        p_s = c2.slider("Tempo Shift (%):", -30, 50, 15, key="w_p")
        pen_s = c3.slider("Penalties Shift (%):", -40, 20, -15, key="w_pen")
        def build_X(km, pm, penm):
            r = {"pre_elo_diff": elo_gap}
            for col in cf_bundle["dna_cols"]:
                v = float(u_row[f"dna_{col}"]) * (km if col == "kicks_from_hand" else (pm if col == "passes" else (penm if col == "penalties_conceded" else 1.0)))
                r[f"dna_{col}_us"], r[f"dna_{col}_opp"] = v, float(o_row[f"dna_{col}"])
            r["inter_kick_vs_lineout"] = r["dna_kicks_from_hand_us"] * (1.0 - r["dna_lineout_win_pct_opp"])
            r["inter_ruck_vs_tackle"] = r["dna_ruck_win_pct_us"] * (1.0 - r["dna_tackle_completion_opp"])
            r["inter_maul_vs_pen"] = r["dna_mauls_total_us"] * r["dna_penalties_conceded_opp"]
            r["inter_tempo_vs_fitness"] = r["dna_passes_us"] * (1.0 - r["dna_possession_opp"] / 100.0)
            return pd.DataFrame((r,))[cf_bundle["feature_cols"]]
        m_base = float(cf_bundle["margin_model"].predict(build_X(1.0, 1.0, 1.0))[0])
        m_cf = float(cf_bundle["margin_model"].predict(build_X(1 + k_s / 100.0, 1 + p_s / 100.0, 1 + pen_s / 100.0))[0])
        ref_adj = (10.5 - ref_eval["projected_penalties"]) * 0.45
        env_adj = -3.5 if env_mode == "Hostile Away" else (-1.5 if env_mode == "High-Wind Storm" else 0.0)
        u_margin = m_cf + (0.25 * gnn_xv_margin) + ref_adj + env_adj
        u_win = float(1.0 / (1.0 + np.exp(-u_margin / 8.5)))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Unified Win Prob", f"{u_win*100:.1f}%", delta=f"{(u_margin - m_base):+.1f} pts vs Base")
        m2.metric("Projected Margin", f"{u_margin:+.1f} pts")
        m3.metric("PyTorch GNN XV", f"{gnn_xv_margin:+.2f} pts")
        m4.metric("Ref Penalty Impact", f"{ref_adj:+.1f} pts", delta=f"{ref_eval['projected_penalties']} est. pens")
        ex1, ex2, ex3 = st.columns(3)
        ex1.info(f"**Set-Piece:** {t_opp} lineout is **{o_row['dna_lineout_win_pct']*100:.1f}%** — target 50:22 corridors.")
        ex2.info(f"**Breakdown:** Ref allows **{ref_eval['jackal_window_sec']}s** jackal — {ref_eval['advice']}")
        ex3.info(f"**Bench:** **{bench_fwds}-{8-bench_fwds}** split for **{env_mode}** (Chaos Δ: **{squad['shrunk_chaos_delta'].mean():+.2f}**).")
        st.plotly_chart(px.histogram(np.random.default_rng(42).normal(u_margin, 11.8, 1000), nbins=30, title=f"Unified 1,000-Match Simulation: {t_us} vs {t_opp}"), width="stretch")
    with right:
        law_q = st.text_input("Search Official World Rugby Laws:", "Can we kick a 50:22 after passing back into our own half?", key="w1_lq")
        if law_q: st.dataframe(WorldRugbyLawRAG().query(law_q, top_k=2)[["law", "text", "relevance_score"]], width="stretch")
        ok, _ = WorldRugbyLawVerifier().verify_action(TacticalAction(action_type="kick_50_22", origin_zone="own_half", bench_forwards=bench_fwds, bench_backs=8 - bench_fwds))
        if ok: st.success(f"Law 3 Verified: {bench_fwds}-{8-bench_fwds} Matchday Squad Compliant.")

with ws2:
    f1, f2 = st.columns((1.15, 1))
    with f1:
        px_v = (52, 52, 52, 48, 48, 45, 45, 43, 40, 34, 31, 29, 26, 26, 16)
        py_v = (42, 35, 28, 39, 31, 46, 24, 35, 35, 28, 62, 21, 14, 6, 35)
        fig_xv = go.Figure()
        fig_xv.add_shape(type="rect", x0=0, y0=0, x1=100, y1=70, fillcolor="rgba(34, 115, 42, 0.85)", line=dict(color="white", width=2))
        for lx in (22, 50, 78): fig_xv.add_vline(x=lx, line_color="white", line_dash="dash", opacity=0.7)
        lbls = tuple(f"#{i+1} {r['player_name']} ({r['open_play_xPA_per80']:+.1f})" for i, (_, r) in enumerate(s15.iterrows()))
        fig_xv.add_trace(go.Scatter(x=px_v, y=py_v, mode="markers+text", text=lbls, textposition="top center", textfont=dict(color="white", size=10), marker=dict(size=16, color="gold", line=dict(color="black", width=2))))
        fig_xv.update_layout(title=f"{t_us} Starting XV Spatial Blueprint", xaxis_range=(0, 100), yaxis_range=(0, 70), height=460, showlegend=False)
        st.plotly_chart(fig_xv, width="stretch")
    with f2:
        mins = np.arange(0, 81, 5)
        ddf = pd.DataFrame({"Minute": np.tile(mins, 4), "Unit": np.repeat(("Front Row", "Back Row", "Halfbacks", "Outside Backs"), len(mins)), "Conditioning_Pct": np.concatenate((np.clip(100 - 0.55*mins - 0.004*mins**2, 35, 100), np.clip(100 - 0.42*mins - 0.003*mins**2, 45, 100), np.clip(100 - 0.32*mins - 0.002*mins**2, 55, 100), np.clip(100 - 0.28*mins - 0.002*mins**2, 60, 100)))})
        fig_w = px.line(ddf, x="Minute", y="Conditioning_Pct", color="Unit", title="WCS Ball-in-Play Stamina Decay")
        fig_w.add_hline(y=65, line_dash="dash", line_color="red", annotation_text="WCS Sub Trigger (65%)")
        st.plotly_chart(fig_w, width="stretch")
    cols = [c for c in ("assigned_slot", "player_name", "archetype_label", "open_play_xPA_per80", "shrunk_chaos_delta", "shrunk_away_delta", "lifecycle_stage") if c in squad.columns]
    st.dataframe(squad[cols], width="stretch", height=340)

with ws3:
    v1, v2 = st.columns((1.1, 1))
    with v1:
        up_vid = st.file_uploader("Upload Any Rugby Match Clip (.mp4 / .webm / .mov) for YOLOv8 Tracking:", type=("mp4", "webm", "mov"), key="ws3_up")
        if up_vid is not None:
            with open("data/raw/uploaded_clip.mp4", "wb") as vf: vf.write(up_vid.read())
            with st.spinner("Running YOLOv8 + ByteTrack + Pitch Homography..."): process_rugby_video("data/raw/uploaded_clip.mp4")
        if os.path.exists("data/processed/annotated_rugby_clip.mp4"): st.video("data/processed/annotated_rugby_clip.mp4")
    with v2:
        live_min = st.slider("Live Match Minute:", 1, 80, 58, key="ws3_min")
        live_mar = st.slider("Live Score Margin:", -28, 28, -3, key="ws3_mar")
        live_crd = st.selectbox("Numerical State:", ("15 vs 15", "14 vs 15 (Us Sin-Bin)", "15 vs 14 (Opp Sin-Bin)"), key="ws3_crd")
        if "14 vs 15" in live_crd: st.warning("14-MAN PROTOCOL: 13-man hybrid drift; kick 50:22s to burn sin-bin clock.")
        elif "15 vs 14" in live_crd: st.success("MAN-ADVANTAGE OVERLOAD: 1-3-3-1 quick-ruck (<2.5s) targeting vacant wide channel.")
        elif live_min >= 68 and abs(live_mar) <= 7: st.error("CHAMPIONSHIP MINUTES: Deploy Chaos Closers; zero offloads; set 3-pt drop-goal pocket.")
        else: st.info(f"MINUTE {live_min} PLAN: Target {t_opp} lineout ({o_row['dna_lineout_win_pct']*100:.0f}%) & enforce {ref_eval['jackal_window_sec']}s breakdown discipline.")
        if live_min >= 52: st.dataframe(squad.iloc[15:][["assigned_slot", "player_name", "open_play_xPA_per80", "shrunk_chaos_delta"]], width="stretch", height=240)
        else: st.caption("Starters above 65% WCS conditioning threshold — holding bench until Minute 52–58 window.")
