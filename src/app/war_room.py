import sys, os
sys.path.append(os.path.abspath("."))
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import torch
import torch.nn as nn

from src.laws_neuro_symbolic.law_engine import TacticalAction, WorldRugbyLawVerifier
from src.models.spatial_cv.pitch_control_engine import RugbyPitchControlEngine
from src.models.spatial_cv.set_piece_and_kicking_chess import SetPieceAndKickingEngine
from src.models.wargaming_marl.lineup_optimizer import CounterLineupOptimizer

st.set_page_config(page_title="Rugby Intelligence Atlas | 15s Decision OS", layout="wide")

class RugbyFormationGNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 24):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Sequential(nn.Linear(hidden_dim * 2, 16), nn.SiLU(), nn.Linear(16, 1))
    def forward(self, x, adj):
        h1 = nn.functional.silu(torch.matmul(adj, self.w1(x)))
        h2 = nn.functional.silu(torch.matmul(adj, self.w2(h1)))
        return self.head(torch.cat([h2.mean(dim=1), h2.max(dim=1).values], dim=1))

@st.cache_data
def load_assets():
    players = pd.read_parquet("data/processed/master_player_profiles_v4.parquet")
    rosters = pd.read_parquet("data/processed/team_rosters.parquet")
    synergy = pd.read_parquet("data/processed/unit_synergy_edges.parquet")
    elo = pd.read_parquet("data/processed/team_elo_ratings.parquet")
    dna = pd.read_parquet("data/processed/team_latest_tactical_dna.parquet")
    age_curves = pd.read_parquet("data/processed/position_age_curves.parquet")
    wcs = pd.read_parquet("data/benchmarks/wcs_physiological_benchmarks.parquet")
    cf_bundle = joblib.load("src/models/wargaming_marl/counterfactual_models.joblib")
    gnn_ckpt = torch.load("src/models/archetypes_vae/lineup_gnn.pt", map_location="cpu", weights_only=True)
    for df in (players, rosters):
        nc = df["chaos_apps"].fillna(0.0)
        df["shrunk_chaos_delta"] = df["open_play_composure_delta"].fillna(0.0) * (nc / (nc + 10.0))
        na = df["away_apps"].fillna(0.0)
        df["shrunk_away_delta"] = df["open_play_away_delta"].fillna(0.0) * (na / (na + 10.0))
    return players, rosters, synergy, elo, dna, age_curves, wcs, cf_bundle, gnn_ckpt

players, rosters, synergy, elo, dna, age_curves, wcs, cf_bundle, gnn_ckpt = load_assets()
st.title("Rugby Intelligence Atlas — 15s Deep Learning, Tactical & Spatial OS")
st.caption("Powered by trained Elo-Interaction Wargamer (0.737 AUC), PyTorch 15-Player Formation GNN, Neuro-Symbolic Laws & 15v15 Ghosting Physics")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs((
    "1. ML Counterfactual Wargamer", "2. GNN 23-Man Lineup Solver",
    "3. Live Match Co-Pilot", "4. Lifecycle, Environment & Chaos",
    "5. 15v15 Ghosting & 50:22 Physics", "6. WCS Fitness & Career Curves"
))

with tab1:
    c1, c2 = st.columns((1.35, 1))
    with c1:
        st.subheader("Trained Elo + Tactical DNA Counterfactual Simulator")
        valid_dna_teams = sorted(dna["team"].unique())
        ih = valid_dna_teams.index("England") if "England" in valid_dna_teams else 0
        ia = valid_dna_teams.index("South Africa") if "South Africa" in valid_dna_teams else min(1, len(valid_dna_teams)-1)
        tc1, tc2 = st.columns(2)
        t_us = tc1.selectbox("Our Team:", valid_dna_teams, index=ih, key="cf_us")
        t_opp = tc2.selectbox("Opponent Team:", valid_dna_teams, index=ia, key="cf_opp")

        sc1, sc2, sc3 = st.columns(3)
        kick_shift = sc1.slider("Tactical Kicks Shift (%):", -30, 50, 15, key="cf_k")
        pass_shift = sc2.slider("Pass / Tempo Shift (%):", -30, 50, 10, key="cf_p")
        pen_shift = sc3.slider("Penalty Discipline Shift (%):", -40, 20, -15, key="cf_pen")

        elo_map = dict(zip(elo["team"], elo["current_elo"]))
        u_row = dna[dna["team"] == t_us].iloc[0]
        o_row = dna[dna["team"] == t_opp].iloc[0]

        def build_feat_row(k_mult=1.0, p_mult=1.0, pen_mult=1.0):
            r = {"pre_elo_diff": elo_map.get(t_us, 1500.0) - elo_map.get(t_opp, 1500.0)}
            for col in cf_bundle["dna_cols"]:
                val_u = float(u_row[f"dna_{col}"])
                if col == "kicks_from_hand": val_u *= k_mult
                elif col == "passes": val_u *= p_mult
                elif col == "penalties_conceded": val_u *= pen_mult
                r[f"dna_{col}_us"] = val_u
                r[f"dna_{col}_opp"] = float(o_row[f"dna_{col}"])
            r["inter_kick_vs_lineout"] = r["dna_kicks_from_hand_us"] * (1.0 - r["dna_lineout_win_pct_opp"])
            r["inter_ruck_vs_tackle"] = r["dna_ruck_win_pct_us"] * (1.0 - r["dna_tackle_completion_opp"])
            r["inter_maul_vs_pen"] = r["dna_mauls_total_us"] * r["dna_penalties_conceded_opp"]
            r["inter_tempo_vs_fitness"] = r["dna_passes_us"] * (1.0 - r["dna_possession_opp"] / 100.0)
            return pd.DataFrame([r])[cf_bundle["feature_cols"]]

        X_base = build_feat_row(1.0, 1.0, 1.0)
        X_cf = build_feat_row(1.0 + kick_shift/100.0, 1.0 + pass_shift/100.0, 1.0 + pen_shift/100.0)

        p_base = float(cf_bundle["win_model"].predict_proba(X_base)[0, 1])
        p_cf = float(cf_bundle["win_model"].predict_proba(X_cf)[0, 1])
        m_cf = float(cf_bundle["margin_model"].predict(X_cf)[0])

        k1, k2, k3 = st.columns(3)
        k1.metric("ML Win Probability", f"{p_cf*100:.1f}%", delta=f"{(p_cf - p_base)*100:+.1f}% vs Baseline DNA")
        k2.metric("ML Projected Margin", f"{m_cf:+.1f} pts")
        k3.metric("Pre-Match Elo Gap", f"{elo_map.get(t_us, 1500.0) - elo_map.get(t_opp, 1500.0):+.0f} Elo")

        sims = np.random.default_rng(42).normal(loc=m_cf, scale=12.3, size=1000)
        st.plotly_chart(px.histogram(sims, nbins=30, title=f"Trained ML Counterfactual Score Distribution: {t_us} vs {t_opp}"), width="stretch")

    with c2:
        st.subheader("Neuro-Symbolic World Rugby Law Verifier")
        act = st.selectbox("Proposed Tactical Play:", ("kick_50_22", "counter_ruck", "lineout_maul", "drop_goal"), key="l_act")
        zone = st.selectbox("Origin Pitch Zone:", ("own_22", "own_half", "opp_half", "opp_22"), key="l_zone")
        pb = st.checkbox("Passed/carried back into own half before kick?", False, key="l_pb")
        bnc = st.checkbox("Kick bounced in field of play before touch?", True, key="l_bnc")
        gt = st.checkbox("Arriving players entered through ruck gate?", True, key="l_gt")
        bf = st.slider("Bench Forwards (Bomb Squad Split)", 4, 7, 6, key="l_bf")
        ok, errs = WorldRugbyLawVerifier().verify_action(TacticalAction(
            action_type=act, origin_zone=zone, passed_back_into_half=pb,
            ball_bounced_in_field=bnc, entered_through_gate=gt, bench_forwards=bf, bench_backs=8-bf
        ))
        if ok: st.success(f"LAW-COMPLIANT: Play verified & {bf}-{8-bf} bench split legal under Law 3.")
        else:
            for e in errs: st.error(e)
with tab2:
    st.subheader("PyTorch Formation GNN + 23-Man Counter-Lineup Solver")
    valid_teams = sorted(rosters.groupby("team").filter(lambda g: len(g) >= 25)["team"].unique())
    idx = valid_teams.index("England") + 1 if "England" in valid_teams else 0
    m1, m2, m3, m4 = st.columns(4)
    my_team = m1.selectbox("Squad Pool:", ["All World Players"] + valid_teams, index=idx, key="s_team")
    env_choice = m2.selectbox("Match Environment:", ("Hostile Away", "High-Wind Storm", "Knockout Chaos", "Standard Home"), key="s_env")
    chaos_w = m3.slider("Chaos Composure Weight:", 0.0, 1.5, 0.70, 0.05, key="s_cw")
    split_fwd = m4.selectbox("Bench Split:", (6, 5, 7), format_func=lambda x: f"{x}-{8-x}", key="s_bf")

    opt = CounterLineupOptimizer()
    if my_team != "All World Players": opt.players = rosters[rosters["team"] == my_team].copy()
    opt.players["open_play_composure_delta"] = opt.players["shrunk_chaos_delta"]
    opt.players["open_play_away_delta"] = opt.players["shrunk_away_delta"]
    div_t = opt.players["division"].mode().iloc[0] if len(opt.players) > 0 else "Men's Rugby Union"
    squad = opt.optimize_23(opt.score_players_for_context(div_t, env_choice, chaos_w), bench_forwards=split_fwd)
    st.session_state["active_squad"] = squad

    # Run live PyTorch 15-Player Formation GNN forward pass on the selected Starting XV
    starters_15 = squad.iloc[:15].copy()
    starters_15["shrunk_chaos"] = starters_15["shrunk_chaos_delta"]
    starters_15["shrunk_away"] = starters_15["shrunk_away_delta"]
    for col in gnn_ckpt["node_cols"]:
        if col not in starters_15.columns: starters_15[col] = 0.0
        starters_15[col] = starters_15[col].fillna(0.0)
    x_g = torch.tensor(starters_15[gnn_ckpt["node_cols"]].values.astype(np.float32)).unsqueeze(0)
    x_g_norm = (x_g - gnn_ckpt["mean"]) / gnn_ckpt["std"]
    gnn_model = RugbyFormationGNN(len(gnn_ckpt["node_cols"]), 24)
    gnn_model.load_state_dict(gnn_ckpt["state_dict"])
    gnn_model.eval()
    with torch.no_grad():
        gnn_pred_margin = float(gnn_model(x_g_norm, gnn_ckpt["adj"]).item())

    g1, g2, g3 = st.columns(3)
    g1.metric("PyTorch GNN Predicted XV Margin", f"{gnn_pred_margin:+.2f} pts")
    g2.metric("Squad Open-Play xPA/80", f"{squad['open_play_xPA_per80'].sum():+.1f}")
    g3.metric("Avg Chaos Composure Δ", f"{squad['shrunk_chaos_delta'].mean():+.2f}")

    cols = [c for c in ("assigned_slot", "player_name", "archetype_label", "open_play_xPA_per80", "shrunk_chaos_delta", "shrunk_away_delta", "lifecycle_stage") if c in squad.columns]
    st.dataframe(squad[cols], width="stretch", height=520)

with tab3:
    st.subheader("Live Match Co-Pilot & Substitution Trigger Engine")
    lc1, lc2 = st.columns((1, 1.5))
    minute = lc1.slider("Match Clock (Minute):", 1, 80, 62, key="c_min")
    margin = lc1.slider("Score Margin:", -28, 28, -4, key="c_mar")
    card = lc1.selectbox("Card State:", ("15 vs 15", "14 vs 15 (Us)", "15 vs 14 (Opp)"), key="c_crd")
    w_live = lc1.selectbox("Weather:", ("Dry / Fast Track", "Storm / High Wind"), key="c_wth")
    with lc2:
        if "14 vs 15" in card: st.warning("14-MAN PROTOCOL: Drop blindside winger into 13-man hybrid drift-blitz; kick 50:22s to burn sin-bin clock.")
        elif "15 vs 14" in card: st.success("MAN-ADVANTAGE OVERLOAD: Run 1-3-3-1 quick-ruck (<2.5s) tempo targeting vacant wide channel.")
        elif minute >= 68 and abs(margin) <= 7: st.error("CHAMPIONSHIP MINUTES: Deploy low-penalty 'Chaos Closers'; zero offloads; set 3-pt drop-goal pocket.")
        elif w_live != "Dry / Fast Track": st.info("STORM PROTOCOL: Contestable box-kicks + driving lineout mauls.")
        else: st.success("STANDARD ATTACKING SHAPE: Dual-axis 10-12 flat distribution.")
        if "active_squad" in st.session_state and minute >= 50:
            st.dataframe(st.session_state["active_squad"].iloc[15:][["assigned_slot", "player_name", "open_play_xPA_per80", "shrunk_chaos_delta"]], width="stretch")

with tab4:
    st.subheader("Player Performance Across Environments, Chaos & Career Lifecycles")
    f1, f2 = st.columns(2)
    div_f = f1.selectbox("Division:", ("Men's Rugby Union", "Women's Rugby Union"), key="e_div")
    lc_f = f2.selectbox("Lifecycle Stage:", ["All"] + sorted(players["lifecycle_stage"].dropna().unique().tolist()), key="e_lc")
    sub_p = players[(players["division"] == div_f) & (players["total_minutes"] >= 1000)]
    if lc_f != "All": sub_p = sub_p[sub_p["lifecycle_stage"] == lc_f]
    st.plotly_chart(px.scatter(sub_p, x="shrunk_away_delta", y="shrunk_chaos_delta", color="lifecycle_stage", hover_name="player_name", title="Away Resilience vs Chaos Composure"), width="stretch")
    st.dataframe(synergy[["p1_name", "p2_name", "primary_axis", "games_together", "joint_margin", "synergy_lift_pts"]].head(15), width="stretch")

with tab5:
    st.subheader("15v15 Defensive Ghosting + Set-Piece & Wind-Vector 50:22 Physics")
    p1, p2 = st.columns((1, 2))
    scheme = p1.radio("Defensive System:", ("blitz", "drift"), key="p_sch")
    rx = p1.slider("Ruck X (m):", 20, 48, 38, key="p_rx")
    ry = p1.slider("Ruck Y (m):", 15, 55, 45, key="p_ry")
    w_spd = p1.slider("Wind Speed (m/s):", 0, 15, 5, key="p_ws")
    w_dir = p1.selectbox("Wind Direction:", ("Tailwind", "Headwind", "Crosswind (L->R)"), key="p_wd")

    sim = RugbyPitchControlEngine().simulate_15v15_with_ghosting(scheme, float(rx), float(ry))
    k_sim = SetPieceAndKickingEngine().simulate_50_22_kick(float(rx - 5), float(ry + 6), 28.5, 33.0, float(w_spd), w_dir)
    p1.metric("50:22 Kick Result", "SUCCESS (Lineout Won)" if k_sim["is_50_22_success"] else k_sim["reason"])
    p1.metric("50:22 Backfield Vulnerability", f"{sim['open_5022_score']:.3f}")

    fig_p = go.Figure(go.Heatmap(x=sim["grid_x"][0], y=sim["grid_y"][:, 0], z=sim["pitch_control"], colorscale="RdBu", zmin=0, zmax=1))
    for lx in (22, 50, 78): fig_p.add_vline(x=lx, line_color="white", line_dash="dash")
    fig_p.add_vline(x=rx, line_color="yellow", line_width=2)
    fig_p.add_trace(go.Scatter(x=sim["att_coords"][:, 0], y=sim["att_coords"][:, 1], mode="markers", marker=dict(size=10, color="cyan"), name="15 Attackers"))
    fig_p.add_trace(go.Scatter(x=sim["def_coords"][:, 0], y=sim["def_coords"][:, 1], mode="markers", marker=dict(size=10, color="red", symbol="x"), name="15 Defenders"))
    fig_p.add_trace(go.Scatter(x=[sim["culprit_xy"][0], sim["ghost_xy"][0]], y=[sim["culprit_xy"][1], sim["ghost_xy"][1]], mode="lines+markers", line=dict(color="lime", dash="dot", width=3), marker=dict(size=11, color="lime"), name="AI Defensive Ghost Correction"))
    fig_p.add_trace(go.Scatter(x=[rx - 5, k_sim["land_xy"][0], k_sim["touch_xy"][0]], y=[ry + 6, k_sim["land_xy"][1], k_sim["touch_xy"][1]], mode="lines+markers", line=dict(color="gold", width=3), name="50:22 Kick Trajectory"))
    p2.plotly_chart(fig_p, width="stretch")

with tab6:
    st.subheader("Worst-Case Scenario (WCS) Physiological Benchmarks & Longitudinal Career Curves")
    st.dataframe(wcs, width="stretch")
    top_pos = age_curves["pos"].value_counts().head(8).index.tolist()
    sel_pos = st.multiselect("Compare Playing-Time Age Curves:", top_pos, default=top_pos[:4], key="f_pos")
    st.plotly_chart(px.line(age_curves[age_curves["pos"].isin(sel_pos)], x="age", y="avg_mins_per_game", color="pos", markers=True), width="stretch")
