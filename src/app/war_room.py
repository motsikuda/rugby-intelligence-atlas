import sys, os
sys.path.append(os.path.abspath("."))
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from src.laws_neuro_symbolic.law_engine import TacticalAction, WorldRugbyLawVerifier
from src.models.spatial_cv.pitch_control_engine import RugbyPitchControlEngine
from src.models.wargaming_marl.lineup_optimizer import CounterLineupOptimizer

st.set_page_config(page_title="Rugby Intelligence Atlas | 15s Decision OS", layout="wide")

@st.cache_data
def load_all_data():
    players = pd.read_parquet("data/processed/master_player_profiles_v4.parquet")
    rosters = pd.read_parquet("data/processed/team_rosters.parquet")
    synergy = pd.read_parquet("data/processed/unit_synergy_edges.parquet")
    matchups = pd.read_parquet("data/processed/tactical_matchups.parquet")
    age_curves = pd.read_parquet("data/processed/position_age_curves.parquet")
    wcs = pd.read_parquet("data/benchmarks/wcs_physiological_benchmarks.parquet")
    for df in (players, rosters):
        nc = df["chaos_apps"].fillna(0.0)
        df["shrunk_chaos_delta"] = df["open_play_composure_delta"].fillna(0.0) * (nc / (nc + 10.0))
        na = df["away_apps"].fillna(0.0)
        df["shrunk_away_delta"] = df["open_play_away_delta"].fillna(0.0) * (na / (na + 10.0))
    return players, rosters, synergy, matchups, age_curves, wcs

players, rosters, synergy, matchups, age_curves, wcs = load_all_data()
st.title("Rugby Intelligence Atlas — 15s Tactical, Personnel & Spatial OS")
st.caption("19,906 Rugby Union Matches | 474,422 Per-80-Min Appearances | 157 Club & National Squads | 27,890 Synergy Edges")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs((
    "1. Team DNA & Monte Carlo Wargamer", "2. 23-Man Lineup & Synergy Solver",
    "3. Live Match Co-Pilot", "4. Lifecycle, Environment & Chaos",
    "5. 2D Pitch Control & 50:22", "6. WCS Fitness & Career Curves"
))

with tab1:
    c1, c2 = st.columns((1.3, 1))
    with c1:
        st.subheader("Team-vs-Team Tactical DNA & 1,000-Match Wargamer")
        teams_avail = sorted(set(matchups["home_team"].dropna()).intersection(set(matchups["away_team"].dropna())))
        idx_h = teams_avail.index("England") if "England" in teams_avail else 0
        idx_a = teams_avail.index("South Africa") if "South Africa" in teams_avail else min(1, len(teams_avail)-1)
        tc1, tc2 = st.columns(2)
        t_us = tc1.selectbox("Our Team:", teams_avail, index=idx_h, key="w_us")
        t_opp = tc2.selectbox("Opponent Team:", teams_avail, index=idx_a, key="w_opp")

        us_hist = matchups[matchups["home_team"] == t_us].tail(15)
        opp_hist = matchups[matchups["away_team"] == t_opp].tail(15)

        counter_plan = st.selectbox("Select Counter-Strategy Adjustment:", (
            "Baseline Gameplan (Current DNA)",
            "Territorial Kick-Pressure & 50:22 Squeeze (+25% kicks, +15% ruck speed)",
            "High-Tempo Wide-Wide Overload (+20% passes, +15% clean breaks)",
            "Set-Piece & Driving Maul Attrition (+25% mauls/lineouts, -20% penalties)"
        ), key="w_plan")

        rng = np.random.default_rng(42)
        base_diff = (us_hist["score_diff"].mean() if len(us_hist) > 0 else 2.0) - (-opp_hist["score_diff"].mean() if len(opp_hist) > 0 else 0.0)
        plan_lift = 0.0
        if "50:22" in counter_plan: plan_lift = +2.8
        elif "Wide-Wide" in counter_plan: plan_lift = +2.1
        elif "Maul" in counter_plan: plan_lift = +3.2
        sim_margins = rng.normal(loc=(base_diff * 0.4 + plan_lift), scale=12.5, size=1000)
        win_prob = float(np.mean(sim_margins > 0))

        m1, m2, m3 = st.columns(3)
        m1.metric("Simulated Win Probability", f"{win_prob*100:.1f}%", delta=f"{plan_lift:+.1f} xPA Strategy Lift")
        m2.metric("Projected Margin", f"{np.mean(sim_margins):+.1f} pts")
        m3.metric("Opp 2nd-Half Territory Fade", f"{opp_hist['away_territory_shift_2h'].mean():+.1f}%" if len(opp_hist) > 0 else "0.0%")
        st.plotly_chart(px.histogram(sim_margins, nbins=30, title=f"1,000-Match Monte Carlo Margin Distribution: {t_us} vs {t_opp}"), width="stretch")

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
    st.subheader("Club & National Squad 23-Man Counter-Lineup & Synergy Solver")
    valid_teams = sorted(rosters.groupby("team").filter(lambda g: len(g) >= 25)["team"].unique())
    idx = valid_teams.index("England") + 1 if "England" in valid_teams else 0
    m1, m2, m3, m4 = st.columns(4)
    my_team = m1.selectbox("Squad Pool:", ["All World Players"] + valid_teams, index=idx, key="s_team")
    env_choice = m2.selectbox("Match Environment:", ("Hostile Away", "High-Wind Storm", "Knockout Chaos", "Standard Home"), key="s_env")
    chaos_w = m3.slider("Chaos Composure Weight:", 0.0, 1.5, 0.70, 0.05, key="s_cw")
    split_fwd = m4.selectbox("Bench Split (Fwds-Backs):", (6, 5, 7), format_func=lambda x: f"{x}-{8-x}", key="s_bf")

    opt = CounterLineupOptimizer()
    if my_team != "All World Players": opt.players = rosters[rosters["team"] == my_team].copy()
    opt.players["open_play_composure_delta"] = opt.players["shrunk_chaos_delta"]
    opt.players["open_play_away_delta"] = opt.players["shrunk_away_delta"]
    div_t = opt.players["division"].mode().iloc[0] if len(opt.players) > 0 else "Men's Rugby Union"
    squad = opt.optimize_23(opt.score_players_for_context(div_t, env_choice, chaos_w), bench_forwards=split_fwd)
    st.session_state["active_squad"] = squad
    cols = [c for c in ("assigned_slot", "player_name", "archetype_label", "open_play_xPA_per80", "shrunk_chaos_delta", "shrunk_away_delta", "lifecycle_stage") if c in squad.columns]
    st.dataframe(squad[cols], width="stretch", height=540)

with tab3:
    st.subheader("Live Match Co-Pilot & Substitution Trigger Engine")
    lc1, lc2 = st.columns((1, 1.5))
    minute = lc1.slider("Match Clock (Minute):", 1, 80, 62, key="c_min")
    margin = lc1.slider("Score Margin (+ Leading / - Trailing):", -28, 28, -4, key="c_mar")
    card = lc1.selectbox("Numerical Card State:", ("15 vs 15", "14 vs 15 (Us)", "15 vs 14 (Opp)"), key="c_crd")
    w_live = lc1.selectbox("Live Weather:", ("Dry / Fast Track", "Storm / High Wind"), key="c_wth")
    with lc2:
        if "14 vs 15" in card: st.warning("14-MAN PROTOCOL: Drop blindside winger into 13-man hybrid drift-blitz; kick 50:22s to burn sin-bin clock.")
        elif "15 vs 14" in card: st.success("MAN-ADVANTAGE OVERLOAD: Run 1-3-3-1 quick-ruck (<2.5s) tempo targeting vacant wide channel.")
        elif minute >= 68 and abs(margin) <= 7: st.error("CHAMPIONSHIP MINUTES: Deploy low-penalty 'Chaos Closers'; zero offloads; set 3-pt drop-goal pocket.")
        elif w_live != "Dry / Fast Track": st.info("STORM PROTOCOL: Contestable box-kicks + driving lineout mauls; tighten pod carries.")
        else: st.success("STANDARD ATTACKING SHAPE: Dual-axis 10-12 flat distribution to test rush defense edges.")
        if "active_squad" in st.session_state and minute >= 50:
            st.markdown(f"**Minute {minute} Bench Finishers Ready for Deployment:**")
            st.dataframe(st.session_state["active_squad"].iloc[15:][["assigned_slot", "player_name", "open_play_xPA_per80", "shrunk_chaos_delta"]], width="stretch")

with tab4:
    st.subheader("Player Performance Across Environments, Chaos & Career Lifecycles")
    f1, f2 = st.columns(2)
    div_f = f1.selectbox("Division:", ("Men's Rugby Union", "Women's Rugby Union"), key="e_div")
    lc_f = f2.selectbox("Lifecycle Stage:", ["All"] + sorted(players["lifecycle_stage"].dropna().unique().tolist()), key="e_lc")
    sub_p = players[(players["division"] == div_f) & (players["total_minutes"] >= 1000)]
    if lc_f != "All": sub_p = sub_p[sub_p["lifecycle_stage"] == lc_f]
    fig_e = px.scatter(sub_p, x="shrunk_away_delta", y="shrunk_chaos_delta", color="lifecycle_stage", hover_name="player_name", title="Hostile Away Resilience (Δ) vs Chaos Composure (ΔP)")
    st.plotly_chart(fig_e, width="stretch")
    st.dataframe(synergy[["p1_name", "p2_name", "primary_axis", "games_together", "joint_margin", "synergy_lift_pts"]].head(15), width="stretch")

with tab5:
    st.subheader("Ruck-Offside & Backward-Pass Pitch Control + 50:22 Vulnerability Radar")
    p1, p2 = st.columns((1, 2))
    scheme = p1.radio("Defensive System:", ("blitz", "drift"), key="p_sch")
    rx = p1.slider("Ruck X Position (m):", 20, 75, 42, key="p_rx")
    ry = p1.slider("Ruck Y Channel (m):", 15, 55, 35, key="p_ry")
    sim = RugbyPitchControlEngine().simulate_phase_scenario(scheme, float(rx), float(ry))
    p1.metric("50:22 Backfield Vulnerability", f"{sim['open_5022_score']:.3f}")
    fig_p = go.Figure(go.Heatmap(x=sim["grid_x"][0], y=sim["grid_y"][:, 0], z=sim["pitch_control"], colorscale="RdBu", zmin=0, zmax=1))
    for lx in (22, 50, 78): fig_p.add_vline(x=lx, line_color="white", line_dash="dash")
    fig_p.add_vline(x=rx, line_color="yellow", line_width=2)
    fig_p.add_trace(go.Scatter(x=sim["att_coords"][:, 0], y=sim["att_coords"][:, 1], mode="markers", marker=dict(size=12, color="cyan"), name="Attack"))
    fig_p.add_trace(go.Scatter(x=sim["def_coords"][:, 0], y=sim["def_coords"][:, 1], mode="markers", marker=dict(size=12, color="red", symbol="x"), name="Defense"))
    p2.plotly_chart(fig_p, width="stretch")

with tab6:
    st.subheader("Worst-Case Scenario (WCS) Physiological Benchmarks & Longitudinal Career Curves")
    st.dataframe(wcs, width="stretch")
    top_pos = age_curves["pos"].value_counts().head(8).index.tolist()
    sel_pos = st.multiselect("Compare Playing-Time Age Curves:", top_pos, default=top_pos[:4], key="f_pos")
    st.plotly_chart(px.line(age_curves[age_curves["pos"].isin(sel_pos)], x="age", y="avg_mins_per_game", color="pos", markers=True), width="stretch")
