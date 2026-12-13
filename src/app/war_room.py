import sys, os
sys.path.append(os.path.abspath("."))
import joblib, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from src.laws_neuro_symbolic.law_rag_and_ref import WorldRugbyLawRAG, RefereeBiasSimulator
from src.models.spatial_cv.tactical_vision_engine import TacticalVisionEngine
from src.models.spatial_cv.set_piece_and_kicking_chess import SetPieceAndKickingEngine
from src.models.wargaming_marl.live_match_theatre import LiveMatchTheatreEngine
from src.models.wargaming_marl.unified_coaching_brief import generate_layered_intelligence_brief

st.set_page_config(page_title="Rugby Intelligence Atlas | 4-Layer Tactical OS", layout="wide")

class SmoothCounterfactualEnsemble:
    def __init__(self, gb, lr): self.gb, self.lr = gb, lr
    def predict_proba(self, X): return 0.55 * self.gb.predict_proba(X) + 0.45 * self.lr.predict_proba(X)

class SmoothMarginEnsemble:
    def __init__(self, gb, rg): self.gb, self.rg = gb, rg
    def predict(self, X): return 0.55 * self.gb.predict(X) + 0.45 * self.rg.predict(X)

@st.cache_resource
def get_engines(): return LiveMatchTheatreEngine(), TacticalVisionEngine()

eng, vis_eng = get_engines()
teams = sorted(set(eng.dna["team"]).intersection(set(eng.rosters.groupby("team").filter(lambda g: len(g) >= 23)["team"])))
ih = teams.index("Zimbabwe") if "Zimbabwe" in teams else 0
ia = teams.index("Chile") if "Chile" in teams else min(1, len(teams) - 1)

st.markdown("### RUGBY INTELLIGENCE ATLAS — 4-LAYER VIDEO-DRIVEN TACTICAL COMMAND OS")
c1, c2, c3, c4 = st.columns((1.1, 1.1, 1.1, 1.4))
t_us = c1.selectbox("Home / Our XV:", teams, index=ih, key="t_us")
t_opp = c2.selectbox("Opponent XV:", teams, index=ia, key="t_opp")
env_mode = c3.selectbox("Conditions:", ("Hostile Away", "High-Wind Storm", "Knockout Chaos", "Standard Home"), key="t_env")
ref_mode = c4.selectbox("Referee Profile:", list(RefereeBiasSimulator.PROFILES.keys()), key="t_ref")

us_23, opp_23 = eng.build_team_23(t_us, env_mode, 6), eng.build_team_23(t_opp, env_mode, 6)
us_gnn, opp_gnn = eng.score_xv_gnn(us_23), eng.score_xv_gnn(opp_23)
loophole = eng.find_opponent_loophole(opp_23)
u_row, o_row = eng.dna[eng.dna["team"] == t_us].iloc[0], eng.dna[eng.dna["team"] == t_opp].iloc[0]
ref_eval = RefereeBiasSimulator().evaluate(ref_mode, float(u_row["dna_penalties_conceded"]))
elo_map = dict(zip(eng.elo["team"], eng.elo["current_elo"]))
elo_gap = elo_map.get(t_us, 1500.0) - elo_map.get(t_opp, 1500.0)

tracks_df = pd.read_parquet("data/processed/tactical_match_telemetry.parquet") if os.path.exists("data/processed/tactical_match_telemetry.parquet") else pd.DataFrame()
events_df = pd.read_parquet("data/processed/tactical_match_events.parquet") if os.path.exists("data/processed/tactical_match_events.parquet") else pd.DataFrame()

brief = generate_layered_intelligence_brief(
    t_us, t_opp, env_mode, ref_mode, us_23, opp_23, us_gnn, opp_gnn, elo_gap, u_row, o_row, loophole, ref_eval, tracks_df, events_df
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Layer 3: Baseline vs Optimal Margin", f"{brief['opt_margin']:+.1f} pts", delta=f"{brief['margin_gain']:+.1f} pts Tactical Swing")
m2.metric("Layer 2: Film-Validated Loophole", f"#{loophole['jersey_num']} {loophole['player_name']}", delta=f"{loophole['missed_tackles']} missed tkl/80")
m3.metric("Layer 1: YOLOv8 Film Telemetry", f"{len(events_df)} Real Seams", delta=f"{tracks_df['speed_mps'].mean():.2f} m/s Avg Tempo" if len(tracks_df) > 0 else "Ready")
m4.metric("Layer 4: GNN Finisher Trigger", f"Minute {brief['sub_minute']}", delta=f"Opp Lineout: {o_row['dna_lineout_win_pct']*100:.1f}%")
st.info(f"**AI TACTICAL VERDICT ({t_us} v {t_opp}):** Target **#{loophole['jersey_num']} {loophole['player_name']}** ({loophole['missed_tackles']} missed tkl/80) & Chile's **{o_row['dna_lineout_win_pct']*100:.1f}% lineout** | Film detected **{len(events_df)} spatial seams** at **{tracks_df['speed_mps'].mean():.2f} m/s** tempo -> Execute **+20% territorial kicks & -30% breakdown penalties** for a **{brief['margin_gain']:+.1f} pt** counterfactual swing (Deploy finishers at **Min {brief['sub_minute']}**).")
vid_col, pitch_col = st.columns((1.05, 1.25))
with vid_col:
    st.subheader("Layer 1: Saved Match Film & Window Analyzer")
    if os.path.exists("data/processed/annotated_rugby_clip.mp4"):
        st.video("data/processed/annotated_rugby_clip.mp4")
    saved_default = "data/raw/zim_v_chile_full.mp4" if os.path.exists("data/raw/zim_v_chile_full.mp4") else "data/raw/live_match_clip.mp4"
    st.caption(f"Saved local archive: `{saved_default}` (persists permanently on disk)")
    local_p = st.text_input("Local Match File Path:", saved_default, key="loc_p4")
    w1, w2, w3 = st.columns(3)
    preset = w1.selectbox("Match Slice Preset:", ("2nd-Half Comeback Surge (47:50-48:40)", "1st-Half Chile Blitz (06:30-07:20)", "Final Try Sequence (90:25-91:10)", "Full 2nd Half (43:05-92:26)", "Custom Minutes"), key="pre_w4")
    presets_map = {"2nd-Half Comeback Surge (47:50-48:40)": (47.8, 48.7), "1st-Half Chile Blitz (06:30-07:20)": (6.5, 7.3), "Final Try Sequence (90:25-91:10)": (90.4, 91.2), "Full 2nd Half (43:05-92:26)": (43.1, 92.4), "Custom Minutes": (0.0, 2.0)}
    def_s, def_e = presets_map[preset]
    s_min = w2.number_input("Start Min:", min_value=0.0, max_value=120.0, value=def_s, step=0.5, key="s_min4")
    e_min = w3.number_input("End Min:", min_value=0.1, max_value=120.0, value=def_e, step=0.5, key="e_min4")
    if st.button("Extract YOLOv8 Telemetry & Validate Seams (With Live Progress)", key="btn_slice4"):
        pbar = st.progress(0.0, text="Initializing YOLOv8 + Pitch Homography...")
        vis_eng.stream_analyze_video(
            local_p, sample_fps=3.0, start_sec=s_min * 60.0, end_sec=e_min * 60.0,
            render_preview=((e_min - s_min) <= 15.0),
            progress_cb=lambda pct, msg: pbar.progress(pct, text=msg)
        )
        st.rerun()

with pitch_col:
    st.subheader("Layer 2: Video-Extracted 2D Pitch & Seam Audit")
    if len(tracks_df) > 0:
        win_tracks = tracks_df[(tracks_df["time_sec"] >= s_min * 60.0) & (tracks_df["time_sec"] <= e_min * 60.0)]
        if len(win_tracks) == 0:
            win_tracks = tracks_df.iloc[:250]
        fig_real = px.scatter(
            win_tracks, x="x_m", y="y_m", animation_frame="clock", color="side",
            hover_data=["track_id", "speed_mps"], range_x=(0, 100), range_y=(0, 70),
            color_discrete_map={"Attack_Pod": "#06d6a0", "Defense_Line": "#ef476f"},
            title=f"Observed Player Coordinates ({t_us} v {t_opp}) — Window {s_min:.1f}m–{e_min:.1f}m"
        )
        fig_real.add_shape(type="rect", x0=0, y0=0, x1=100, y1=70, line=dict(color="white", width=2))
        fig_real.update_traces(marker=dict(size=13, line=dict(color="black", width=1.5)))
        fig_real.update_layout(height=390)
        st.plotly_chart(fig_real, width="stretch")
    if len(events_df) > 0:
        st.dataframe(events_df[["half", "clock", "gap_m", "channel", "call"]], width="stretch", height=160)

st.divider()
t_brief, t_war, t_sp, t_law = st.tabs((
    "Layer 4: Executive Coaching Dossier (Reality vs Assumptions)",
    f"Layer 3: Counterfactual Wargamer ({t_us} v {t_opp})",
    f"Layer 2: Set-Piece & 50:22 Lab (vs {t_opp})",
    "Layer 1 & 3: 23-Man Squads & World Rugby Lawbook"
))
with t_brief:
    st.markdown(brief["brief_md"])
    st.download_button("Download Executive Tactical Dossier (.md)", data=brief["brief_md"], file_name=f"{t_us}_vs_{t_opp}_Tactical_Dossier.md", mime="text/markdown")

with t_war:
    cf = joblib.load("src/models/wargaming_marl/counterfactual_models.joblib")
    sc1, sc2, sc3 = st.columns(3)
    ks = sc1.slider(f"{t_us} Kicks Shift (%):", -30, 50, 20, key="w_ks4")
    ps = sc2.slider(f"{t_us} Tempo Shift (%):", -30, 50, 25, key="w_ps4")
    pens = sc3.slider(f"{t_us} Penalty Discipline Shift (%):", -40, 20, -30, key="w_pens4")
    rb, rc = {"pre_elo_diff": elo_gap}, {"pre_elo_diff": elo_gap}
    for col in cf["dna_cols"]:
        vu, vo = float(u_row[f"dna_{col}"]), float(o_row[f"dna_{col}"])
        rb[f"dna_{col}_us"], rb[f"dna_{col}_opp"] = vu, vo
        m = (1 + ks/100) if col == "kicks_from_hand" else ((1 + ps/100) if col == "passes" else ((1 + pens/100) if col == "penalties_conceded" else 1.0))
        rc[f"dna_{col}_us"], rc[f"dna_{col}_opp"] = vu * m, vo
    for d in (rb, rc):
        d["inter_kick_vs_lineout"] = d["dna_kicks_from_hand_us"] * (1.0 - d["dna_lineout_win_pct_opp"])
        d["inter_ruck_vs_tackle"] = d["dna_ruck_win_pct_us"] * (1.0 - d["dna_tackle_completion_opp"])
        d["inter_maul_vs_pen"] = d["dna_mauls_total_us"] * d["dna_penalties_conceded_opp"]
        d["inter_tempo_vs_fitness"] = d["dna_passes_us"] * (1.0 - d["dna_possession_opp"] / 100.0)
    mb, mc = float(cf["margin_model"].predict(pd.DataFrame((rb,))[cf["feature_cols"]])[0]), float(cf["margin_model"].predict(pd.DataFrame((rc,))[cf["feature_cols"]])[0])
    st.metric(f"{t_us} vs {t_opp} Counterfactual Score Margin", f"{mc:+.1f} pts", delta=f"{(mc - mb):+.1f} pts vs Baseline DNA")

with t_sp:
    sp1, sp2 = st.columns((1, 2))
    spt = sp1.selectbox("Set-Piece:", ("Lineout (6-Man Pod)", "Lineout (4-Man Pod)", "Scrum Platform"), key="sp_t4")
    spc = sp1.selectbox("Strike Call:", ("Tail Ball to 10-12 Switch Strike", "Front Pod to Driving Maul", "No. 8 Blindside Peel"), key="sp_c4")
    play = SetPieceAndKickingEngine().design_set_piece_play(spt, spc, 70.0)
    sp1.metric("Expected Gainline Advance", f"+{play['expected_gain_m']} m", delta=f"{play['strike_try_prob_pct']}% Try Prob")
    fig_sp = go.Figure()
    fig_sp.add_shape(type="rect", x0=0, y0=0, x1=100, y1=70, fillcolor="rgba(26,98,34,0.85)", line=dict(color="white", width=2))
    fig_sp.add_trace(go.Scatter(x=play["forwards"][:,0], y=play["forwards"][:,1], mode="markers", marker=dict(size=13, color="orange"), name="Forwards"))
    fig_sp.add_trace(go.Scatter(x=play["backs"][:,0], y=play["backs"][:,1], mode="markers", marker=dict(size=12, color="cyan"), name="Backs"))
    fig_sp.add_trace(go.Scatter(x=play["strike_path"][:,0], y=play["strike_path"][:,1], mode="lines+markers", line=dict(color="lime", width=4), name="Strike Vector"))
    fig_sp.update_layout(xaxis_range=(0,100), yaxis_range=(0,70), height=320, title=f"{t_us} vs {t_opp} — {spt}: {spc}")
    sp2.plotly_chart(fig_sp, width="stretch")
with t_law:
    r1, r2 = st.columns(2)
    r1.dataframe(us_23[["assigned_slot", "player_name", "open_play_xPA_per80", "missed_tackles_per80"]], width="stretch", height=260)
    r2.dataframe(opp_23[["assigned_slot", "player_name", "open_play_xPA_per80", "missed_tackles_per80"]], width="stretch", height=260)
    lq = st.text_input("Query Official World Rugby Laws:", "Can we kick a 50:22 after passing back into our own half?", key="lq_7")
    if lq: st.dataframe(WorldRugbyLawRAG().query(lq, top_k=2)[["law", "text", "relevance_score"]], width="stretch")
