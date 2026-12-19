import sys, os
sys.path.append(os.path.abspath("."))
import joblib, numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from src.laws_neuro_symbolic.law_rag_and_ref import WorldRugbyLawRAG, RefereeBiasSimulator
from src.models.spatial_cv.kit_aware_vision import KitAwareVisionEngine
from src.models.spatial_cv.match_ingestor import load_match_catalog, ingest_match_source, remaster_existing_bundle_nlp
from src.models.spatial_cv.rugby_nlp_triangulator import fetch_online_matchday_rosters, default_roster_lines
from src.models.spatial_cv.team_kit_and_memory import TacticalExperienceBank
from src.models.spatial_cv.set_piece_and_kicking_chess import SetPieceAndKickingEngine
from src.models.wargaming_marl.live_match_theatre import LiveMatchTheatreEngine
from src.models.wargaming_marl.unified_coaching_brief import generate_layered_intelligence_brief
from src.app.layered_tactical_radar import render_unified_tactical_stage, render_unified_js
from src.app.media_server import ensure_media_server
from src.models.analytics.canonical_metric_registry import compute_window_metrics
from src.models.analytics.opponent_archetype_engine import infer_opponent_archetype
from src.models.analytics.longitudinal_series_learner import record_and_evaluate_series
from src.models.analytics.spatial_control_and_audit import log_calibration_audit
from src.models.contracts.intelligence_contract import build_intelligence_stream
from src.models.wargaming_marl.decision_comparator import evaluate_penalty_options

st.set_page_config(page_title="Rugby Intelligence Universal Multi-Layer Tactical Command OS", layout="wide")
ensure_media_server(8502)
st.markdown("<style>.stApp{background:radial-gradient(circle at top right,#0d1b36 0%,#050a18 65%);color:#f8fafc;}div[data-testid=stMetric]{background:rgba(15,23,42,0.85);border:1px solid #1e293b;border-top:3px solid #10b981;border-radius:10px;padding:12px;}div[data-testid=stExpander]{background:rgba(12,21,42,0.78);border:1px solid #1e293b;border-radius:10px;}</style>",unsafe_allow_html=True)

class SmoothCounterfactualEnsemble:
    def __init__(self, gb, lr): self.gb, self.lr = gb, lr
    def predict_proba(self, X): return 0.55 * self.gb.predict_proba(X) + 0.45 * self.lr.predict_proba(X)

class SmoothMarginEnsemble:
    def __init__(self, gb, rg): self.gb, self.rg = gb, rg
    def predict(self, X): return 0.55 * self.gb.predict(X) + 0.45 * self.rg.predict(X)

@st.cache_resource
def get_engines(): return LiveMatchTheatreEngine(), KitAwareVisionEngine()

eng, vis_eng = get_engines()
teams = sorted(set(eng.dna["team"]).intersection(set(eng.rosters.groupby("team").filter(lambda g: len(g) >= 23)["team"])))
ih = teams.index("Zimbabwe") if "Zimbabwe" in teams else 0
ia = teams.index("Chile") if "Chile" in teams else min(1, len(teams) - 1)

st.markdown("""
<div style="background:linear-gradient(90deg,#09132b,#0f2922); border:1px solid #1e293b; border-left:5px solid #10b981; border-radius:12px; padding:14px 18px; margin-bottom:14px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
  <div>
    <div style="font-size:18px; font-weight:900; color:#f8fafc; letter-spacing:0.6px;">RUGBY INTELLIGENCE UNIVERSAL MULTI-LAYER TACTICAL COMMAND OS</div>
    <div style="font-size:12px; color:#94a3b8;">Adaptive Computer Vision • Bayesian Field Triangulation • PyTorch 15-Player GNN • UCB1 Self-Learning Wargamer</div>
  </div>
  <div style="background:#070d1d; border:1px solid #10b981; border-radius:20px; padding:5px 14px; font-size:11.5px; color:#10b981; font-weight:700;">
    Architected by Kudakwashe Antony Motsi
  </div>
</div>
""", unsafe_allow_html=True)
cat_df = load_match_catalog()
if str(st.query_params.get("admin", "0")) == "1": st.session_state["is_admin_authed"] = True
with st.sidebar:
    st.markdown("**System Role**")
    if not st.session_state.get("is_admin_authed", False):
        pin_try = st.text_input("Admin Key (Optional):", type="password", key="admin_pin_box")
        if pin_try == "2026":
            st.session_state["is_admin_authed"] = True
            st.rerun()
    else:
        st.success("Admin Ingestion & Learning Active")
        if st.button("Exit Admin Mode", key="btn_exit_adm"):
            st.session_state["is_admin_authed"] = False
            st.rerun()
is_admin = bool(st.session_state.get("is_admin_authed", False))
_pend = st.session_state.pop('pending_sel_mid', None)
if _pend and _pend in cat_df["title"].tolist(): st.session_state['sel_mid'] = _pend
sel_mid = st.selectbox("Active Mastered Match Bundle:", cat_df["title"].tolist(), key="sel_mid")
m_row = cat_df[cat_df["title"] == sel_mid].iloc[0]
m_us = str(m_row['our_team']) if str(m_row['our_team']) in teams else teams[ih]
m_opp = str(m_row['opp_team']) if str(m_row['opp_team']) in teams else teams[ia]
if is_admin:
    with st.expander("[ADMIN] Match Ingestion, 23-Man Lineup Grounding & Whisper NLP Mastering", expanded=True):
        a_us = st.selectbox("Target Home XV:", teams, index=teams.index(m_us), key=f"aus_{m_row['match_id']}")
        a_opp = st.selectbox("Target Away XV:", teams, index=teams.index(m_opp), key=f"aopp_{m_row['match_id']}")
        if st.button("Auto-Fetch Matchday 23 Lineups (Online + Registry)", key=f"af_{a_us}_{a_opp}"):
            _ft = fetch_online_matchday_rosters(a_us, a_opp, str(m_row.get('fixture_label', "")))
            st.session_state[f"ro_{a_us}"] = "\n".join(_ft['our_lines'])
            st.session_state[f"ro_{a_opp}"] = "\n".join(_ft['opp_lines'])
            st.info(f"Loaded lineups via {_ft['source']} — verify or edit below before running Whisper NLP.")
        r1, r2 = st.columns(2)
        our_r_in = r1.text_area(f"{a_us} Matchday 23 (#1-#23):", st.session_state.get(f"ro_{a_us}", "\n".join(default_roster_lines(a_us))), height=120, key=f"ta_u_{a_us}")
        opp_r_in = r2.text_area(f"{a_opp} Matchday 23 (#1-#23):", st.session_state.get(f"ro_{a_opp}", "\n".join(default_roster_lines(a_opp))), height=120, key=f"ta_o_{a_opp}")
        if st.button("Re-Master Roster & Whisper NLP on Active Bundle (No Re-Download)", key="btn_remaster_nlp"):
            with st.status(f"Transcribing & Triangulating {a_us} vs {a_opp} Audio...", expanded=True):
                _p_rm = st.progress(0.1, text="Running roster-biased Whisper ASR...")
                _nr = remaster_existing_bundle_nlp(str(m_row['match_id']), our_r_in, opp_r_in, progress_cb=lambda pc, ms: _p_rm.progress(pc, text=ms))
            st.success(f"NLP Triangulation Complete: {_nr['ledger_events']} tactical cues, {_nr['attributed_players']} players attributed!")
            st.rerun()
        with st.form("admin_ingest_form", clear_on_submit=False):
            u1, u2, u3 = st.columns((2.0, 1.0, 0.9))
            new_url = u1.text_input("New Match YouTube URL or Local .mp4:", "")
            in_ed = u2.text_input("Edition / Fixture Label:", "2026 Test 1")
            u3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            sub_ing = u3.form_submit_button("Ingest New Match", width="stretch")
        if sub_ing and new_url.strip():
            with st.status("Running 5-Stage Match Ingestion & Calibration...", expanded=True) as adm_st:
                p_adm = st.progress(0.0, text="Initializing...")
                meta_out = ingest_match_source(new_url.strip(), a_us, a_opp, fixture_label=in_ed, auto_learn=True, progress_cb=lambda pc, ms: (p_adm.progress(pc, text=ms), st.write(ms)), our_roster_txt=our_r_in, opp_roster_txt=opp_r_in)
                adm_st.update(label="Match Mastered & Saved to Catalog!", state="complete")
            st.session_state['last_ingested'] = meta_out
            cat_df = load_match_catalog()
            st.session_state['pending_sel_mid'] = cat_df[cat_df['match_id'] == meta_out['match_id']].iloc[0]['title']
            st.rerun()
with st.expander("Match Context, Kit Calibration & Referee Profile (Auto-Synced to Bundle)", expanded=False):
    c1, c2, c3, c4, c5, c6 = st.columns((1.0, 1.0, 0.9, 0.9, 0.95, 1.25))
    t_us = c1.selectbox("Our XV:", teams, index=teams.index(m_us), key=f"t_us_{m_row['match_id']}")
    t_opp = c2.selectbox("Opponent XV:", teams, index=teams.index(m_opp), key=f"t_opp_{m_row['match_id']}")
    kit_opts = ("Auto (Team Official Kit)", "Green / White", "Red / Crimson", "Blue / Navy", "White", "Gold / Yellow", "Black")
    us_kit_ov = c3.selectbox(f"{t_us} Kit:", kit_opts, key=f"uk_{m_row['match_id']}")
    opp_kit_ov = c4.selectbox(f"{t_opp} Kit:", kit_opts, key=f"ok_{m_row['match_id']}")
    env_mode = c5.selectbox("Conditions:", ("Hostile Away", "High-Wind Storm", "Knockout Chaos", "Standard Home"), key="t_env")
    ref_mode = c6.selectbox("Referee Profile:", list(RefereeBiasSimulator.PROFILES.keys()), key="t_ref")
us_23, opp_23 = eng.build_team_23(t_us, env_mode, 6), eng.build_team_23(t_opp, env_mode, 6)
_rj = os.path.join(os.path.dirname(str(m_row['tracks_path'])), "rosters.json")
if os.path.exists(_rj):
    import json as _rjs
    _rd = _rjs.loads(open(_rj, encoding="utf-8").read())
    for _df_r, _rl in [(us_23, _rd.get("our_23", [])), (opp_23, _rd.get("opp_23", []))]:
        _rm = {int(x['jersey_num']): str(x['player_name']) for x in _rl}
        _df_r['player_name'] = _df_r['jersey_num'].map(lambda n: _rm.get(int(n), _df_r.loc[_df_r['jersey_num']==n, 'player_name'].iloc[0]))
us_gnn, opp_gnn = eng.score_xv_gnn(us_23), eng.score_xv_gnn(opp_23)
loophole = eng.find_opponent_loophole(opp_23)
star_b = us_23.iloc[8:15].sort_values(by="open_play_xPA_per80", ascending=False).iloc[0]['player_name']
u_row, o_row = eng.dna[eng.dna["team"] == t_us].iloc[0], eng.dna[eng.dna["team"] == t_opp].iloc[0]
ref_eval = RefereeBiasSimulator().evaluate(ref_mode, float(u_row["dna_penalties_conceded"]))
elo_gap = dict(zip(eng.elo["team"], eng.elo["current_elo"])).get(t_us, 1500.0) - dict(zip(eng.elo["team"], eng.elo["current_elo"])).get(t_opp, 1500.0)
t_p, e_p = str(m_row["tracks_path"]), str(m_row["events_path"])
tracks_df = pd.read_parquet(t_p) if os.path.exists(t_p) else pd.DataFrame()
events_df = pd.read_parquet(e_p) if os.path.exists(e_p) else pd.DataFrame()
brief = generate_layered_intelligence_brief(t_us, t_opp, env_mode, ref_mode, us_23, opp_23, us_gnn, opp_gnn, elo_gap, u_row, o_row, loophole, ref_eval, tracks_df, events_df)
saved_default = str(m_row["video_path"])
blocks_10m = {"2nd-Half Comeback Surge (47:50-48:40)": (47.83, 48.67), "Block 1: 00-10m (Opening Blitz)": (0.0, 10.0), "Block 2: 10-20m (1st Quarter Structure)": (10.0, 20.0), "Block 3: 20-30m (2nd Quarter Attrition)": (20.0, 30.0), "Block 4: 30-40m (Half-Time Surge)": (30.0, 40.0), "Block 5: 40-50m (2nd-Half Kickoff & Surge)": (40.0, 50.0), "Block 6: 50-60m (GNN Finisher Window)": (50.0, 60.0), "Block 7: 60-70m (Championship Quarter)": (60.0, 70.0), "Block 8: 70-80m (Endgame Red Zone)": (70.0, 80.0)}
if is_admin:
    b1, b2, b3 = st.columns((1.5, 1.6, 1.1))
    local_p = b1.text_input("Match Film Path (.mp4):", saved_default, key=f"loc_{m_row['match_id']}")
    sel_blk = b2.selectbox("10-Minute Tactical Window:", list(blocks_10m.keys()), key="blk_10")
    b3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    btn_run = b3.button("Analyze & Sync 10-Min Block", width="stretch", key="btn_blk")
else:
    local_p = saved_default
    b2, b3 = st.columns((2.5, 1.1))
    sel_blk = b2.selectbox("10-Minute Tactical Window:", list(blocks_10m.keys()), key="blk_10")
    b3.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
    btn_run = b3.button("Analyze & Sync 10-Min Block", width="stretch", key="btn_blk")
s_min, e_min = blocks_10m[sel_blk]
if btn_run:
    with st.status(f"Processing {sel_blk} ({t_us} vs {t_opp})...", expanded=True):
        st.info(f"**PRE-MATCH BRIEFING ({t_us} vs {t_opp}):** Baseline `{brief['base_margin']:+.1f} pts` -> Target **`#{loophole['jersey_num']} {loophole['player_name']}`** (`{loophole['channel']}`) | Opp Lineout `{o_row['dna_lineout_win_pct']*100:.1f}%`")
        pbar = st.progress(0.0, text=f"Running Kit-Aware CV & Bayesian Field Triangulation on {sel_blk}...")
    cal_j = os.path.join(os.path.dirname(t_p), "calibration.json")
    if os.path.exists(cal_j) and us_kit_ov.startswith("Auto"):
        import json as _js, numpy as _np
        _cd = _js.loads(open(cal_j, encoding="utf-8").read())
        if _cd.get("us_lab"): vis_eng.pre_us_lab = _np.array(_cd["us_lab"], dtype=float)
        if _cd.get("opp_lab"): vis_eng.pre_opp_lab = _np.array(_cd["opp_lab"], dtype=float)
    res_w = vis_eng.analyze_match_window(local_p, t_us, t_opp, us_kit_ov, opp_kit_ov, float(o_row['dna_lineout_win_pct']), float(u_row["dna_passes"]), star_b, sample_fps=4.0, start_sec=s_min * 60.0, end_sec=e_min * 60.0, render_preview=True, progress_cb=lambda pct, msg: pbar.progress(pct, text=msg))
    os.makedirs(os.path.dirname(t_p), exist_ok=True)
    m_tr = pd.concat([tracks_df[~tracks_df["time_sec"].between(s_min*60.0, e_min*60.0)] if len(tracks_df) else pd.DataFrame(), res_w["tracks"]], ignore_index=True)
    m_ev = pd.concat([events_df[~events_df["time_sec"].between(s_min*60.0, e_min*60.0)] if len(events_df) else pd.DataFrame(), res_w["events"]], ignore_index=True)
    m_tr.to_parquet(t_p, index=False); m_ev.to_parquet(e_p, index=False)
    st.rerun()
win_tracks = tracks_df[(tracks_df["time_sec"] >= s_min * 60.0) & (tracks_df["time_sec"] <= e_min * 60.0)] if len(tracks_df) > 0 else pd.DataFrame()
win_events = events_df[(events_df["time_sec"] >= s_min * 60.0) & (events_df["time_sec"] <= e_min * 60.0)] if len(events_df) > 0 else pd.DataFrame()
fp, ep, uk, ok, edf, v_url = render_unified_tactical_stage(win_tracks, win_events, s_min * 60.0, t_us, t_opp, us_kit_ov, opp_kit_ov, loophole, float(o_row['dna_lineout_win_pct']), float(ref_eval["jackal_window_sec"]), brief["margin_gain"], star_b, brief['base_margin'])
render_unified_js(fp, ep, uk, ok, edf, t_us, t_opp, loophole, float(o_row['dna_lineout_win_pct']), float(ref_eval["jackal_window_sec"]), brief["margin_gain"], v_url, star_b, brief['base_margin'])
st.divider()
st.markdown("#### STAGE 3: CLOSED-LOOP COUNTERFACTUAL WARGAMER & UCB1 SELF-LEARNING INTELLIGENCE")
col_cf, col_ucb = st.columns((1.05, 1.15))
with col_cf:
    cf = joblib.load("src/models/wargaming_marl/counterfactual_models.joblib")
    p1, p2, p3 = st.columns(3)
    if p1.button("Preset: Springbok Squeeze (+35% Kicks)", width="stretch"): st.session_state["w_ks7"],st.session_state["w_ps7"],st.session_state["w_pens7"]=35,5,-25
    if p2.button("Preset: All Blacks Tempo (+40% Tempo)", width="stretch"): st.session_state["w_ks7"],st.session_state["w_ps7"],st.session_state["w_pens7"]=10,40,-20
    if p3.button("Preset: Discipline Lock (-35% Pens)", width="stretch"): st.session_state["w_ks7"],st.session_state["w_ps7"],st.session_state["w_pens7"]=20,20,-35
    sc1, sc2, sc3 = st.columns(3)
    td = brief.get("telemetry_deltas", {})
    ks = sc1.slider("Kicks Shift (%):", -30, 50, int(td.get("rec_kick_shift", 20)), key="w_ks7")
    ps = sc2.slider("Tempo Shift (%):", -30, 50, int(td.get("rec_tempo_shift", 25)), key="w_ps7")
    pens = sc3.slider("Penalty Shift (%):", -40, 20, int(td.get("rec_pen_shift", -30)), key="w_pens7")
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
    obs_tkl = int(win_tracks["tackles"].max()) if ("tackles" in win_tracks.columns and len(win_tracks)>0) else 0; obs_lb = int(win_tracks["linebreaks"].max()) if ("linebreaks" in win_tracks.columns and len(win_tracks)>0) else 0; st.caption(f"Film-Linked Baseline ({sel_blk}): {obs_tkl} Tackles and {obs_lb} Linebreaks observed - Simulating Counterfactual Shift:")
    st.metric(f"{t_us} vs {t_opp} Counterfactual Margin", f"{mc:+.1f} pts", delta=f"{(mc - mb):+.1f} pts Tactical Swing vs Baseline")
    lq = st.text_input("Verify Tactic Against World Rugby Lawbook RAG:", "Can we kick a 50:22 after passing back into our own half?", key="lq_10")
    if lq: st.dataframe(WorldRugbyLawRAG().query(lq, top_k=2)[["law", "text", "relevance_score"]], width="stretch", height=115)

with col_ucb:
    exp_df = TacticalExperienceBank().df.copy()
    exp_df["win_pct"] = (exp_df["success_rate"] * 100.0).round(1)
    fig_ucb = px.bar(exp_df, x="win_pct", y="tactic", color="state", orientation="h", text="avg_gain_m", title="UCB1 Self-Learning Tactical Payoff Posterior (Win % & Avg Gain m)")
    fig_ucb.update_traces(texttemplate="+%{text}m", textposition="outside")
    fig_ucb.update_layout(height=310, margin=dict(l=10, r=35, t=35, b=10), xaxis_title="Learned Win Probability (%)", yaxis_title="", showlegend=True)
    st.plotly_chart(fig_ucb, width="stretch")

p_dist = st.slider("Penalty Distance to Try Line (m) — Multi-Action EP Comparator (WP5/WP7):", 10, 60, 28, key="w_pdist")
st.dataframe(evaluate_penalty_options(p_dist, u_row, o_row, ref_eval), width="stretch")
st.markdown("#### STAGE 4: EXECUTIVE MATCH DOSSIER & 23-MAN GNN SQUAD INTELLIGENCE")
d1, d2, d3, d4 = st.tabs(("Executive Tactical Dossier", "Telemetry and xGV Analytics", f"23-Man GNN Squads ({t_us} vs {t_opp})", "Metric Registry and Audit (WP1-WP8)"))
with d2:
    f_ch = win_tracks.drop_duplicates("time_sec") if len(win_tracks) > 0 else pd.DataFrame()
    if len(f_ch) > 1:
        st.plotly_chart(px.line(f_ch, x="clock", y=["ball_x_rts","fatigue"], title="Live Territory (m) and Monotonic Pack Fatigue (%) Timeline"), width="stretch")
        st.subheader("Multi-Game Longitudinal Team and Player Progression")
        st.dataframe(record_and_evaluate_series(t_us, t_opp, sel_blk, win_tracks, star_b), width="stretch")
    else:
        st.info("Run Analyze and Sync on a 10-minute block to populate temporal progression charts.")
with d4:
    arch = infer_opponent_archetype(win_tracks, win_events, o_row, t_opp)
    st.info(f"WP4 Opponent Archetype: {arch['primary_archetype']} | Vulnerability: {arch['structural_vulnerability']}")
    st.dataframe(compute_window_metrics(win_tracks, t_us), width="stretch")
    aud_w = str(win_tracks["clock"].iloc[0]) if len(win_tracks) else "Default"
    st.caption(f"WP8 Audit Log Persisted: {log_calibration_audit(t_us, t_opp, aud_w, win_tracks)}")
    with st.expander("WP1/WP3 Typed Intelligence Contract Stream (Sample JSON)"):
        st.json(build_intelligence_stream(win_tracks, t_us, t_opp)[:3])
with d1:
    k1,k2,k3,k4=st.columns(4)
    k1.metric("Baseline Margin",f"{brief['base_margin']:+.1f} pts")
    k2.metric("AI Optimized Margin",f"{brief['opt_margin']:+.1f} pts",f"{brief['margin_gain']:+.1f} pts")
    k3.metric("Finisher Sub Trigger",f"Min {brief['sub_minute']}")
    k4.metric("GNN Loophole Target",f"#{loophole['jersey_num']} {loophole['player_name'].split()[-1]}")
    c_a, c_b, c_c = st.columns(3)
    td = brief['telemetry_deltas']
    c_a.info(f"**1. Film and Loophole**\n- Speed: `{td['avg_spd']:.2f} m/s` / Fatigue: `{td['obs_fatigue']:.1f}%`\n- Target: **#{loophole['jersey_num']} {loophole['player_name']}** (`{loophole['missed_tackles']:.1f}` missed tackles/80)")
    c_b.warning(f"**2. Set-Piece and Discipline**\n- {t_opp} Lineout: `{o_row['dna_lineout_win_pct']*100:.1f}%`\n- {t_us} Pens/80: `{u_row['dna_penalties_conceded']:.1f}` (Jackal `{ref_eval['jackal_window_sec']}s`)")
    c_c.success(f"**3. AI Shifts and Bench**\n- Kicks `{td['rec_kick_shift']:+d}%` / Tempo `{td['rec_tempo_shift']:+d}%`\n- Sub Rotation: `{td['sub_clocks'] or ['Min '+str(brief['sub_minute'])]}`")
    with st.expander("Full Markdown Brief Preview"):
        st.markdown(brief["brief_md"])
    st.download_button("Download Executive Tactical Dossier (.md)", data=brief["brief_md"], file_name=f"{t_us}_vs_{t_opp}_Tactical_Dossier.md", mime="text/markdown")
with d3:
    r1, r2 = st.columns(2)
    r1.dataframe(us_23[["assigned_slot", "player_name", "open_play_xPA_per80", "missed_tackles_per80"]], width="stretch", height=240)
    r2.dataframe(opp_23[["assigned_slot", "player_name", "open_play_xPA_per80", "missed_tackles_per80"]], width="stretch", height=240)


_bdir_s4 = os.path.dirname(t_p)
_ps_p, _ml_p = os.path.join(_bdir_s4, "player_stats.parquet"), os.path.join(_bdir_s4, "match_ledger.parquet")
if os.path.exists(_ps_p) or os.path.exists(_ml_p):
    st.divider()
    st.markdown("#### STAGE 5: MULTIMODAL NLP PLAYER ATTRIBUTION & CROSS-MATCH CONSISTENCY LEDGER")
    _ps_df = pd.read_parquet(_ps_p) if os.path.exists(_ps_p) else pd.DataFrame()
    _ml_df = pd.read_parquet(_ml_p) if os.path.exists(_ml_p) else pd.DataFrame()
    _conc = round(float((tracks_df['nlp_quote'].astype(str).str.len() > 0).mean()*100.0), 1) if ('nlp_quote' in tracks_df.columns and len(tracks_df) > 0) else 0.0
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Attributed Players", len(_ps_df))
    k2.metric("NLP Tactical Cues", len(_ml_df))
    k3.metric("CV-NLP Frame Sync", f"{_conc}%")
    k4.metric("Named Mentions", int(_ps_df['mentions'].sum()) if len(_ps_df) else 0)
    n1, n2 = st.columns(2)
    if os.path.exists(_ps_p): n1.dataframe(pd.read_parquet(_ps_p), width="stretch")
    if os.path.exists(_ml_p): n2.dataframe(pd.read_parquet(_ml_p).head(40), width="stretch")
