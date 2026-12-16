import pandas as pd
from src.models.spatial_cv.stadium_calibrator import StadiumEnvironmentCalibrator
from src.models.spatial_cv.state_stabilizer import TacticalStateStabilizer
from src.models.spatial_cv.spatial_topology_engine import analyze_pack_topology, rts_smooth_trajectory, compute_xgv_state
from src.models.analytics.canonical_metric_registry import compute_window_metrics
from src.laws_neuro_symbolic.law_rag_and_ref import WorldRugbyLawRAG

def test_stadium_calibrator_homography():
    c = StadiumEnvironmentCalibrator()
    x, y = c.project_point(0.5, 0.85, 22.0, 26.0, {"y_fl":0.25,"y_fr":0.30,"y_near":0.98,"dx_dy":0.0})
    assert 15.0 <= x <= 29.0 and y >= 55.0

def test_half_aware_stabilizer():
    s = TacticalStateStabilizer()
    _, _, bx, _, _, _, z = s.step(10.0, 35.0, 10.0, 35.0, "OPEN_PHASE_ATTACK", -1, 0.95)
    assert z in ("OPP 22M / RED ZONE", "OPP HALF (50m–22m)")

def test_topology_and_rts_smoother():
    pts = [(1,"Our_XV",20.0,62.0,1.2),(2,"Our_XV",20.5,58.0,1.1),(3,"Opponent_XV",22.0,62.0,1.0),(4,"Opponent_XV",22.3,58.0,1.1)]
    t = analyze_pack_topology(pts, 21.0, 60.0)
    assert t["topo_state"] == "LINEOUT_CHAIN"
    df = pd.DataFrame([{"time_sec":1.0,"ball_x":50.0,"ball_y":35.0,"calib_conf":0.9},{"time_sec":2.0,"ball_x":58.0,"ball_y":35.0,"calib_conf":0.35}])
    out = rts_smooth_trajectory(df)
    assert "ball_x_rts" in out.columns and out["evidence_state"].iloc[0] == "OBSERVED"

def test_canonical_metrics_and_law_rag():
    df = pd.DataFrame([{"time_sec":1.0,"attack_dir":1,"ball_x":60.0,"ball_x_rts":60.0,"stretch_idx":12.0,"xgv":1.1,"evidence_state":"OBSERVED"}])
    m = compute_window_metrics(df, "Zimbabwe")
    assert len(m) == 5 and not m["value"].isna().any()
    res = WorldRugbyLawRAG().query("hip-drop tackle law", top_k=1)
    assert res["law_version_id"].iloc[0] == "world_rugby_2026_11"

def test_wp1_intelligence_contract():
    from src.models.contracts.intelligence_contract import build_intelligence_stream
    df = pd.DataFrame([{"clock":"40:00","time_sec":2400.0,"ball_x_rts":52.0,"ball_y_rts":34.0,"calib_conf":0.9,"evidence_state":"OBSERVED","banner_skew_deg":4.2,"state":"OPEN_PHASE_ATTACK","possession":"ZIM","zone_tag":"MIDFIELD","xgv":0.8}])
    s = build_intelligence_stream(df, "Zimbabwe", "Chile")
    assert len(s) == 1 and s[0]["observation"]["banner_clearance_m"] == 5.0 and s[0]["law_version_id"] == "world_rugby_2026_11"

def test_wp4_opponent_archetype():
    from src.models.analytics.opponent_archetype_engine import infer_opponent_archetype
    df = pd.DataFrame([{"time_sec":1.0,"state":"TERRITORIAL_KICK_CHASE"}])
    ev = pd.DataFrame([{"gap_m":6.4}])
    res = infer_opponent_archetype(df, ev, pd.Series({"dna_lineout_win_pct":0.76,"dna_kicks_from_hand":28}), "Chile")
    assert res["opponent"] == "Chile" and "primary_archetype" in res

def test_wp5_wp7_decision_comparator():
    from src.models.wargaming_marl.decision_comparator import evaluate_penalty_options
    df = evaluate_penalty_options(22.0, pd.Series({"dna_lineout_win_pct":0.88,"dna_scrum_win_pct":0.91}), pd.Series({"dna_lineout_win_pct":0.76}), {"jackal_window_sec":1.6})
    assert len(df) == 4 and df["expected_pts_ep"].iloc[0] >= df["expected_pts_ep"].iloc[-1]

def test_wp6_wp8_pitch_control_and_audit():
    from src.models.analytics.spatial_control_and_audit import compute_pitch_control_field, log_calibration_audit
    pc = compute_pitch_control_field([(1,"Our_XV",50.0,15.0,4.5),(2,"Opponent_XV",50.0,55.0,3.5)], 50.0, 35.0)
    assert pc["open_corridor_y"] <= 25.0 and pc["corridor_advantage_m"] > 0
    rec = log_calibration_audit("Zimbabwe", "Chile", "TestWindow", pd.DataFrame([{"time_sec":1.0,"calib_conf":0.85}]))
    assert rec["law_version_id"] == "world_rugby_2026_11" and rec["mean_calib_conf"] == 0.85

def test_wp1_wp6_end_to_end_pipeline():
    from src.models.contracts.intelligence_contract import build_intelligence_stream
    stream = build_intelligence_stream(pd.DataFrame([{"clock":"48:00","time_sec":2880.0,"ball_x_rts":82.0,"ball_y_rts":30.0,"calib_conf":0.9,"evidence_state":"OBSERVED","state":"RED_ZONE_GOAL_LINE_STAND","possession":"ZIM","zone_tag":"OPP 22M / RED ZONE","xgv":1.95}]), "Zimbabwe", "Chile")
    assert len(stream) == 1 and "uncertainty" in stream[0] and stream[0]["prediction"]["xgv"] == 1.95

def test_banner_proximity_far_vs_near():
    c = StadiumEnvironmentCalibrator()
    _, y_far = c.project_point(0.5, 0.45, 50.0, 26.0, {"y_fl":0.28,"y_fr":0.28,"y_near":0.88,"banner_vis":True,"banner_h":0.10})
    _, y_near = c.project_point(0.5, 0.65, 50.0, 26.0, {"y_fl":0.08,"y_fr":0.08,"y_near":0.98,"banner_vis":False,"banner_h":0.01})
    assert y_far < 25.0 and y_near > 45.0

def test_banner_proximity_far_vs_near():
    c = StadiumEnvironmentCalibrator()
    _, y_far = c.project_point(0.5, 0.45, 50.0, 26.0, {"y_fl":0.28,"y_fr":0.28,"y_near":0.88,"banner_vis":True,"banner_h":0.10})
    _, y_near = c.project_point(0.5, 0.65, 50.0, 26.0, {"y_fl":0.08,"y_fr":0.08,"y_near":0.98,"banner_vis":False,"banner_h":0.01})
    assert y_far < 25.0 and y_near > 45.0

def test_longitudinal_series_learner():
    from src.models.analytics.longitudinal_series_learner import record_and_evaluate_series
    s = record_and_evaluate_series("Zimbabwe", "Chile", "TestBlock", pd.DataFrame([{"time_sec":1.0,"xgv":1.2,"speed_mps":3.4}]), "Tapiwa Mafura")
    assert len(s) >= 1 and s["runner_form_index"].iloc[-1] > 50.0

def test_unskew_slanted_defensive_line():
    c = StadiumEnvironmentCalibrator()
    meta = {"y_fl":0.32,"y_fr":0.32,"y_near":0.95,"dx_dy":0.50,"banner_vis":False}
    x_top, _ = c.project_point(0.40, 0.45, 50.0, 26.0, meta)
    x_bot, _ = c.project_point(0.60, 0.85, 50.0, 26.0, meta)
    assert abs(x_top - x_bot) < 2.5
