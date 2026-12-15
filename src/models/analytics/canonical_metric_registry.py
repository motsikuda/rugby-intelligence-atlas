import numpy as np
import pandas as pd

METRIC_REGISTRY = {
    "territorial_share_pct": {"unit": "%", "denom": "wide_frames", "status": "validated", "ver": "1.0"},
    "opp_22m_entries": {"unit": "entries", "denom": "10m_window", "status": "validated", "ver": "1.0"},
    "mean_stretch_index_m": {"unit": "m", "denom": "tracked_frames", "status": "provisional", "ver": "1.0"},
    "net_xgv_delta": {"unit": "xGV", "denom": "window_span", "status": "provisional", "ver": "1.0"},
    "observed_coverage_pct": {"unit": "%", "denom": "total_frames", "status": "validated", "ver": "1.0"},
}

def compute_window_metrics(win_tracks: pd.DataFrame, t_us: str):
    if len(win_tracks) == 0: return pd.DataFrame()
    f = win_tracks.drop_duplicates("time_sec").sort_values("time_sec")
    n = max(1, len(f))
    bx = f["ball_x_rts"] if "ball_x_rts" in f.columns else f["ball_x"]
    in_opp = ((f["attack_dir"] == 1) & (bx > 50.0)) | ((f["attack_dir"] == -1) & (bx < 50.0))
    in_22 = ((f["attack_dir"] == 1) & (bx > 78.0)) | ((f["attack_dir"] == -1) & (bx < 22.0))
    entries = int((in_22 & (~in_22.shift(1, fill_value=False))).sum())
    stretch = round(float(f["stretch_idx"].mean()), 2) if "stretch_idx" in f.columns else None
    xgv_d = round(float(f["xgv"].iloc[-1] - f["xgv"].iloc[0]), 2) if ("xgv" in f.columns and len(f) > 1) else 0.0
    obs_pct = round(float((f["evidence_state"] == "OBSERVED").mean()*100.0), 1) if "evidence_state" in f.columns else 0.0
    return pd.DataFrame([{"metric":"Territorial Share","value":round(float(in_opp.mean()*100.0),1),"unit":"%","denom":f"{n} frames","status":"validated"},{"metric":"Opp 22m Entries","value":entries,"unit":"entries","denom":"10m window","status":"validated"},{"metric":"Team Stretch Index","value":stretch,"unit":"m","denom":f"{n} frames","status":"provisional"},{"metric":"Net xGV Trajectory","value":xgv_d,"unit":"xGV","denom":"window_span","status":"provisional"},{"metric":"Observed Coverage","value":obs_pct,"unit":"%","denom":f"{n} frames","status":"validated"}])

def compute_window_metrics(win_tracks: pd.DataFrame, t_us: str):
    if len(win_tracks) == 0: return pd.DataFrame()
    f = win_tracks.drop_duplicates("time_sec").sort_values("time_sec")
    n = max(1, len(f))
    bx = f["ball_x_rts"] if "ball_x_rts" in f.columns else f["ball_x"]
    in_opp = ((f["attack_dir"] == 1) & (bx > 50.0)) | ((f["attack_dir"] == -1) & (bx < 50.0))
    in_22 = ((f["attack_dir"] == 1) & (bx > 78.0)) | ((f["attack_dir"] == -1) & (bx < 22.0))
    entries = int((in_22 & (~in_22.shift(1, fill_value=False))).sum())
    stretch = round(float(f["stretch_idx"].mean()), 2) if "stretch_idx" in f.columns else None
    xgv_d = round(float(f["xgv"].iloc[-1] - f["xgv"].iloc[0]), 2) if ("xgv" in f.columns and len(f) > 1) else 0.0
    obs_pct = round(float((f["evidence_state"] == "OBSERVED").mean()*100.0), 1) if "evidence_state" in f.columns else 0.0
    return pd.DataFrame([{"metric":"Territorial Share","value":round(float(in_opp.mean()*100.0),1),"unit":"%","denom":f"{n} frames","status":"validated"},{"metric":"Opp 22m Entries","value":entries,"unit":"entries","denom":"10m window","status":"validated"},{"metric":"Team Stretch Index","value":stretch,"unit":"m","denom":f"{n} frames","status":"provisional"},{"metric":"Net xGV Trajectory","value":xgv_d,"unit":"xGV","denom":"window_span","status":"provisional"},{"metric":"Observed Coverage","value":obs_pct,"unit":"%","denom":f"{n} frames","status":"validated"}])
