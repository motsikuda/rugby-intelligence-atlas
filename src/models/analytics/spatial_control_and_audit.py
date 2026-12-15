import json, datetime, pathlib
import numpy as np
import pandas as pd

def compute_pitch_control_field(players_only: list, bx: float, by: float) -> dict:
    if len(players_only) == 0:
        return {"our_control_pct": 50.0, "open_corridor_y": 35.0, "corridor_advantage_m": 0.0}
    ys = np.linspace(5.0, 65.0, 13)
    best_y, best_adv, our_wins = 35.0, -99.0, 0
    for y in ys:
        us_t = min([np.hypot(p[2]-bx, p[3]-y)/max(2.5, p[4]+3.5) for p in players_only if p[1]=="Our_XV"] or [8.0])
        op_t = min([np.hypot(p[2]-bx, p[3]-y)/max(2.5, p[4]+3.5) for p in players_only if p[1]=="Opponent_XV"] or [8.0])
        adv = (op_t - us_t) * 5.5
        w = float(np.exp(-((y - by)/18.0)**2)); our_wins += w if adv > 0 else 0.0
        if adv > best_adv: best_adv, best_y = adv, float(y)
    return {"our_control_pct": round(100.0 * our_wins / max(1e-6, float(np.sum(np.exp(-((ys - by)/18.0)**2)))), 1), "open_corridor_y": round(best_y, 1), "corridor_advantage_m": round(best_adv, 1)}

def log_calibration_audit(t_us: str, t_opp: str, win_lbl: str, tracks_df: pd.DataFrame) -> dict:
    f = tracks_df.drop_duplicates("time_sec") if len(tracks_df) > 0 else pd.DataFrame()
    rec = {"ts_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "match": f"{t_us} vs {t_opp}", "window": win_lbl, "law_version_id": "world_rugby_2026_11", "frames": int(len(f)), "mean_calib_conf": round(float(f["calib_conf"].mean()), 3) if "calib_conf" in f.columns and len(f) > 0 else 0.5}
    out = pathlib.Path("data/processed/audit_runs.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as fp: fp.write(json.dumps(rec)+"\n")
    return rec
