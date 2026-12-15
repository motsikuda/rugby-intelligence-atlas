import os, datetime
import numpy as np
import pandas as pd

SERIES_PATH = "data/processed/longitudinal_series_memory.parquet"

def record_and_evaluate_series(t_us: str, t_opp: str, win_lbl: str, win_tracks: pd.DataFrame, star_runner: str) -> pd.DataFrame:
    df_hist = pd.read_parquet(SERIES_PATH) if os.path.exists(SERIES_PATH) else pd.DataFrame()
    f = win_tracks.drop_duplicates("time_sec") if len(win_tracks) > 0 else pd.DataFrame()
    g_num = int(len(df_hist[df_hist["team"] == t_us]) + 1) if len(df_hist) > 0 else 1
    m_xgv = round(float(f["xgv"].mean()), 2) if ("xgv" in f.columns and len(f) > 0) else 0.45
    m_spd = round(float(win_tracks["speed_mps"].mean()), 2) if ("speed_mps" in win_tracks.columns and len(win_tracks) > 0) else 2.85
    form_idx = round(50.0 + m_xgv * 12.0 + (m_spd - 2.5) * 8.0, 1)
    row = pd.DataFrame([{"game_num": g_num, "team": t_us, "opponent": t_opp, "window": win_lbl, "mean_xgv": m_xgv, "avg_speed_mps": m_spd, "strike_runner": star_runner, "runner_form_index": form_idx}])
    out = pd.concat([df_hist, row], ignore_index=True).tail(40)
    os.makedirs("data/processed", exist_ok=True)
    out.to_parquet(SERIES_PATH, index=False)
    return out[out["team"] == t_us].tail(8).reset_index(drop=True)
