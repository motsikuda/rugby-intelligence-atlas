import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

def analyze_pack_topology(players_only: list, bx: float, by: float) -> dict:
    if len(players_only) < 3:
        return {"topo_state": "SPARSE", "hull_area": 0.0, "collinearity": 1.0, "local_overload": 0, "stretch_idx": 0.0}
    pts = np.array([[p[2], p[3]] for p in players_only], dtype=float)
    centroid = pts.mean(axis=0)
    stretch_idx = float(np.mean(np.linalg.norm(pts - centroid, axis=1)))
    pack = sorted(players_only, key=lambda p: np.hypot(p[2]-bx, p[3]-by))[:min(8, len(players_only))]
    p_xy = np.array([[p[2], p[3]] for p in pack], dtype=float)
    cov = np.cov(p_xy.T) if len(p_xy) >= 3 else np.eye(2)
    evals = np.sort(np.linalg.eigvalsh(cov))
    collin = float(evals[-1] / max(0.15, evals[0]))
    try: hull_area = float(ConvexHull(p_xy, qhull_options="QJ").volume) if len(p_xy) >= 4 else 12.0
    except Exception: hull_area = 4.0
    near = [p for p in players_only if np.hypot(p[2]-bx, p[3]-by) <= 12.0]
    overload = sum(1 if p[1]=="Our_XV" else -1 for p in near)
    return {"topo_state": "LINEOUT_CHAIN" if (collin >= 3.8 and hull_area < 36.0) else ("TIGHT_CLUSTER" if hull_area < 24.0 else "OPEN_SPREAD"), "hull_area": round(hull_area,1), "collinearity": round(collin,2), "local_overload": int(overload), "stretch_idx": round(stretch_idx,1)}

def rts_smooth_trajectory(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0: return df
    out = df.copy()
    f = out.drop_duplicates("time_sec").sort_values("time_sec").copy()
    w = np.square(f["calib_conf"].fillna(0.5).clip(0.15, 1.0).values)
    ic = (f["state"] == "CLOSEUP_CUT").values if "state" in f.columns else np.zeros(len(f), dtype=bool)
    bx = f["ball_x"].where(~ic).ffill().bfill().fillna(50.0).values.copy()
    by = f["ball_y"].where(~ic).ffill().bfill().fillna(35.0).values.copy()
    for i in range(1, len(bx)):
        a = float(w[i] / (w[i] + 0.35))
        dx, dy = float(np.clip(bx[i]-bx[i-1], -7.0, 7.0)), float(np.clip(by[i]-by[i-1], -5.5, 5.5)); bx[i], by[i] = bx[i-1] + a*dx, by[i-1] + a*dy
    for i in range(len(bx)-2, -1, -1):
        if w[i+1] > w[i] * 1.4:
            bx[i], by[i] = 0.55*bx[i] + 0.45*bx[i+1], 0.55*by[i] + 0.45*by[i+1]
    mp_x, mp_y = dict(zip(f["time_sec"], np.round(bx,2))), dict(zip(f["time_sec"], np.round(by,2)))
    out["ball_x_rts"] = out["time_sec"].map(mp_x)
    out["ball_y_rts"] = out["time_sec"].map(mp_y)
    out["evidence_state"] = np.where(out["calib_conf"].fillna(0.5) >= 0.65, "OBSERVED", np.where(out["calib_conf"].fillna(0.5) >= 0.45, "INFERRED", "LOW_CONF_HOLD"))
    return out

def compute_xgv_state(ball_x: float, attack_dir: int, overload: int, state: str) -> float:
    prog = (ball_x / 100.0) if attack_dir == 1 else ((100.0 - ball_x) / 100.0)
    bonus = 0.12 if "LINEOUT" in state or "MAUL" in state else (-0.08 if "DEF" in state else 0.0)
    return round(float(np.clip(-1.5 + 4.2 * prog + 0.18 * overload + bonus, -3.0, 4.5)), 2)
