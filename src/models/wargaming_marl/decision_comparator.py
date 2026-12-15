import numpy as np
import pandas as pd

def evaluate_penalty_options(dist_m: float, u_row: pd.Series, o_row: pd.Series, ref_eval: dict, score_diff: float = 0.0, mins_left: float = 25.0) -> pd.DataFrame:
    d = float(np.clip(dist_m, 5.0, 65.0))
    p_kick = float(np.clip(0.94 - 0.014 * max(0.0, d - 15.0), 0.05, 0.95))
    ep_posts = round(3.0 * p_kick - 0.35 * (1.0 - p_kick), 2)
    lo_win = float(np.clip(u_row.get("dna_lineout_win_pct", 0.84) - 0.35*(1.0 - o_row.get("dna_lineout_win_pct", 0.80)), 0.45, 0.96))
    p_try_lo = float(np.clip(lo_win * (0.58 - 0.008 * max(0.0, d - 5.0)), 0.08, 0.65))
    ep_lineout = round(6.1 * p_try_lo, 2)
    sc_win = float(np.clip(u_row.get("dna_scrum_win_pct", 0.88), 0.50, 0.97))
    ep_scrum = round(6.1 * sc_win * (0.48 - 0.007 * max(0.0, d - 5.0)), 2)
    jackal_pen = 0.82 if ref_eval.get("jackal_window_sec", 1.6) > 1.4 else 0.62
    ep_tap = round(6.1 * jackal_pen * (0.36 - 0.006 * max(0.0, d - 5.0)), 2)
    rows = [
        {"action": "Kick at Goal (3 pts)", "expected_pts_ep": ep_posts, "success_prob_pct": round(p_kick*100,1), "uncertainty_band": "±0.35 EP", "model_basis": "Counterfactual Ballistic + Wind Prior"},
        {"action": "Kick to Touch / Lineout Maul", "expected_pts_ep": ep_lineout, "success_prob_pct": round(p_try_lo*100,1), "uncertainty_band": "±0.75 EP", "model_basis": "Observed Lineout + Maul Conversion"},
        {"action": "Opt for Scrum Platform", "expected_pts_ep": ep_scrum, "success_prob_pct": round(sc_win*100,1), "uncertainty_band": "±0.65 EP", "model_basis": "Set-Piece Dominance + 13-Man Space"},
        {"action": "Quick Tap-and-Go", "expected_pts_ep": ep_tap, "success_prob_pct": round(jackal_pen*100,1), "uncertainty_band": "±0.85 EP", "model_basis": "Ref Jackal Window + Unset Line"},
    ]
    return pd.DataFrame(rows).sort_values("expected_pts_ep", ascending=False).reset_index(drop=True)
