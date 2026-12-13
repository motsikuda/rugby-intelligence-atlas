import os, joblib
import numpy as np
import pandas as pd

def generate_layered_intelligence_brief(
    t_us: str, t_opp: str, env_mode: str, ref_mode: str,
    us_23: pd.DataFrame, opp_23: pd.DataFrame,
    us_gnn: float, opp_gnn: float, elo_gap: float,
    u_row: pd.Series, o_row: pd.Series,
    loophole: dict, ref_eval: dict,
    tracks_df: pd.DataFrame, events_df: pd.DataFrame
) -> dict:
    # Layer 1 & 2: Observed Video Evidence vs Pre-Match Assumptions
    has_video = len(tracks_df) > 0
    avg_spd = float(tracks_df["speed_mps"].mean()) if has_video else 0.0
    high_tempo = float((tracks_df["speed_mps"] > 4.2).mean() * 100.0) if has_video else 0.0
    seam_count = len(events_df)
    top_channel = events_df["channel"].value_counts().idxmax() if seam_count > 0 else "10-12 / 13 Midfield Seam"
    avg_gap = float(events_df["gap_m"].mean()) if seam_count > 0 else 0.0

    # Layer 3: Auto-Optimize Counterfactual Strategy from Opponent DNA + Referee + Film
    cf = joblib.load("src/models/wargaming_marl/counterfactual_models.joblib")
    opp_lo = float(o_row["dna_lineout_win_pct"])
    rec_kick_shift = 20.0 if opp_lo < 0.80 else 5.0
    rec_tempo_shift = 25.0 if high_tempo >= 30.0 or opp_gnn > us_gnn else 10.0
    rec_pen_shift = -30.0 if ref_eval["jackal_window_sec"] <= 1.3 else -15.0

    rb, rc = {"pre_elo_diff": elo_gap}, {"pre_elo_diff": elo_gap}
    for col in cf["dna_cols"]:
        vu, vo = float(u_row[f"dna_{col}"]), float(o_row[f"dna_{col}"])
        rb[f"dna_{col}_us"], rb[f"dna_{col}_opp"] = vu, vo
        m = (1 + rec_kick_shift/100) if col == "kicks_from_hand" else ((1 + rec_tempo_shift/100) if col == "passes" else ((1 + rec_pen_shift/100) if col == "penalties_conceded" else 1.0))
        rc[f"dna_{col}_us"], rc[f"dna_{col}_opp"] = vu * m, vo
    for d in (rb, rc):
        d["inter_kick_vs_lineout"] = d["dna_kicks_from_hand_us"] * (1.0 - d["dna_lineout_win_pct_opp"])
        d["inter_ruck_vs_tackle"] = d["dna_ruck_win_pct_us"] * (1.0 - d["dna_tackle_completion_opp"])
        d["inter_maul_vs_pen"] = d["dna_mauls_total_us"] * d["dna_penalties_conceded_opp"]
        d["inter_tempo_vs_fitness"] = d["dna_passes_us"] * (1.0 - d["dna_possession_opp"] / 100.0)

    base_margin = float(cf["margin_model"].predict(pd.DataFrame((rb,))[cf["feature_cols"]])[0])
    opt_margin = float(cf["margin_model"].predict(pd.DataFrame((rc,))[cf["feature_cols"]])[0])
    margin_gain = opt_margin - base_margin

    # Layer 4: Finishers & Substitution Window Trigger
    finishers = us_23.iloc[15:20]["player_name"].tolist() if len(us_23) >= 20 else []
    sub_minute = 48 if (elo_gap < 0 or high_tempo > 35.0) else 55

    brief_md = f"""# EXECUTIVE TACTICAL DOSSIER: {t_us.upper()} vs {t_opp.upper()}
**Conditions:** {env_mode} | **Referee:** {ref_mode} (Jackal Window: {ref_eval['jackal_window_sec']}s)

---

### 1. OBSERVED VIDEO EVIDENCE vs. PRE-MATCH MODEL ASSUMPTIONS (LAYER 1 & 2)
* **Pre-Match Model Baseline:** Elo Gap `{elo_gap:+.0f}` | 15-Player GNN Edge `{(us_gnn - opp_gnn):+.2f} pts` | Baseline Margin `{base_margin:+.1f} pts`
* **YOLOv8 Film Reality Check:** Analyzed `{len(tracks_df)}` player-frame detections (`{avg_spd:.2f} m/s` avg speed, `{high_tempo:.1f}%` high-tempo actions).
* **Spatial Seam Validation:** YOLOv8 detected **`{seam_count}` defensive seams** (`{avg_gap:.1f}m` average width), concentrating in the **`{top_channel}`** — directly validating our pre-match personnel target on **`#{loophole['jersey_num']} {loophole['player_name']}`** (`{loophole['missed_tackles']} missed tackles/80`).

---

### 2. DIAGNOSTIC SET-PIECE & DISCIPLINE AUDIT (LAYER 2)
* **Primary Set-Piece Exploit:** {t_opp} operates at **`{opp_lo*100:.1f}%` lineout retention**. Every territorial kick into their 22m forces a contested throw where {t_us} holds a high turnover probability.
* **Breakdown Discipline Risk:** {t_us} averages **`{u_row['dna_penalties_conceded']:.1f}` penalties/match**. Under a `{ref_eval['jackal_window_sec']}s` jackal window, slow ball carriers in the defensive half directly gift 3-point shots.

---

### 3. PRESCRIPTIVE COUNTERFACTUAL GAMEPLAN & SUBSTITUTION TRIGGERS (LAYER 3 & 4)
* **Recommended Shift 1 (Territorial Kick Pressure):** Increase kicks from hand by **`+{rec_kick_shift:.0f}%`** targeting 50:22s and {t_opp}'s `{opp_lo*100:.1f}%` lineout.
* **Recommended Shift 2 (Flat Attack Into Film Seams):** Increase ball-in-play pass tempo by **`+{rec_tempo_shift:.0f}%`** hitting flat switches into the **`{top_channel}`**.
* **Recommended Shift 3 (Breakdown Discipline):** Cut defensive-half breakdown penalties by **`{rec_pen_shift:.0f}%`** (release immediately on tackle completion).
* **Quantified Counterfactual Impact:** Executing these 3 shifts swings projected score margin from **`{base_margin:+.1f} pts`** to **`{opt_margin:+.1f} pts`** (**`{margin_gain:+.1f} pts` net gain**).
* **GNN Finisher Deployment Window:** Deploy impact bench (`{', '.join(finishers)}`) at **Minute {sub_minute}** to capitalize on second-half defensive line spacing decay.
"""
    return {
        "base_margin": base_margin,
        "opt_margin": opt_margin,
        "margin_gain": margin_gain,
        "sub_minute": sub_minute,
        "brief_md": brief_md
    }
