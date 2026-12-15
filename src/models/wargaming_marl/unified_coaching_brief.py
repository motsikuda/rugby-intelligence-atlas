import os, joblib
import numpy as np
import pandas as pd

def compute_film_telemetry_deltas(tracks_df, events_df, u_row, o_row, ref_eval, us_gnn, opp_gnn):
    has_video = len(tracks_df) > 0
    avg_spd = float(tracks_df["speed_mps"].mean()) if has_video else 0.0
    high_tempo = float((tracks_df["speed_mps"] > 4.2).mean() * 100.0) if has_video else 0.0
    uniq_f = tracks_df.drop_duplicates("time_sec") if has_video else pd.DataFrame()
    kick_share = float((uniq_f["state"] == "TERRITORIAL_KICK_CHASE").mean() * 100.0) if len(uniq_f) > 0 else 0.0
    obs_fatigue = float(uniq_f["fatigue"].max()) if ("fatigue" in uniq_f.columns and len(uniq_f) > 0) else 0.0
    opp_lo = float(o_row["dna_lineout_win_pct"])
    base_kick = 20 if opp_lo < 0.80 else 5
    rec_kick_shift = int(np.clip(base_kick + (8 if has_video and kick_share < 8.0 else (-5 if kick_share > 22.0 else 0)), -30, 50))
    base_tempo = 25 if (high_tempo >= 30.0 or opp_gnn > us_gnn) else 10
    rec_tempo_shift = int(np.clip(base_tempo + (8 if has_video and high_tempo < 22.0 else 0), -30, 50))
    rec_pen_shift = -30 if ref_eval["jackal_window_sec"] <= 1.3 else -15
    sub_rows = events_df[events_df["state"] == "SUBSTITUTION_WINDOW"] if ("state" in events_df.columns and len(events_df) > 0) else pd.DataFrame()
    sub_clocks = list(dict.fromkeys(sub_rows["clock"].tolist()))[:3] if len(sub_rows) > 0 else []
    return {"has_video": has_video, "avg_spd": avg_spd, "high_tempo": high_tempo, "kick_share": kick_share, "obs_fatigue": obs_fatigue, "rec_kick_shift": rec_kick_shift, "rec_tempo_shift": rec_tempo_shift, "rec_pen_shift": rec_pen_shift, "sub_clocks": sub_clocks}

def generate_layered_intelligence_brief(t_us, t_opp, env_mode, ref_mode, us_23, opp_23, us_gnn, opp_gnn, elo_gap, u_row, o_row, loophole, ref_eval, tracks_df, events_df):
    td = compute_film_telemetry_deltas(tracks_df, events_df, u_row, o_row, ref_eval, us_gnn, opp_gnn)
    seam_count = len(events_df)
    top_ch = events_df["channel"].value_counts().idxmax() if seam_count > 0 else "10-12 / 13 Midfield Seam"
    avg_gap = float(events_df["gap_m"].mean()) if seam_count > 0 else 0.0
    cf = joblib.load("src/models/wargaming_marl/counterfactual_models.joblib")
    opp_lo = float(o_row["dna_lineout_win_pct"])
    rk, rt, rp = td["rec_kick_shift"], td["rec_tempo_shift"], td["rec_pen_shift"]
    rb, rc = {"pre_elo_diff": elo_gap}, {"pre_elo_diff": elo_gap}
    for col in cf["dna_cols"]:
        vu, vo = float(u_row[f"dna_{col}"]), float(o_row[f"dna_{col}"])
        rb[f"dna_{col}_us"], rb[f"dna_{col}_opp"] = vu, vo
        m = (1 + rk/100) if col == "kicks_from_hand" else ((1 + rt/100) if col == "passes" else ((1 + rp/100) if col == "penalties_conceded" else 1.0))
        rc[f"dna_{col}_us"], rc[f"dna_{col}_opp"] = vu * m, vo
    for d in (rb, rc):
        d["inter_kick_vs_lineout"] = d["dna_kicks_from_hand_us"] * (1.0 - d["dna_lineout_win_pct_opp"])
        d["inter_ruck_vs_tackle"] = d["dna_ruck_win_pct_us"] * (1.0 - d["dna_tackle_completion_opp"])
        d["inter_maul_vs_pen"] = d["dna_mauls_total_us"] * d["dna_penalties_conceded_opp"]
        d["inter_tempo_vs_fitness"] = d["dna_passes_us"] * (1.0 - d["dna_possession_opp"] / 100.0)
    base_m = float(cf["margin_model"].predict(pd.DataFrame((rb,))[cf["feature_cols"]])[0])
    opt_m = float(cf["margin_model"].predict(pd.DataFrame((rc,))[cf["feature_cols"]])[0])
    gain = opt_m - base_m
    fins = us_23.iloc[15:20]["player_name"].tolist() if len(us_23) >= 20 else []
    sub_m = int(td["sub_clocks"][0].split(":")[0]) if td["sub_clocks"] else (46 if td["obs_fatigue"] >= 38.0 else (48 if (elo_gap < 0 or td["high_tempo"] > 35.0) else 55))
    sub_n = f"Live Broadcast Sub Rotation at {td['sub_clocks']}" if td["sub_clocks"] else f"Pack Fatigue {td['obs_fatigue']:.1f}% -{GT} Deploy Min {sub_m}"
    brief_md = f"# EXECUTIVE TACTICAL DOSSIER: {t_us.upper()} vs {t_opp.upper()}\n**Conditions:** {env_mode} | **Referee:** {ref_mode} (Jackal: {ref_eval['jackal_window_sec']}s)\n\n### 1. VIDEO EVIDENCE vs PRE-MATCH (LAYER 1 & 2)\n* **Baseline:** Elo `{elo_gap:+.0f}` | GNN `{(us_gnn-opp_gnn):+.2f} pts` | Margin `{base_m:+.1f} pts`\n* **Film Telemetry:** `{len(tracks_df)}` dets (`{td['avg_spd']:.2f} m/s`, `{td['high_tempo']:.1f}%` sprint, `{td['kick_share']:.1f}%` kick, `{td['obs_fatigue']:.1f}%` fatigue)\n* **Seam Target:** `{seam_count}` events (`{avg_gap:.1f}m` gap) in **`{top_ch}`** - target **`#{loophole['jersey_num']} {loophole['player_name']}`**\n\n### 2. SET-PIECE & DISCIPLINE AUDIT\n* **Set-Piece:** {t_opp} lineout **`{opp_lo*100:.1f}%`**; {t_us} discipline **`{u_row['dna_penalties_conceded']:.1f}` pens/80**\n\n### 3. AUTO-CALIBRATED GAMEPLAN & GNN FINISHER TRIGGER\n* **Shifts:** Kicks **`{rk:+d}%`** | Tempo **`{rt:+d}%`** | Penalties **`{rp:+d}%`** -> Net Gain **`{gain:+.1f} pts`** (New Margin: **`{opt_m:+.1f} pts`**)\n* **Finisher Trigger:** {sub_n} — Bench: `{chr(44).join(fins)}`"
    return {"base_margin": base_m, "opt_margin": opt_m, "margin_gain": gain, "sub_minute": sub_m, "telemetry_deltas": td, "brief_md": brief_md}
