import numpy as np
import pandas as pd

def infer_opponent_archetype(tracks_df: pd.DataFrame, events_df: pd.DataFrame, o_row: pd.Series, t_opp: str) -> dict:
    f = tracks_df.drop_duplicates("time_sec") if len(tracks_df) > 0 else pd.DataFrame()
    kick_pct = float((f["state"] == "TERRITORIAL_KICK_CHASE").mean()*100.0) if len(f) > 0 else 0.0
    maul_scrum = float(f["state"].isin(["DRIVING_MAUL","SCRUM_PLATFORM"]).mean()*100.0) if len(f) > 0 else 0.0
    ruck_pct = float((f["state"] == "RUCK_BREAKDOWN").mean()*100.0) if len(f) > 0 else 0.0
    avg_gap = float(events_df["gap_m"].mean()) if ("gap_m" in events_df.columns and len(events_df) > 0) else 5.2
    opp_lo = float(o_row.get("dna_lineout_win_pct", 0.82))
    scores = {"Territorial Kick-Pressure": round(kick_pct*1.4 + float(o_row.get("dna_kicks_from_hand",22))*0.8,1), "Forward Maul/Scrum Grind": round(maul_scrum*1.8 + float(o_row.get("dna_mauls_total",5))*2.1,1), "Aggressive Breakdown Rush": round(ruck_pct*1.2 + (10.0 - avg_gap)*2.5,1), "Wide Expansive Continuity": round(avg_gap*3.2 + float(o_row.get("dna_passes",140))*0.12,1)}
    primary = max(scores, key=scores.get)
    vuln = f"Lineout ({opp_lo*100:.1f}% win) + {avg_gap:.1f}m outer-channel spacing"
    return {"opponent": t_opp, "primary_archetype": primary, "archetype_scores": scores, "structural_vulnerability": vuln, "counter_cue": f"Counter {primary}: attack {vuln}"}
