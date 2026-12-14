import numpy as np, pandas as pd
from src.models.spatial_cv.kit_aware_vision import KitAwareVisionEngine
from src.models.spatial_cv.team_kit_and_memory import TacticalExperienceBank

def run_full_audit(video_path="data/raw/zim_v_chile_full.mp4"):
    eng = KitAwareVisionEngine()
    clips = [
        ("Clip 1: 1st-Half Goal-Line Defense (31:15-31:35)", 1875.0, 1895.0),
        ("Clip 2: 2nd-Half Kickoff and Phase (43:25-43:45)", 2605.0, 2625.0),
        ("Clip 3: 2nd-Half Goal-Line Scrum (47:20-47:40)", 2840.0, 2860.0),
        ("Clip 4: Lineout and Comeback Maul (47:50-48:15)", 2870.0, 2895.0),
    ]
    print("="*78)
    print("RUGBY INTELLIGENCE COMMAND OS - MULTI-CLIP REVERSE-ENGINEERING AUDIT")
    print("="*78)
    for label, s_sec, e_sec in clips:
        res = eng.analyze_match_window(video_path, "Zimbabwe", "Chile", start_sec=s_sec, end_sec=e_sec, sample_fps=2.0, render_preview=False)
        tr, ev = res["tracks"], res["events"]
        print(f"\n--- {label} - Rows: {len(tr)} - Events: {len(ev)}")
        if len(tr) == 0:
            print("  [ERROR] Zero rows extracted!")
            continue
        lab_dist = float(np.linalg.norm(eng.cal.us_lab - eng.cal.opp_lab)) if (eng.cal.us_lab is not None and eng.cal.opp_lab is not None) else 0.0
        print(f"  [1. ENV CALIBRATION] CIE-LAB Kit Separation: {lab_dist:.1f} (Target gt 25.0)")
        print(f"  [2. SPATIAL BOUNDS]  X: {tr['x_m'].min():.1f}m..{tr['x_m'].max():.1f}m - Y: {tr['y_m'].min():.1f}m..{tr['y_m'].max():.1f}m")
        print(f"  [3. KIT RATIO]       {tr['side'].value_counts().to_dict()}")
        print(f"  [4. ATK vs DEF]      {tr.drop_duplicates('time_sec')['possession'].value_counts().to_dict()}")
        print(f"  [5. STATES FIRED]    {tr.drop_duplicates('time_sec')['state'].value_counts().to_dict()}")
        print(f"  [6. ZONES TRIANG.]   {tr.drop_duplicates('time_sec')['zone_tag'].value_counts().to_dict()}")
        last_r = tr.iloc[-1]
        print(f"  [7. LIVE ANALYTICS]  Tackles={last_r.get('tackles',0)} - Linebreaks={last_r.get('linebreaks',0)} - Fatigue={last_r.get('fatigue',0)}% - TryProb={last_r.get('try_prob',0)}%")
    ucb = TacticalExperienceBank().df
    print("\n--- [8. DOWNSTREAM UCB1 SELF-LEARNING POSTERIOR STATE]")
    print(ucb[['state', 'tactic', 'trials', 'avg_gain_m', 'success_rate']].to_string(index=False))

if __name__ == "__main__":
    run_full_audit()
