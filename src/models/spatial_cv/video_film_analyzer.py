import os
import numpy as np
import pandas as pd

class BroadcastFilmAnalyzer:
    """Ingests Colab YOLOv8+Homography .parquet OR generates multi-frame 15v15 phase telemetry."""

    def load_or_simulate_clip(self, parquet_path: str = "data/processed/tracked_rugby_clip.parquet") -> pd.DataFrame:
        if os.path.exists(parquet_path):
            df = pd.read_parquet(parquet_path)
            if len(df) > 0:
                return df

        # Generate a realistic 25-frame (5-second) 15v15 phase progression (ruck clearance -> 10-12 switch -> edge break)
        rng = np.random.default_rng(42)
        frames = []
        base_att = np.array([
            [40.0, 35.0], [38.5, 36.0], [34.0, 43.0], [37.0, 39.0], [36.5, 41.5],
            [36.0, 37.5], [35.0, 48.0], [34.5, 51.0], [34.0, 54.0], [38.0, 29.0],
            [31.5, 50.0], [29.5, 57.0], [28.0, 65.0], [33.0, 19.0], [22.0, 41.0]
        ])
        base_def = np.array([
            [41.5, 17.0], [41.5, 24.0], [41.5, 31.0], [42.0, 36.5], [42.5, 40.5],
            [43.2, 44.5], [44.8, 49.5], [42.2, 56.0], [41.8, 61.0], [41.5, 66.0],
            [55.0, 40.0], [65.0, 21.0], [61.0, 61.0], [73.0, 37.0], [69.0, 47.0]
        ])
        ball_xy = np.array([39.5, 35.2])

        for f in range(25):
            t = round(f * 0.2, 2)
            # Attack advances & shifts width right; shooting 13 creates dog-leg gap
            att_step = base_att + np.column_stack([np.full(15, f * 0.55), np.full(15, f * 0.22)])
            att_step[11, 0] += f * 0.35  # 13 hitting gap
            def_step = base_def + np.column_stack([np.full(15, -f * 0.28), np.full(15, f * 0.15)])
            def_step[6, 0] -= f * 0.35   # Shooting defender over-commits
            b_pos = ball_xy + np.array([f * 0.65, f * 0.85])

            for pid in range(15):
                frames.append({"frame": f, "time_sec": t, "track_id": pid + 1, "entity": "team_attack", "x_m": round(float(att_step[pid, 0]), 2), "y_m": round(float(np.clip(att_step[pid, 1], 1, 69)), 2)})
                frames.append({"frame": f, "time_sec": t, "track_id": pid + 16, "entity": "team_defense", "x_m": round(float(def_step[pid, 0]), 2), "y_m": round(float(np.clip(def_step[pid, 1], 1, 69)), 2)})
            frames.append({"frame": f, "time_sec": t, "track_id": 99, "entity": "ball", "x_m": round(float(b_pos[0]), 2), "y_m": round(float(np.clip(b_pos[1], 1, 69)), 2)})

        return pd.DataFrame(frames)

    def compute_line_metrics(self, df: pd.DataFrame) -> dict:
        defs = df[df["entity"].isin(["team_defense", "team_dark"])].sort_values(["track_id", "frame"])
        defs["dx"] = defs.groupby("track_id")["x_m"].diff()
        defs["dt"] = defs.groupby("track_id")["time_sec"].diff().replace(0, np.nan)
        defs["speed_mps"] = (defs["dx"].abs() / defs["dt"]).clip(0, 10.5)
        avg_line_speed = float(defs["speed_mps"].mean()) if defs["speed_mps"].notna().any() else 4.2

        mid_f = df[(df["frame"] == df["frame"].median()) & (df["entity"].isin(["team_defense", "team_dark"]))].sort_values("y_m")
        max_gap = float(mid_f["y_m"].diff().max()) if len(mid_f) > 1 else 6.5
        return {"avg_def_line_speed_mps": round(avg_line_speed, 2), "max_defensive_gap_m": round(max_gap, 2)}

if __name__ == "__main__":
    fa = BroadcastFilmAnalyzer()
    clip = fa.load_or_simulate_clip()
    print("Film Telemetry Metrics:", fa.compute_line_metrics(clip), "| Frames:", clip["frame"].nunique())
