import os, subprocess
import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
from ultralytics import YOLO

class TacticalVisionEngine:
    def __init__(self, weights_path: str = "yolov8n.pt"):
        self.model = YOLO(weights_path)
        self.H = np.array([
            [0.095, 0.015, 4.0],
            [-0.005, 0.115, 2.0],
            [0.0001, 0.0004, 1.0]
        ], dtype=np.float32)

    def stream_analyze_video(
        self, video_path: str, sample_fps: float = 3.0,
        start_sec: float = 0.0, end_sec: float = 5600.0,
        render_preview: bool = True, progress_cb=None
    ) -> dict:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        total_vid_sec = total_frames / src_fps if total_frames > 0 else end_sec

        s_sec = max(0.0, float(start_sec))
        e_sec = min(float(end_sec), total_vid_sec) if total_vid_sec > 0 else float(end_sec)
        start_f = int(s_sec * src_fps)
        end_f = int(e_sec * src_fps)
        stride = max(1, int(round(src_fps / sample_fps)))

        if start_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

        raw_preview = "data/processed/raw_vision_preview.mp4"
        final_preview = "data/processed/annotated_rugby_clip.mp4"
        writer = cv2.VideoWriter(raw_preview, cv2.VideoWriter_fourcc(*"mp4v"), sample_fps, (w, h)) if render_preview else None

        rows, events = [], []
        prev_centroids = {}
        frame_idx, sampled_idx = start_f, 0
        span_frames = max(1, end_f - start_f)

        while frame_idx < end_f:
            ret, frame = cap.read()
            if not ret:
                break
            if (frame_idx - start_f) % stride != 0:
                frame_idx += 1
                continue

            t_sec = round(frame_idx / src_fps, 2)
            res = self.model.track(frame, persist=True, classes=[0], conf=0.30, verbose=False)
            frame_players = []

            if res and res[0].boxes is not None and res[0].boxes.id is not None:
                boxes = res[0].boxes.xyxy.cpu().numpy()
                ids = res[0].boxes.id.int().cpu().tolist()
                for box, tid in zip(boxes, ids):
                    x1, y1, x2, y2 = map(int, box)
                    foot_x, foot_y = (x1 + x2) / 2.0, float(y2)
                    norm_x, norm_y = (foot_x / max(w, 1)) * 1280.0, (foot_y / max(h, 1)) * 720.0
                    pt = np.array([[[norm_x, norm_y]]], dtype=np.float32)
                    mapped = cv2.perspectiveTransform(pt, self.H)[0][0]
                    xm = float(np.clip(mapped[0], 0.0, 100.0))
                    ym = float(np.clip(mapped[1], 0.0, 70.0))

                    speed_mps = 0.0
                    if tid in prev_centroids:
                        px, py, pt_sec = prev_centroids[tid]
                        dt = max(0.1, t_sec - pt_sec)
                        raw_spd = float(np.hypot(xm - px, ym - py) / dt)
                        speed_mps = raw_spd if raw_spd <= 10.5 else 0.0
                    prev_centroids[tid] = (xm, ym, t_sec)
                    frame_players.append((tid, xm, ym, speed_mps, (x1, y1, x2, y2)))

            if len(frame_players) >= 4:
                med_x = float(np.median([p[1] for p in frame_players]))
                defenders = sorted([p for p in frame_players if p[1] >= med_x], key=lambda p: p[2])
                max_gap, gap_y = 0.0, 35.0
                for i in range(len(defenders) - 1):
                    dy = defenders[i + 1][2] - defenders[i][2]
                    if 4.8 <= dy <= 13.5 and dy > max_gap:
                        max_gap = dy
                        gap_y = (defenders[i + 1][2] + defenders[i][2]) / 2.0

                if 4.8 <= max_gap <= 13.5 and (len(events) == 0 or (t_sec - events[-1]["time_sec"]) >= 4.0):
                    channel = "Left Touchline Channel" if gap_y < 22 else ("Right Touchline Channel" if gap_y > 48 else "10-12 / 13 Midfield Seam")
                    half_tag = "1st Half" if t_sec < 2580 else "2nd Half"
                    events.append({
                        "time_sec": t_sec,
                        "half": half_tag,
                        "clock": f"{int(t_sec//60):02d}:{int(t_sec%60):02d}",
                        "gap_m": round(max_gap, 1),
                        "channel": channel,
                        "call": f"[{half_tag} {int(t_sec//60):02d}:{int(t_sec%60):02d}] Seam {max_gap:.1f}m in {channel} — attack flat off #9!"
                    })

                for tid, xm, ym, spd, (x1, y1, x2, y2) in frame_players:
                    side = "Defense_Line" if xm >= med_x else "Attack_Pod"
                    rows.append({
                        "sampled_idx": sampled_idx, "time_sec": t_sec,
                        "clock": f"{int(t_sec//60):02d}:{int(t_sec%60):02d}",
                        "track_id": tid, "side": side, "x_m": round(xm, 2), "y_m": round(ym, 2), "speed_mps": round(spd, 2)
                    })
                    if writer is not None:
                        color = (60, 76, 231) if side == "Defense_Line" else (46, 204, 113)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f"#{tid}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

                if writer is not None:
                    cv2.putText(frame, f"MATCH {int(t_sec//60):02d}:{int(t_sec%60):02d} | Tracked: {len(frame_players)} | Seam: {max_gap:.1f}m", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 220), 2)

            if writer is not None:
                writer.write(frame)
            if progress_cb is not None and sampled_idx % 5 == 0:
                pct = min(0.99, (frame_idx - start_f) / span_frames)
                progress_cb(pct, f"Analyzing {int(t_sec//60):02d}:{int(t_sec%60):02d} / {int(e_sec//60):02d}:{int(e_sec%60):02d} | Seams found: {len(events)}")

            sampled_idx += 1
            frame_idx += 1

        cap.release()
        if writer is not None:
            if progress_cb is not None:
                progress_cb(0.99, "Encoding H.264 broadcast preview...")
            writer.release()
            ff = imageio_ffmpeg.get_ffmpeg_exe()
            subprocess.run([ff, "-y", "-i", raw_preview, "-c:v", "libx264", "-pix_fmt", "yuv420p", final_preview], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        df_tracks = pd.DataFrame(rows)
        df_events = pd.DataFrame(events)
        df_tracks.to_parquet("data/processed/tactical_match_telemetry.parquet", index=False)
        df_events.to_parquet("data/processed/tactical_match_events.parquet", index=False)

        if progress_cb is not None:
            progress_cb(1.0, f"Complete! Analyzed {sampled_idx} frames & logged {len(df_events)} spatial seams.")
        return {"frames_analyzed": sampled_idx, "seams_detected": len(df_events), "events": df_events}
