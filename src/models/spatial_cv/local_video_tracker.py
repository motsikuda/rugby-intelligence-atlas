import os
import cv2
import imageio.v3 as iio
import numpy as np
import pandas as pd
from ultralytics import YOLO

def process_rugby_video(input_mp4: str, out_mp4: str = "data/processed/annotated_rugby_clip.mp4", out_parquet: str = "data/processed/tracked_rugby_clip.parquet", max_frames: int = 180):
    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(input_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    src_pts = np.float32(((w * 0.15, h * 0.25), (w * 0.85, h * 0.25), (w * 0.98, h * 0.90), (w * 0.02, h * 0.90)))
    dst_pts = np.float32(((20.0, 0.0), (80.0, 0.0), (80.0, 70.0), (20.0, 70.0)))
    H_mat, _ = cv2.findHomography(src_pts, dst_pts)

    rgb_frames, records = [], []
    frame_idx = 0
    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        results = model.track(frame, persist=True, classes=(0, 32), verbose=False)
        vis = frame.copy()
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()
            cls_ids = results[0].boxes.cls.int().cpu().tolist()
            for box, tid, cid in zip(boxes, ids, cls_ids):
                x1, y1, x2, y2 = map(int, box)
                pt = np.array(((((x1 + x2) / 2.0, float(y2)),),), dtype=np.float32)
                pxy = cv2.perspectiveTransform(pt, H_mat)[0][0]
                px, py = float(np.clip(pxy[0], 0.0, 100.0)), float(np.clip(pxy[1], 0.0, 70.0))
                crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
                lum = float(np.mean(crop)) if crop.size > 0 else 128.0
                entity = "ball" if cid == 32 else ("team_light" if lum > 125 else "team_dark")
                color = (0, 215, 255) if cid == 32 else ((255, 220, 0) if lum > 125 else (60, 80, 255))
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis, f"ID:{tid} ({px:.0f}m,{py:.0f}m)", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                records.append({"frame": frame_idx, "time_sec": round(frame_idx / fps, 2), "track_id": tid, "entity": entity, "x_m": round(px, 2), "y_m": round(py, 2)})
        rgb_frames.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        frame_idx += 1
    cap.release()
    if rgb_frames:
        iio.imwrite(out_mp4, rgb_frames, fps=fps, codec="libx264")
    pd.DataFrame(records).to_parquet(out_parquet, index=False)
    print(f"Encoded {len(rgb_frames)} H.264 frames -> {out_mp4} ({len(records):,} YOLOv8 detections)")
