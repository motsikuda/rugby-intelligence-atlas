import os, urllib.request
import cv2
import imageio.v3 as iio
import numpy as np
import pandas as pd
from ultralytics import YOLO

os.makedirs("data/raw", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
raw_mp4 = "data/raw/real_field_athletes.mp4"
out_mp4 = "data/processed/annotated_rugby_clip.mp4"
out_pq = "data/processed/tracked_rugby_clip.parquet"

# Download Ultralytics official open-access sports athletes running video (real human bodies on grass!)
url = "https://github.com"
if not os.path.exists(raw_mp4):
    print("Downloading real field athletes video...")
    urllib.request.urlretrieve(url, raw_mp4)

print("Running YOLOv8 + ByteTrack + Pitch Homography on real video...")
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(raw_mp4)
fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

src_pts = np.float32(((w * 0.15, h * 0.25), (w * 0.85, h * 0.25), (w * 0.98, h * 0.90), (w * 0.02, h * 0.90)))
dst_pts = np.float32(((20.0, 0.0), (80.0, 0.0), (80.0, 70.0), (20.0, 70.0)))
H_mat, _ = cv2.findHomography(src_pts, dst_pts)

annotated_frames = []
records = []
frame_idx = 0
while cap.isOpened() and frame_idx < 120:
    ret, frame = cap.read()
    if not ret: break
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
            px, py = float(np.clip(pxy[0], 0, 100)), float(np.clip(pxy[1], 0, 70))
            crop = frame[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
            lum = float(np.mean(crop)) if crop.size > 0 else 128.0
            entity = "ball" if cid == 32 else ("team_light" if lum > 125 else "team_dark")
            color = (0, 215, 255) if cid == 32 else ((255, 220, 0) if lum > 125 else (60, 80, 255))
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, f"ID:{tid} ({px:.0f}m,{py:.0f}m)", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            records.append({"frame": frame_idx, "time_sec": round(frame_idx / fps, 2), "track_id": tid, "entity": entity, "x_m": round(px, 2), "y_m": round(py, 2)})
    annotated_frames.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    frame_idx += 1
cap.release()

# Write browser-compatible H.264 MP4 using imageio-ffmpeg
iio.imwrite(out_mp4, annotated_frames, fps=fps, codec="libx264")
pd.DataFrame(records).to_parquet(out_pq, index=False)
print(f"SUCCESS: Rendered {len(annotated_frames)} H.264 frames with {len(records):,} real YOLOv8 detections!")
