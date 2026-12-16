import os, glob, shutil, cv2, yaml
import numpy as np
from ultralytics import YOLO
from src.models.spatial_cv.pitch_geometry import analyze_pitch_markings_and_flow
from src.models.spatial_cv.env_marker_scraper import CLASSES

def build_balanced_multimatch_dataset(raw_dir: str = "data/raw", ds_dir: str = "data/datasets/rugby_env_yolo", target_per_match: int = 400) -> dict:
    videos = sorted(glob.glob(os.path.join(raw_dir, "*.mp4")))
    for sub in ["images/train","images/val","labels/train","labels/val"]: os.makedirs(f"{ds_dir}/{sub}", exist_ok=True)
    counts = {c: 0 for c in CLASSES}
    saved = 0
    for v_idx, vp in enumerate(videos):
        cap = cv2.VideoCapture(vp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        step = max(1, total // (target_per_match * 3))
        cam_x, prev_g = 50.0, None
        for idx in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret: break
            h, w = frame.shape[:2]
            prev_g, cam_x, _, ztag, gside, hm = analyze_pitch_markings_and_flow(frame, prev_g, cam_x, 35.0, 18.0)
            y_fl, y_fr, y_nr = hm.get("y_fl",0.34)*h, hm.get("y_fr",0.34)*h, hm.get("y_near",0.96)*h
            b_px, b_vis = hm.get("banner_px",0.0), hm.get("banner_vis",False)
            rows, rare = [], False
            if b_vis and b_px >= 10.0:
                yt, yb = max(0, int(0.5*(y_fl+y_fr)-b_px)), int(0.5*(y_fl+y_fr))
                rows.append(f"0 0.5000 {(0.5*(yt+yb))/h:.4f} 0.9000 {max(4,yb-yt)/h:.4f}"); counts["perimeter_banner"] += 1
            if gside != 0:
                gx = int(w*0.82) if gside == 1 else int(w*0.18)
                rows.append(f"2 {gx/w:.4f} {max(0.05,(y_fl-0.12*h)/h):.4f} 0.0800 0.2500"); counts["goalpost_upright"] += 1; rare = True
            if "22M" in ztag: rows.append(f"3 0.5000 {0.5*(y_fl+y_nr)/h:.4f} 0.3500 {max(0.1,(y_nr-y_fl)/h):.4f}"); counts["line_22m_solid"] += 1; rare = True
            if "HALFWAY" in ztag: rows.append(f"4 0.5000 {0.5*(y_fl+y_nr)/h:.4f} 0.3500 {max(0.1,(y_nr-y_fl)/h):.4f}"); counts["line_50m_solid"] += 1; rare = True
            if hm.get("tramline_vis", False): rows.append(f"6 0.5000 {min(0.95,(y_fl+0.14*h)/h):.4f} 0.7500 0.1600"); counts["tramline_5m_15m_dashed"] += 1
            if (not rare) and (saved % 3 != 0): continue
            if not rows: continue
            split = "val" if (saved % 5 == 0) else "train"
            stem = f"m{v_idx:02d}_f{idx:06d}"
            cv2.imwrite(f"{ds_dir}/images/{split}/{stem}.jpg", frame)
            with open(f"{ds_dir}/labels/{split}/{stem}.txt", "w") as f: f.write("\n".join(rows))
            saved += 1
        cap.release()
    with open(f"{ds_dir}/data.yaml", "w") as yf: yaml.safe_dump({"path": os.path.abspath(ds_dir), "train": "images/train", "val": "images/val", "nc": len(CLASSES), "names": CLASSES}, yf)
    return {"videos_scanned": len(videos), "total_frames": saved, "class_counts": counts}
