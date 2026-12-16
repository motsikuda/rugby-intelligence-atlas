import os, cv2, yaml
import numpy as np
from src.models.spatial_cv.pitch_geometry import analyze_pitch_markings_and_flow

CLASSES = ["perimeter_banner","try_line_solid","goalpost_upright","line_22m_solid","line_50m_solid","line_10m_dashed","tramline_5m_15m_dashed","corner_flag_intersection"]

def run_environmental_scrape(video_path: str = "data/raw/zim_v_chile_full.mp4", out_video: str = "data/processed/env_audit_overlay.mp4", ds_dir: str = "data/datasets/rugby_env_yolo", max_samples: int = 160) -> dict:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    for sub in ["images/train","images/val","labels/train","labels/val"]: os.makedirs(f"{ds_dir}/{sub}", exist_ok=True)
    os.makedirs(os.path.dirname(out_video), exist_ok=True)
    vw, saved, step = None, 0, max(1, total // max_samples)
    cam_x, prev_g = 50.0, None
    for idx in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret: break
        h, w = frame.shape[:2]
        if vw is None: vw = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), 6.0, (w, h))
        prev_g, cam_x, _, ztag, gside, hm = analyze_pitch_markings_and_flow(frame, prev_g, cam_x, 35.0, 18.0)
        y_fl, y_fr, y_nr = hm.get("y_fl",0.34)*h, hm.get("y_fr",0.34)*h, hm.get("y_near",0.96)*h
        b_px, b_vis = hm.get("banner_px",0.0), hm.get("banner_vis",False)
        ov = (frame * 0.42).astype(np.uint8)
        poly = np.array([[0,int(y_fl)],[w,int(y_fr)],[w,int(y_nr)],[0,int(y_nr)]], np.int32)
        mask = np.zeros((h, w), dtype=np.uint8); cv2.fillPoly(mask, [poly], 255)
        ov[mask > 0] = frame[mask > 0]
        cv2.polylines(ov, [poly], True, (16, 185, 129), 2)
        yolo_rows = []
        if b_vis and b_px >= 10.0:
            yt, yb = max(0, int(0.5*(y_fl+y_fr) - b_px)), int(0.5*(y_fl+y_fr))
            cv2.rectangle(ov, (int(w*0.05), yt), (int(w*0.95), yb), (0, 215, 255), 2)
            cv2.putText(ov, f"BANNER ({b_px:.0f}px)", (int(w*0.06), max(16, yt-4)), 0, 0.55, (0,215,255), 2)
            yolo_rows.append(f"0 0.5000 {(0.5*(yt+yb))/h:.4f} 0.9000 {max(4,yb-yt)/h:.4f}")
        if gside != 0:
            gx = int(w*0.82) if gside == 1 else int(w*0.18)
            cv2.rectangle(ov, (gx-28, int(y_fl-0.25*h)), (gx+28, int(y_fl+12)), (255, 80, 255), 2)
            yolo_rows.append(f"2 {gx/w:.4f} {max(0.05,(y_fl-0.12*h)/h):.4f} 0.0800 0.2500")
        if "22M" in ztag: yolo_rows.append(f"3 0.5000 {0.5*(y_fl+y_nr)/h:.4f} 0.3500 {max(0.1,(y_nr-y_fl)/h):.4f}")
        if "HALFWAY" in ztag: yolo_rows.append(f"4 0.5000 {0.5*(y_fl+y_nr)/h:.4f} 0.3500 {max(0.1,(y_nr-y_fl)/h):.4f}")
        if hm.get("tramline_vis", False): yolo_rows.append(f"6 0.5000 {min(0.95,(y_fl+0.14*h)/h):.4f} 0.7500 0.1600")
        cv2.putText(ov, f"ENV LOCK: {ztag} / conf={hm.get('calib_conf',0):.2f} / skew={hm.get('banner_skew_deg',0):+.1f}deg", (16, 28), 0, 0.65, (248,250,252), 2)
        vw.write(ov)
        split = "val" if (saved % 5 == 0) else "train"
        stem = f"frame_{idx:06d}"
        cv2.imwrite(f"{ds_dir}/images/{split}/{stem}.jpg", frame)
        with open(f"{ds_dir}/labels/{split}/{stem}.txt", "w") as f: f.write("\n".join(yolo_rows))
        saved += 1
    if vw: vw.release()
    cap.release()
    with open(f"{ds_dir}/data.yaml", "w") as yf: yaml.safe_dump({"path": os.path.abspath(ds_dir), "train": "images/train", "val": "images/val", "nc": len(CLASSES), "names": CLASSES}, yf)
    return {"frames_exported": saved, "audit_video": out_video, "dataset_yaml": f"{ds_dir}/data.yaml"}
