import os, re, subprocess, sys, hashlib, cv2, shutil
import numpy as np, pandas as pd
from ultralytics import YOLO
from src.models.spatial_cv.multi_match_dataset_builder import build_balanced_multimatch_dataset

CATALOG_PATH = "data/processed/match_catalog.parquet"

def load_match_catalog() -> pd.DataFrame:
    if os.path.exists(CATALOG_PATH): return pd.read_parquet(CATALOG_PATH)
    default_p = "data/raw/zim_v_chile_full.mp4" if os.path.exists("data/raw/zim_v_chile_full.mp4") else "static/sample_clip.mp4"
    df = pd.DataFrame([{"match_id":"ZIM_v_CHI_2025","title":"Zimbabwe vs Chile (Full Match)","our_team":"Zimbabwe","opp_team":"Chile","video_path":default_p,"us_kit":"Green / White","opp_kit":"Red / Crimson"}])
    os.makedirs("data/processed", exist_ok=True); df.to_parquet(CATALOG_PATH, index=False)
    return df

def ingest_match_source(src_url_or_path: str, our_team: str, opp_team: str, auto_learn: bool = True) -> dict:
    os.makedirs("data/raw", exist_ok=True)
    uid = hashlib.md5(src_url_or_path.encode()).hexdigest()[:6]
    mid = f"{our_team[:3].upper()}_v_{opp_team[:3].upper()}_{uid}"
    out_mp4 = f"data/raw/{mid}.mp4"
    if src_url_or_path.startswith(("http://","https://")):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "yt-dlp"], check=False)
        subprocess.run([sys.executable, "-m", "yt_dlp", "-f", "best[height<=720][ext=mp4]/best[ext=mp4]", "-o", out_mp4, src_url_or_path], check=True)
    else:
        out_mp4 = src_url_or_path
    cat = load_match_catalog()
    row = pd.DataFrame([{"match_id":mid,"title":f"{our_team} vs {opp_team} ({mid})","our_team":our_team,"opp_team":opp_team,"video_path":out_mp4,"us_kit":"Auto (Team Official Kit)","opp_kit":"Auto (Team Official Kit)"}])
    cat = pd.concat([cat[cat["match_id"] != mid], row], ignore_index=True)
    cat.to_parquet(CATALOG_PATH, index=False)
    if auto_learn and os.path.exists("models/rugby_pitch_keypoints.pt"):
        build_balanced_multimatch_dataset(target_per_match=120)
        m = YOLO("models/rugby_pitch_keypoints.pt")
        m.train(data="data/datasets/rugby_env_yolo/data.yaml", epochs=5, imgsz=640, project="runs/env_train", name="inc_learn", exist_ok=True)
        shutil.copy("runs/detect/runs/env_train/inc_learn/weights/best.pt", "models/rugby_pitch_keypoints.pt")
    return {"match_id": mid, "video_path": out_mp4}
