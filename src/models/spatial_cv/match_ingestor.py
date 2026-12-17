import os, re, glob, subprocess, sys, hashlib, cv2, shutil, imageio_ffmpeg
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

def _trim_dead_time(mp4_path: str) -> str:
    cap = cv2.VideoCapture(mp4_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if tot < int(fps * 180): cap.release(); return mp4_path
    step = max(1, int(fps * 15))
    active = []
    for fidx in range(0, tot, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, fr = cap.read()
        if not ret: break
        hsv = cv2.cvtColor(cv2.resize(fr, (320, 180)), cv2.COLOR_BGR2HSV)
        g_rat = float(np.mean(cv2.inRange(hsv, np.array([28, 30, 30]), np.array([92, 255, 255])) > 0))
        if g_rat >= 0.26: active.append(fidx / fps)
    cap.release()
    if len(active) < 6: return mp4_path
    segs, s_cur, p_cur = [], active[0], active[0]
    for ts in active[1:]:
        if (ts - p_cur) > 360.0:
            if (p_cur - s_cur) >= 180.0: segs.append((max(0.0, s_cur - 5.0), min(tot / fps, p_cur + 10.0)))
            s_cur = ts
        p_cur = ts
    if (p_cur - s_cur) >= 180.0: segs.append((max(0.0, s_cur - 5.0), min(tot / fps, p_cur + 10.0)))
    if not segs: return mp4_path
    trimmed = mp4_path.replace(".mp4", "_active.mp4")
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    if len(segs) == 1:
        t0, t1 = segs[0]
        if (t1 - t0) >= (tot / fps) * 0.92: return mp4_path
        subprocess.run([ff, "-y", "-ss", f"{t0:.1f}", "-to", f"{t1:.1f}", "-i", mp4_path, "-c", "copy", trimmed], check=False)
    else:
        parts, lst = [], mp4_path.replace(".mp4", "_parts.txt")
        for idx_s, (t0, t1) in enumerate(segs[:2]):
            pt = mp4_path.replace(".mp4", f"_h{idx_s+1}.mp4")
            subprocess.run([ff, "-y", "-ss", f"{t0:.1f}", "-to", f"{t1:.1f}", "-i", mp4_path, "-c", "copy", pt], check=False)
            if os.path.exists(pt): parts.append(pt)
        if len(parts) == 2:
            open(lst, "w").write(chr(10).join([f"file '{os.path.abspath(x)}'" for x in parts]))
            subprocess.run([ff, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", trimmed], check=False)
    return trimmed if os.path.exists(trimmed) and os.path.getsize(trimmed) > 100000 else mp4_path

def _parse_vtt_cues(vtt_glob: str, mid: str):
    files = glob.glob(vtt_glob)
    if not files: return
    txt = open(files[0], encoding="utf-8", errors="ignore").read()
    kws = ["scrum","lineout","maul","50:22","try","penalty","ruck","turnover","kick"]
    rows = []
    for blk in txt.split("\n\n"):
        m = re.search(r"(\d+:\d+:\d+\.\d+) -->", blk)
        if m and any(k in blk.lower() for k in kws):
            hit = [k for k in kws if k in blk.lower()][0]
            rows.append({"match_id": mid, "ts": m.group(1), "cue": hit, "text": blk.splitlines()[-1][:140]})
    if rows: pd.DataFrame(rows).to_parquet(f"data/processed/{mid}_cues.parquet", index=False)

def ingest_match_source(src_url_or_path: str, our_team: str, opp_team: str, auto_learn: bool = True) -> dict:
    os.makedirs("data/raw", exist_ok=True)
    uid = hashlib.md5(src_url_or_path.encode()).hexdigest()[:6]
    mid = f"{our_team[:3].upper()}_v_{opp_team[:3].upper()}_{uid}"
    out_mp4 = f"data/raw/{mid}.mp4"
    if src_url_or_path.startswith(("http://","https://")):
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", ff, "--extractor-args", "youtube:player_client=tv_simply,default,-tv", "--js-runtimes", "deno,node", "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b/best", "--ignore-errors", "--merge-output-format", "mp4", "--write-auto-subs", "--sub-lang", "en", "--sub-format", "vtt", "-o", out_mp4, src_url_or_path]
        subprocess.run(cmd, check=True)
        _parse_vtt_cues(f"data/raw/{mid}*.vtt", mid)
        out_mp4 = _trim_dead_time(out_mp4)
    else:
        out_mp4 = _trim_dead_time(src_url_or_path)
    cat = load_match_catalog()
    row = pd.DataFrame([{"match_id":mid,"title":f"{our_team} vs {opp_team} ({mid})","our_team":our_team,"opp_team":opp_team,"video_path":out_mp4,"us_kit":"Auto (Team Official Kit)","opp_kit":"Auto (Team Official Kit)"}])
    cat = pd.concat([cat[cat["match_id"] != mid], row], ignore_index=True)
    cat.to_parquet(CATALOG_PATH, index=False)
    if auto_learn and os.path.exists("models/rugby_pitch_keypoints.pt"):
        build_balanced_multimatch_dataset(target_per_match=120)
        m = YOLO("models/rugby_pitch_keypoints.pt")
        m.train(data="data/datasets/rugby_env_yolo/data.yaml", epochs=5, imgsz=640, project="runs/env_train", name="inc_learn", exist_ok=True)
        bpt = next((w for w in ["runs/env_train/inc_learn/weights/best.pt","runs/detect/runs/env_train/inc_learn/weights/best.pt"] if os.path.exists(w)), None)
        if bpt:
            old_map = float(YOLO("models/rugby_pitch_keypoints.pt").val(data="data/datasets/rugby_env_yolo/data.yaml", verbose=False).box.map50) if os.path.exists("models/rugby_pitch_keypoints.pt") else 0.0
            new_map = float(YOLO(bpt).val(data="data/datasets/rugby_env_yolo/data.yaml", verbose=False).box.map50)
            if new_map >= old_map - 0.005: shutil.copy(bpt, "models/rugby_pitch_keypoints.pt")
    return {"match_id": mid, "video_path": out_mp4}
