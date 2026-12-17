import os, re, glob, json, subprocess, sys, hashlib, cv2, shutil, imageio_ffmpeg
import numpy as np, pandas as pd
from ultralytics import YOLO
from src.models.spatial_cv.multi_match_dataset_builder import build_balanced_multimatch_dataset
from src.models.spatial_cv.stadium_calibrator import StadiumEnvironmentCalibrator
from src.models.spatial_cv.team_kit_and_memory import get_team_kit
from src.models.spatial_cv.rugby_nlp_triangulator import fetch_online_matchday_rosters, parse_roster_text, transcribe_and_triangulate_match

CATALOG_PATH = "data/processed/match_catalog.parquet"

def load_match_catalog() -> pd.DataFrame:
    if os.path.exists(CATALOG_PATH):
        df = pd.read_parquet(CATALOG_PATH)
        for c, v in [("fixture_label","Full Match"),("lab_dist",0.0),("vtt_cues",0),("map50_status","BASELINE"),("tracks_path","data/processed/tactical_match_telemetry.parquet"),("events_path","data/processed/tactical_match_events.parquet")]:
            if c not in df.columns: df[c] = v
        return df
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

def _parse_vtt_cues(vtt_glob: str, bdir: str, mid: str) -> int:
    files = glob.glob(vtt_glob)
    if not files: return 0
    txt = open(files[0], encoding="utf-8", errors="ignore").read()
    kws = ["scrum","lineout","maul","50:22","try","penalty","ruck","turnover","kick"]
    rows = []
    for blk in txt.split("\n\n"):
        m = re.search(r"(\d+:\d+:\d+\.\d+) -->", blk)
        if m and any(k in blk.lower() for k in kws):
            hit = [k for k in kws if k in blk.lower()][0]
            rows.append({"match_id": mid, "ts": m.group(1), "cue": hit, "text": blk.splitlines()[-1][:140]})
    if rows:
        pd.DataFrame(rows).to_parquet(f"{bdir}/cues.parquet", index=False)
        pd.DataFrame(rows).to_parquet(f"data/processed/{mid}_cues.parquet", index=False)
    return len(rows)

def ingest_match_source(src_url_or_path: str, our_team: str, opp_team: str, fixture_label: str = "", auto_learn: bool = True, progress_cb=None, our_roster_txt: str = "", opp_roster_txt: str = "") -> dict:
    def _cb(pct, msg):
        if progress_cb: progress_cb(pct, msg)
    os.makedirs("data/raw", exist_ok=True)
    flab = fixture_label.strip() or "Match Edition"
    uid = hashlib.md5(f"{src_url_or_path}|{our_team}|{opp_team}|{flab}".encode()).hexdigest()[:6]
    mid = f"{our_team[:3].upper()}_v_{opp_team[:3].upper()}_{uid}"
    bdir = f"data/matches/{mid}"
    os.makedirs(bdir, exist_ok=True)
    out_mp4 = f"data/raw/{mid}.mp4"
    vtt_count = 0
    _cb(0.10, f"[1/5] Downloading video & VTT cues for {our_team} vs {opp_team} ({flab})...")
    if src_url_or_path.startswith(("http://","https://")):
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", "--ffmpeg-location", ff, "--extractor-args", "youtube:player_client=tv_simply,default,-tv", "--js-runtimes", "deno,node", "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b/best", "--ignore-errors", "--merge-output-format", "mp4", "--write-auto-subs", "--sub-lang", "en", "--sub-format", "vtt", "-o", out_mp4, src_url_or_path]
        subprocess.run(cmd, check=False)
        if not (os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 100000): raise RuntimeError(f"Download failed for {src_url_or_path}")
        vtt_count = _parse_vtt_cues(f"data/raw/{mid}*.vtt", bdir, mid)
    else:
        if not os.path.exists(src_url_or_path): raise FileNotFoundError(f"Not found: {src_url_or_path}")
        shutil.copy(src_url_or_path, out_mp4)
    _cb(0.32, "[2/5] Excising pre-match Haka/ceremonies & halftime break...")
    out_mp4 = _trim_dead_time(out_mp4)
    bundle_mp4 = f"{bdir}/video.mp4"
    if os.path.abspath(out_mp4) != os.path.abspath(bundle_mp4): shutil.copy(out_mp4, bundle_mp4)
    _cb(0.55, f"[3/5] Calibrating CIE-LAB kits & stadium horizon...")
    cal = StadiumEnvironmentCalibrator()
    us_kit, opp_kit = get_team_kit(our_team), get_team_kit(opp_team)
    cap = cv2.VideoCapture(bundle_mp4)
    tot_f, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0), cap.get(cv2.CAP_PROP_FPS) or 25.0
    if tot_f > 0 and os.path.exists("yolov8n.pt"): cal.calibrate_from_video(cap, 0, min(tot_f, int(fps * 300)), YOLO("yolov8n.pt"), us_kit, opp_kit)
    cap.release()
    lab_dist = round(float(np.linalg.norm(cal.us_lab - cal.opp_lab)), 1) if (cal.us_lab is not None and cal.opp_lab is not None) else 0.0
    map_status = "SKIPPED"
    if auto_learn and os.path.exists("models/rugby_pitch_keypoints.pt"):
        _cb(0.75, "[4/5] Running mAP50-gated landmark learning...")
        build_balanced_multimatch_dataset(target_per_match=120)
        m = YOLO("models/rugby_pitch_keypoints.pt")
        m.train(data="data/datasets/rugby_env_yolo/data.yaml", epochs=5, imgsz=640, project="runs/env_train", name="inc_learn", exist_ok=True)
        bpt = next((w for w in ["runs/env_train/inc_learn/weights/best.pt","runs/detect/runs/env_train/inc_learn/weights/best.pt"] if os.path.exists(w)), None)
        if bpt:
            old_map = float(YOLO("models/rugby_pitch_keypoints.pt").val(data="data/datasets/rugby_env_yolo/data.yaml", verbose=False).box.map50)
            new_map = float(YOLO(bpt).val(data="data/datasets/rugby_env_yolo/data.yaml", verbose=False).box.map50)
            if new_map >= old_map - 0.005: shutil.copy(bpt, "models/rugby_pitch_keypoints.pt"); map_status = f"PROMOTED ({old_map:.3f}->{new_map:.3f})"
            else: map_status = f"KEPT_BASELINE ({new_map:.3f}<{old_map:.3f})"
    if not our_roster_txt.strip() or not opp_roster_txt.strip():
        fetched = fetch_online_matchday_rosters(our_team, opp_team, flab)
        our_roster_txt = our_roster_txt.strip() or NL.join(fetched["our_lines"])
        opp_roster_txt = opp_roster_txt.strip() or NL.join(fetched["opp_lines"])
    our_r, opp_r = parse_roster_text(our_roster_txt, our_team), parse_roster_text(opp_roster_txt, opp_team)
    open(f"{bdir}/rosters.json", "w", encoding="utf-8").write(json.dumps({"our_23": our_r, "opp_23": opp_r}, indent=2))
    nlp_res = transcribe_and_triangulate_match(bundle_mp4, bdir, mid, our_team, opp_team, our_r, opp_r, progress_cb=progress_cb)
    _cb(0.92, f"[5/5] Saving Match Bundle ({nlp_res['ledger_events']} NLP events, {nlp_res['attributed_players']} players)...")
    meta = {"match_id": mid, "our_team": our_team, "opp_team": opp_team, "fixture_label": flab, "video_path": bundle_mp4, "us_lab": cal.us_lab.tolist() if cal.us_lab is not None else None, "opp_lab": cal.opp_lab.tolist() if cal.opp_lab is not None else None, "lab_dist": lab_dist, "vtt_cues": vtt_count, "map50_status": map_status, "duration_min": round((tot_f / max(1.0, fps)) / 60.0, 1)}
    open(f"{bdir}/calibration.json", "w", encoding="utf-8").write(json.dumps(meta, indent=2))
    cat = load_match_catalog()
    title = f"{our_team} vs {opp_team} - {flab} [MASTERED | LAB={lab_dist}]"
    row = pd.DataFrame([{"match_id":mid,"title":title,"fixture_label":flab,"our_team":our_team,"opp_team":opp_team,"video_path":bundle_mp4,"us_kit":"Auto (Team Official Kit)","opp_kit":"Auto (Team Official Kit)","lab_dist":lab_dist,"vtt_cues":vtt_count,"map50_status":map_status,"tracks_path":f"{bdir}/tracks.parquet","events_path":f"{bdir}/events.parquet"}])
    cat = pd.concat([cat[cat["match_id"] != mid], row], ignore_index=True)
    cat.to_parquet(CATALOG_PATH, index=False)
    _cb(1.0, f"Complete! Saved {title}")
    return meta


def remaster_existing_bundle_nlp(mid: str, our_roster_txt: str, opp_roster_txt: str, progress_cb=None) -> dict:
    cat = load_match_catalog()
    r = cat[cat["match_id"] == mid].iloc[0]
    bdir = os.path.dirname(str(r["tracks_path"]))
    our_t, opp_t = str(r["our_team"]), str(r["opp_team"])
    our_r, opp_r = parse_roster_text(our_roster_txt, our_t), parse_roster_text(opp_roster_txt, opp_t)
    open(os.path.join(bdir, "rosters.json"), "w", encoding="utf-8").write(json.dumps({"our_23": our_r, "opp_23": opp_r}, indent=2))
    return transcribe_and_triangulate_match(str(r["video_path"]), bdir, mid, our_t, opp_t, our_r, opp_r, progress_cb=progress_cb)
