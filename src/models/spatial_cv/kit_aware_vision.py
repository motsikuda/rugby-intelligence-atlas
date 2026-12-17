import os, subprocess
import cv2
import imageio_ffmpeg
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO
from src.models.spatial_cv.team_kit_and_memory import get_team_kit, TacticalExperienceBank
from src.models.spatial_cv.pitch_geometry import analyze_pitch_markings_and_flow
from src.models.spatial_cv.roboflow_pitch_detector import RoboflowPitchKeypointDetector
from src.models.spatial_cv.possession_graph import BallInHandPossessionGraph
from src.models.spatial_cv.live_match_analytics import LiveMatchAnalyticsTracker
from src.models.spatial_cv.state_stabilizer import TacticalStateStabilizer
from src.models.spatial_cv.scorebug_triangulator import BroadcastScorebugTriangulator
from src.models.spatial_cv.rugby_formation_grammar import classify_rugby_formation
from src.models.spatial_cv.set_piece_ml_classifier import predict_set_piece_ml
from src.models.spatial_cv.stadium_calibrator import StadiumEnvironmentCalibrator
from src.models.spatial_cv.rugby_landmark_detector import RugbyLandmarkAndLawEngine
from src.models.spatial_cv.spatial_topology_engine import analyze_pack_topology, rts_smooth_trajectory, compute_xgv_state

class KitAwareVisionEngine:
    def __init__(self, weights_path: str = "yolov8n.pt"):
        self.model = YOLO(weights_path)

    def _classify_torso_role(self, frame_bgr, box, us_kit: dict, opp_kit: dict) -> str:
        x1, y1, x2, y2 = map(int, box)
        hb = max(1, y2 - y1)
        crop = frame_bgr[max(0, y1 + int(0.18 * hb)):max(1, y1 + int(0.72 * hb)), max(0, x1):max(1, x2)]
        if crop.size == 0:
            return "Our_XV"
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        px = float(hsv.shape[0] * hsv.shape[1])
        ref_score = 0.0
        if "Black" not in us_kit["primary"] and "Black" not in opp_kit["primary"]:
            ref_score = float(np.count_nonzero(cv2.inRange(hsv, np.array([0, 0, 10]), np.array([180, 65, 58])))) / px
        us_score = sum(float(np.count_nonzero(cv2.inRange(hsv, np.array(lo), np.array(hi)))) / px for lo, hi in us_kit["hsv_ranges"])
        opp_score = sum(float(np.count_nonzero(cv2.inRange(hsv, np.array(lo), np.array(hi)))) / px for lo, hi in opp_kit["hsv_ranges"])
        if ref_score > 0.38 and ref_score > max(us_score, opp_score):
            return "Referee"
        if getattr(self, "cal", None) is not None and self.cal.us_lab is not None and self.cal.opp_lab is not None:
            lab_m = np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)
            if np.linalg.norm(lab_m - self.cal.opp_lab) < np.linalg.norm(lab_m - self.cal.us_lab) * 0.92: return "Opponent_XV"
        return "Our_XV" if (us_score * 0.85) >= opp_score else "Opponent_XV"

    def _assign_rugby_positions(self, entities: list, bx: float, by: float, attack_dir: int) -> dict:
        # Label dots by real rugby tactical geometry (#9 base, #10/#12/#13 echelon, #15 sweep, FWD pod)
        pos_map = {}
        for side in ("Our_XV", "Opponent_XV"):
            grp = [e for e in entities if e[1] == side]
            if not grp:
                continue
            by_dist = sorted(grp, key=lambda e: np.hypot(e[2] - bx, e[3] - by))
            if side == "Our_XV":
                backline = sorted(by_dist[2:], key=lambda e: e[3]) if len(by_dist) > 2 else []
                b_labels = ["#11", "#10", "#12", "#13", "#14", "#15"]
                for idx, e in enumerate(by_dist):
                    if idx == 0:
                        pos_map[e[0]] = "#9"
                    elif idx == 1:
                        pos_map[e[0]] = "FWD"
                    else:
                        b_i = min(len(b_labels) - 1, idx - 2)
                        pos_map[e[0]] = b_labels[b_i]
            else:
                def_line = sorted(grp, key=lambda e: e[3])
                d_labels = ["W11", "10", "12", "13", "W14", "15"]
                for idx, e in enumerate(def_line):
                    pos_map[e[0]] = d_labels[idx] if idx < len(d_labels) else f"D{idx+1}"
        return pos_map
    def analyze_match_window(
        self, video_path: str, t_us: str, t_opp: str,
        us_kit_override: str = "Auto (Team Official Kit)", opp_kit_override: str = "Auto (Team Official Kit)",
        opp_lineout_pct: float = 0.80, us_tempo_passes: float = 135.0, star_runner: str = "Top Strike Back",
        sample_fps: float = 4.0, start_sec: float = 2870.0, end_sec: float = 2920.0, render_preview: bool = True, progress_cb=None
    ) -> dict:
        us_kit, opp_kit, exp_bank, stats_trk, stab, bug_tri = get_team_kit(t_us, us_kit_override), get_team_kit(t_opp, opp_kit_override), TacticalExperienceBank(), LiveMatchAnalyticsTracker(), TacticalStateStabilizer(), BroadcastScorebugTriangulator()
        cap = cv2.VideoCapture(video_path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        total_vid_sec = total_frames / src_fps if total_frames > 0 else end_sec
        s_sec, e_sec = max(0.0, float(start_sec)), min(float(end_sec), total_vid_sec) if total_vid_sec > 0 else float(end_sec)
        start_f, end_f, stride = int(s_sec * src_fps), int(e_sec * src_fps), max(1, int(round(src_fps / sample_fps)))
        self.cal = StadiumEnvironmentCalibrator()
        self.rf_det = RoboflowPitchKeypointDetector()
        self.poss_graph = BallInHandPossessionGraph()
        self.lm_eng = RugbyLandmarkAndLawEngine()
        self.cal.calibrate_from_video(cap, start_f, end_f, self.model, us_kit, opp_kit)
        if getattr(self, "pre_us_lab", None) is not None: self.cal.us_lab = self.pre_us_lab
        if getattr(self, "pre_opp_lab", None) is not None: self.cal.opp_lab = self.pre_opp_lab
        if start_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        raw_preview, static_preview = "data/processed/raw_vision_preview.mp4", "static/active_clip.mp4"
        os.makedirs("static", exist_ok=True)
        writer = cv2.VideoWriter(raw_preview, cv2.VideoWriter_fourcc(*"mp4v"), sample_fps, (w, h)) if render_preview else None

        rows, events, prev_pos = [], [], {}
        prev_gray, cam_x, cam_y = None, 50.0, 35.0
        ema_bx, ema_by, prev_bx, kick_start_x, kick_active, prev_we_att = 50.0, 35.0, 50.0, None, False, True
        frame_idx, sampled_idx, span_frames = start_f, 0, max(1, end_f - start_f)

        while frame_idx < end_f:
            ret, frame = cap.read()
            if not ret:
                break
            if (frame_idx - start_f) % stride != 0:
                frame_idx += 1
                continue

            t_sec = round(s_sec + (sampled_idx / sample_fps), 2)
            clock_str = f"{int(t_sec//60):02d}:{int(t_sec%60):02d}"
            yolo_res = self.model.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=640, classes=[0, 32], conf=0.14, verbose=False)[0]
            dets = sv.Detections.from_ultralytics(yolo_res)
            ball_dets, person_dets = dets[dets.class_id == 32], dets[dets.class_id == 0]

            box_heights = (person_dets.xyxy[:, 3] - person_dets.xyxy[:, 1]) if len(person_dets) > 0 else np.array([75.0])
            med_h = float(np.clip(np.median(box_heights), 35.0, 260.0))
            px_per_m = med_h / 1.85
            prev_gray, cam_x, cam_y, zone_tag, goal_side, homog_meta = analyze_pitch_markings_and_flow(frame, prev_gray, cam_x, cam_y, px_per_m)
            cam_x, zone_tag, goal_side, homog_meta = self.rf_det.detect_landmarks(frame, cam_x, zone_tag, goal_side, homog_meta)
            goal_side, zone_tag, dive_det = self.lm_eng.detect_goalposts_and_dives(frame, person_dets, zone_tag, goal_side)
            if goal_side != 0:
                pass
                cam_x = 0.72 * cam_x + 0.28 * (88.0 if goal_side == 1 else 12.0)

            direct_ball_xy, ball_airborne = None, False
            if len(ball_dets) > 0:
                b_box = ball_dets.xyxy[0]
                bx_px, by_px = float((b_box[0] + b_box[2]) / 2.0), float(b_box[3])
                med_head_y = float(np.median(person_dets.xyxy[:, 1])) if len(person_dets) > 0 else h * 0.5
                ball_airborne = by_px < (med_head_y - 10.0); goalpost_vis = (zone_tag == 'TRY_ZONE_RIGHT')
                direct_ball_xy = (float(np.clip(cam_x + (bx_px - w / 2.0) / (px_per_m * 1.15), 1.0, 99.0)), float(np.clip(cam_y + (by_px - h / 2.0) / (px_per_m * 0.85), 2.0, 68.0)))

            exp_h = max(42.0, self.cal.h_slope * 0.62 + self.cal.h_inter)
            zoom_span = float(np.clip(48.0 * (exp_h / max(med_h, 42.0)), 24.0, 52.0))
            frame_entities = []
            for idx_d in range(len(person_dets)):
                box = person_dets.xyxy[idx_d]
                tid = int(person_dets.tracker_id[idx_d]) if person_dets.tracker_id is not None else idx_d
                fx, fy = float((box[0] + box[2]) / 2.0), float(box[3])
                exp_h = max(42.0, self.cal.h_slope * 0.62 + self.cal.h_inter)
                zoom_span = float(np.clip(48.0 * (exp_h / max(med_h, 42.0)), 24.0, 52.0))
                y_lim = (homog_meta.get("y_fl",0.34) + (fx/max(w,1))*(homog_meta.get("y_fr",0.34)-homog_meta.get("y_fl",0.34))) * h
                if fy < y_lim - 4.0:
                    continue
                xm, ym = self.cal.project_point(fx / max(w, 1), fy / max(h, 1), cam_x, zoom_span, homog_meta)
                foot_roi = frame[max(0, int(box[3])-14):min(h, int(box[3])+10), max(0, int(box[0])-8):min(w, int(box[2])+8)]
                is_dive_box = ((box[2]-box[0])/max(1.0,box[3]-box[1])) >= 1.25
                if (not is_dive_box) and foot_roi.size > 0 and float(np.mean(cv2.inRange(cv2.cvtColor(foot_roi, cv2.COLOR_BGR2HSV), np.array([22, 18, 18]), np.array([95, 255, 255])) > 0)) < 0.10:
                    continue
                role = self._classify_torso_role(frame, box, us_kit, opp_kit)
                if role == "Referee" and ((box[3]-box[1])/max(1.0, box[2]-box[0])) >= 2.8:
                    goal_side = -1 if xm < 50.0 else 1
                    cam_x = 0.65 * cam_x + 0.35 * (10.0 if goal_side == -1 else 90.0)
                    continue
                spd = 0.0
                if tid in prev_pos:
                    px, py, pt_t = prev_pos[tid]
                    raw_s = float(np.hypot(xm - px, ym - py) / max(0.1, t_sec - pt_t))
                    spd = raw_s if raw_s <= 10.2 else 0.0
                prev_pos[tid] = (xm, ym, t_sec)
                frame_entities.append((tid, role, xm, ym, spd, tuple(map(int, box))))
            players_only = [e for e in frame_entities if e[1] != "Referee"]
            if len(players_only) < 2 or med_h > 215.0:
                phase_state, possession, max_gap, play_type, attack_dir = "CLOSEUP_CUT", "Close-Up / Replay", 0.0, "HOLD", 1
            else:
                xs, ys, spds = np.array([p[2] for p in players_only]), np.array([p[3] for p in players_only]), np.array([p[4] for p in players_only])
                us_pts = [p for p in players_only if p[1] == "Our_XV"]
                opp_pts = [p for p in players_only if p[1] == "Opponent_XV"]

                raw_bx = direct_ball_xy[0] if direct_ball_xy else float(np.average(xs, weights=1.0 + spds))
                raw_by = direct_ball_xy[1] if direct_ball_xy else float(np.average(ys, weights=1.0 + spds))
                ema_bx, ema_by = 0.65 * ema_bx + 0.35 * raw_bx, 0.65 * ema_by + 0.35 * raw_by
                ball_dx = abs(ema_bx - prev_bx)
                topo = analyze_pack_topology(players_only, ema_bx, ema_by)
                j_rat = float(np.max(box_heights)/max(1.0, med_h)) if len(box_heights) > 0 else 1.0
                ml_lbl, ml_p = predict_set_piece_ml([homog_meta.get("banner_px",28.0), med_h/max(14.0,homog_meta.get("banner_px",28.0)), int(homog_meta.get("tramline_vis",False)), int(np.sum(np.hypot(xs-ema_bx,ys-ema_by)<=4.8)), float(np.std(xs)), float(np.std(ys)), j_rat, float(np.mean(spds)), int(ema_by<=18.0 or ema_by>=52.0)])
                we_g, pass_cnt, carrier_tid = self.poss_graph.update(players_only, ema_bx, ema_by, prev_we_att)
                phase_state, possession, attack_dir, prev_we_att = classify_rugby_formation(players_only, t_us, t_opp, ema_bx, ema_by, ball_dx, ball_airborne, we_g, -1 if t_sec < 2580.0 else 1, ml_lbl if ml_p >= 0.55 else "")
                is_pile, pile_px = self.cal.detect_merged_pile(frame, person_dets, us_kit, opp_kit)
                if is_pile and pile_px is not None:
                    ema_bx, ema_by = self.cal.project_point(pile_px[0] / max(w, 1), pile_px[1] / max(h, 1), cam_x, zoom_span, homog_meta)
                    if phase_state == "OPEN_PHASE_ATTACK": phase_state = "RUCK_BREAKDOWN"
                if phase_state == "LINEOUT_CONTEST" and med_h >= 130.0: phase_state = "SCRUM_PLATFORM"
                if phase_state == "LINEOUT_CONTEST": ema_by = 62.0 if float(np.median(ys)) >= 35.0 else 8.0
                if dive_det: phase_state = "DIVE_FOR_TRY_WINDOW"
                if any(((r[5][2]-r[5][0])/max(1,r[5][3]-r[5][1])) >= 0.62 for r in frame_entities if r[1]=="Referee"): phase_state = "PENALTY_ADVANTAGE_FREE_PLAY"
                us_mx = float(np.mean([x[2] for x in players_only if x[1]=="Our_XV"])) if any(x[1]=="Our_XV" for x in players_only) else 50.0; op_mx = float(np.mean([x[2] for x in players_only if x[1]=="Opponent_XV"])) if any(x[1]=="Opponent_XV" for x in players_only) else 50.0
                if goal_side == 1 and us_mx > op_mx: possession, attack_dir, prev_we_att = f"{t_opp} Attacking (Left to Right) - {t_us} Goal-Line Defense", 1, False
                elif goal_side == -1 and us_mx < op_mx: possession, attack_dir, prev_we_att = f"{t_opp} Attacking (Right to Left) - {t_us} Goal-Line Defense", -1, False
                kick_note = ""

                opp_defs = sorted(opp_pts, key=lambda p: p[3])
                max_gap, gap_y = 0.0, 35.0
                for i in range(len(opp_defs) - 1):
                    dy = opp_defs[i + 1][3] - opp_defs[i][3]
                    if 4.8 <= dy <= 13.5 and dy > max_gap:
                        max_gap, gap_y = dy, (opp_defs[i + 1][3] + opp_defs[i][3]) / 2.0

                rec = exp_bank.recommend_ucb1(phase_state, ema_bx, opp_lineout_pct, us_tempo_passes)
                play_type = str(rec["play_type"])

                if len(events) == 0 or (t_sec - events[-1]["time_sec"]) >= 2.5:
                    channel = "Left Touchline (5m-15m)" if gap_y < 22 else ("Right Touchline (5m-15m)" if gap_y > 48 else "10-12 / 13 Midfield Channel")
                    fwd_role = f"Forwards (1-8): {rec['tactic']} ({rec['avg_gain_m']}m exp)" if ("MAUL" in play_type or "POD" in play_type or "PICK" in play_type or phase_state == "SCRUM_PLATFORM") else "Forwards (1-8): 2-man latch (<1.2s recycle) & guard pillars"
                    back_role = f"Backs (9-15): Route to {star_runner} in {channel}{kick_note}"
                    events.append({"time_sec": t_sec, "half": "1st Half" if t_sec < 2580 else "2nd Half", "clock": clock_str, "state": phase_state, "play_type": play_type, "possession": possession, "attack_dir": attack_dir, "zone_tag": zone_tag, "gap_m": round(max_gap, 1), "channel": channel, "ball_x": round(ema_bx, 1), "ball_y": round(ema_by, 1), "situational": f"{possession} | {phase_state} [{zone_tag}] at ({ema_bx:.0f}m, {ema_by:.0f}m){kick_note}", "fwd_action": fwd_role, "back_action": back_role, "call": f"[{clock_str} | {phase_state}] {rec['tactic']}"})
                    gained = ((ema_bx - prev_bx) * attack_dir) >= 2.2
                    exp_bank.record_observation(phase_state, rec["resolved_zone"], rec["tactic"], max(1.5, max_gap if max_gap > 0 else 5.5), gained)
                    prev_bx = ema_bx

            cam_x, cam_y, ema_bx, ema_by, stab_state, stab_dir, stab_zone = stab.step(cam_x, cam_y, ema_bx, ema_by, phase_state, attack_dir, homog_meta.get("calib_conf", 0.5))
            if phase_state != 'CLOSEUP_CUT': phase_state, attack_dir, zone_tag = stab_state, stab_dir, stab_zone
            topo = analyze_pack_topology(players_only, ema_bx, ema_by)
            xgv = compute_xgv_state(ema_bx, attack_dir, topo["local_overload"], phase_state)
            m_stats = stats_trk.update(t_sec, players_only, ema_bx, ema_by, phase_state, max_gap if len(players_only) >= 4 else 0.0, attack_dir)
            pos_labels = self._assign_rugby_positions(frame_entities, ema_bx, ema_by, attack_dir)
            for tid, role, xm, ym, spd, (x1, y1, x2, y2) in frame_entities:
                plab = "REF" if role == "Referee" else pos_labels.get(tid, f"#{tid}")
                rows.append({"sampled_idx": sampled_idx, "time_sec": t_sec, "clock": clock_str, "track_id": tid, "pos_label": plab, "side": role, "x_m": round(xm, 2), "y_m": round(ym, 2), "speed_mps": round(spd, 2), "ball_x": round(ema_bx, 2), "ball_y": round(ema_by, 2), "state": phase_state, "play_type": play_type, "possession": possession, "attack_dir": attack_dir, "zone_tag": zone_tag, "tackles": m_stats["tackles"], "linebreaks": m_stats["linebreaks"], "fatigue": m_stats["pack_fatigue_pct"], "try_prob": m_stats["try_prob_pct"], "top_ch": m_stats["top_channel"], "law_rule": self.lm_eng.evaluate_spatial_law_trigger(ema_bx, ema_by, prev_we_att, phase_state), "clip_start_sec": round(s_sec, 2), "calib_conf": homog_meta.get("calib_conf", 0.5), "banner_skew_deg": homog_meta.get("banner_skew_deg", 0.0), "pb_ratio": round(med_h / max(14.0, homog_meta.get("banner_px", 28.0)), 2), "tramline_vis": bool(homog_meta.get("tramline_vis", False)), "topo_state": topo["topo_state"], "stretch_idx": topo["stretch_idx"], "local_overload": topo["local_overload"], "xgv": xgv})
                if writer is not None:
                    bgr = (46, 204, 113) if role == "Our_XV" else ((60, 76, 231) if role == "Opponent_XV" else (240, 240, 240))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, 2)
                    cv2.putText(frame, plab, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 2)

            if writer is not None:
                writer.write(frame)
            if sampled_idx % 8 == 0:
                sb = bug_tri.inspect_frame(frame, t_sec, clock_str)
                if sb.get("sub_event"):
                    events.append({"time_sec": t_sec, "half": "1st Half" if t_sec < 2580 else "2nd Half", "clock": clock_str, "state": "SUBSTITUTION_WINDOW", "play_type": "FINISHER_SUB", "possession": possession, "attack_dir": attack_dir, "zone_tag": zone_tag, "gap_m": 5.0, "channel": "Bench Rotation", "ball_x": round(ema_bx, 1), "ball_y": round(ema_by, 1), "situational": sb["sub_event"], "fwd_action": "Forwards: Fresh tight-five energy at breakdown", "back_action": f"Backs: Deploy {star_runner} into wide seams", "call": sb["sub_event"]})
                if sb.get("score_event"):
                    events.append({"time_sec": t_sec, "half": "1st Half" if t_sec < 2580 else "2nd Half", "clock": clock_str, "state": "SCORE_CONFIRMED", "play_type": "SCORE", "possession": possession, "attack_dir": attack_dir, "zone_tag": zone_tag, "gap_m": 6.0, "channel": "Scoreboard Confirmed", "ball_x": round(ema_bx, 1), "ball_y": round(ema_by, 1), "situational": sb["score_event"] + " | " + sb["card_alert"], "fwd_action": "Forwards: Reset kickoff pod & chase", "back_action": "Backs: Set exit receiver & kick-chase wall", "call": sb["score_event"]})
            if progress_cb is not None and sampled_idx % 4 == 0:
                progress_cb(min(0.99, (frame_idx - start_f) / span_frames), f"Analyzing {clock_str} [{phase_state} | {zone_tag}]")
            sampled_idx += 1
            frame_idx += 1

        cap.release()
        if writer is not None:
            if progress_cb is not None:
                progress_cb(0.99, "Encoding H.264 stream...")
            writer.release()
            ff = imageio_ffmpeg.get_ffmpeg_exe()
            subprocess.run([ff, "-y", "-i", raw_preview, "-c:v", "libx264", "-pix_fmt", "yuv420p", static_preview], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        df_tracks = rts_smooth_trajectory(self.cal.smooth_offline_trajectory(pd.DataFrame(rows)))
        df_events = pd.DataFrame(events)
        df_tracks.to_parquet("data/processed/tactical_match_telemetry.parquet", index=False)
        df_events.to_parquet("data/processed/tactical_match_events.parquet", index=False)
        if progress_cb is not None:
            progress_cb(1.0, f"Ready! {len(df_tracks)} detections & {len(df_events)} events.")
        return {"tracks": df_tracks, "events": df_events}

if __name__ == "__main__":
    eng = KitAwareVisionEngine()
    res = eng.analyze_match_window("data/raw/zim_v_chile_full.mp4", "Zimbabwe", "Chile", star_runner="Tapiwa Mafura", start_sec=2870.0, end_sec=2920.0, render_preview=True)
    print("\n=== PITCH LINE CONTINUITY + DIRECTION + KICK/SCRUM/TRY VERIFICATION ===")
    print("Pitch X-Range:", round(res["tracks"]["ball_x"].min(), 1), "m ->", round(res["tracks"]["ball_x"].max(), 1), "m")
    print("\nStates:\n", res["tracks"]["state"].value_counts().to_string())
    if len(res["events"]) > 0:
        print("\nTriggers:\n", res["events"][["clock", "state", "zone_tag", "ball_x", "ball_y", "situational"]].to_string(index=False))
