import cv2
import numpy as np
import pandas as pd

class StadiumEnvironmentCalibrator:
    def __init__(self):
        self.us_lab = None
        self.opp_lab = None
        self.chalk_v_min = 182
        self.chalk_s_max = 58
        self.h_slope = 85.0
        self.h_inter = 22.0

    def calibrate_from_video(self, cap, start_f: int, end_f: int, model, us_kit: dict, opp_kit: dict):
        sample_fs = np.linspace(start_f, max(start_f + 1, end_f - 1), 12).astype(int)
        us_samples, opp_samples, h_pts, chalk_vs = [], [], [], []
        for f_id in sample_fs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_id))
            ret, frame = cap.read()
            if not ret: continue
            res = model.predict(frame, classes=[0], conf=0.28, imgsz=640, verbose=False)[0]
            if res.boxes is None: continue
            for box in res.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)
                hb = max(1, y2 - y1)
                crop = frame[max(0, y1 + int(0.2*hb)):max(0, y1 + int(0.7*hb)), max(0, x1):max(1, x2)]
                if crop.size == 0: continue
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                lab_med = np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0)
                px = float(hsv.shape[0] * hsv.shape[1])
                u_sc = sum(float(np.count_nonzero(cv2.inRange(hsv, np.array(lo), np.array(hi)))) / px for lo, hi in us_kit["hsv_ranges"])
                o_sc = sum(float(np.count_nonzero(cv2.inRange(hsv, np.array(lo), np.array(hi)))) / px for lo, hi in opp_kit["hsv_ranges"])
                if u_sc > 0.18 and u_sc > o_sc * 1.2: us_samples.append(lab_med)
                elif o_sc > 0.18 and o_sc > u_sc * 1.2: opp_samples.append(lab_med)
                if hb > (x2 - x1) and 28 < hb < 220:
                    h_pts.append((y2 / max(1.0, frame.shape[0]), float(hb)))
        if len(h_pts) >= 6:
            self.h_slope, self.h_inter = map(float, np.polyfit([x[0] for x in h_pts], [x[1] for x in h_pts], 1))
        if us_samples: self.us_lab = np.median(us_samples, axis=0)
        if opp_samples: self.opp_lab = np.median(opp_samples, axis=0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    def project_point(self, fx_norm: float, fy_norm: float, cam_x: float, zoom_span: float, homog_meta: dict):
        # Build exact per-frame 4-point perspective homography from detected turf horizon and white line slope
        y_fl = float(homog_meta.get("y_fl", 0.34))
        y_fr = float(homog_meta.get("y_fr", 0.34))
        y_nr = float(homog_meta.get("y_near", 0.96))
        dx_dy = float(homog_meta.get("dx_dy", 0.0))
        span_y = max(0.25, y_nr - 0.5 * (y_fl + y_fr))
        shift_top = -0.5 * span_y * dx_dy
        shift_bot = 0.5 * span_y * dx_dy
        # Far touchline is foreshortened horizontally (0.14..0.86) relative to near touchline (0.0..1.0)
        src_pts = np.float32([[0.14 + shift_top, y_fl], [0.86 + shift_top, y_fr], [0.00 + shift_bot, y_nr], [1.00 + shift_bot, y_nr]])
        b_vis = bool(homog_meta.get("banner_vis", True)); b_h = float(homog_meta.get("banner_h", 0.08))
        y0, y1 = (2.0, 42.0) if (zoom_span < 35.0 and b_vis and b_h >= 0.075 and y_nr < 0.92) else ((28.0, 67.0) if (zoom_span < 35.0 and not b_vis) else (-2.0, 66.5))
        dst_pts = np.float32([[0.0, y0], [1.0, y0], [0.0, y1], [1.0, y1]])
        H_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
        pt = np.array([[[float(np.clip(fx_norm, 0.0, 1.0)), float(np.clip(fy_norm, min(y_fl, y_fr) - 0.02, 0.99))]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, H_mat)[0][0]
        xm = float(np.clip(cam_x + (mapped[0] - 0.5) * zoom_span, 2.0, 98.0))
        ym = float(np.clip(mapped[1], 3.5, 66.5))
        return xm, ym

    def detect_merged_pile(self, frame_bgr, person_dets, us_kit: dict, opp_kit: dict):
        # Detects tangled rucks/scrums where 8+ players merge into 1 wide dual-kit bounding box
        if len(person_dets) == 0: return False, None
        for box in person_dets.xyxy:
            x1, y1, x2, y2 = map(int, box)
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            if (bw / bh) >= 0.92 and bw >= 75:
                crop = frame_bgr[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
                if crop.size == 0: continue
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                px = float(hsv.shape[0] * hsv.shape[1])
                u_sc = sum(float(np.count_nonzero(cv2.inRange(hsv, np.array(lo), np.array(hi)))) / px for lo, hi in us_kit["hsv_ranges"])
                o_sc = sum(float(np.count_nonzero(cv2.inRange(hsv, np.array(lo), np.array(hi)))) / px for lo, hi in opp_kit["hsv_ranges"])
                if u_sc >= 0.08 and o_sc >= 0.08:
                    return True, ((x1 + x2) / 2.0, float(y2))
        return False, None

    def smooth_offline_trajectory(self, df_tracks: pd.DataFrame) -> pd.DataFrame:
        if len(df_tracks) == 0: return df_tracks
        df = df_tracks.copy()
        valid = df["state"] != "CLOSEUP_CUT"
        if valid.any():
            bx_s = df["ball_x"].where(valid).interpolate(method="linear", limit_direction="both")
            by_s = df["ball_y"].where(valid).interpolate(method="linear", limit_direction="both")
            df["ball_x"] = bx_s.rolling(5, min_periods=1, center=True).mean().round(2)
            df["ball_y"] = by_s.rolling(5, min_periods=1, center=True).mean().round(2)
            df["attack_dir"] = df["attack_dir"].rolling(7, min_periods=1, center=True).median().apply(lambda v: 1 if v >= 0 else -1)
        return df
