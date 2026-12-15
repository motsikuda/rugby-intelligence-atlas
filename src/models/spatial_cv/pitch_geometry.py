import cv2
import numpy as np

def analyze_pitch_markings_and_flow(frame_bgr, prev_gray, cam_x: float, cam_y: float, px_per_m: float):
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([28, 32, 30]), np.array([92, 255, 255]))
    white = cv2.inRange(hsv, np.array([0, 0, 182]), np.array([180, 58, 255]))
    turf_lines = cv2.bitwise_and(white, cv2.dilate(green, np.ones((7, 7), np.uint8)))

    # 1. Exact Per-Frame Far-Touchline Horizon (where green grass meets macron/Emirates boards)
    col_step = np.linspace(int(w * 0.10), int(w * 0.90), 32).astype(int)
    top_ys, bot_ys = [], []
    for cx in col_step:
        g_col = np.where(green[:, cx] > 0)[0]
        if len(g_col) > int(h * 0.18):
            top_ys.append((cx, float(np.percentile(g_col, 3))))
            bot_ys.append((cx, float(np.percentile(g_col, 98))))
    if len(top_ys) >= 6:
        xs_t, ys_t = np.array([p[0] for p in top_ys]), np.array([p[1] for p in top_ys])
        slope_t, inter_t = np.polyfit(xs_t, ys_t, 1)
        y_far_left = float(np.clip(inter_t, h * 0.08, h * 0.58))
        y_far_right = float(np.clip(slope_t * w + inter_t, h * 0.08, h * 0.58))
    else:
        y_far_left = y_far_right = h * 0.34
    y_near = float(np.clip(np.median([p[1] for p in bot_ys]) if bot_ys else h * 0.96, h * 0.78, h * 0.99))

    # 2. Optical-Flow Camera Pan Odometry
    gray = cv2.cvtColor(cv2.resize(frame_bgr, (320, 180)), cv2.COLOR_BGR2GRAY)
    if prev_gray is not None:
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 15, 2, 5, 1.2, 0)
        pan_dx_m = (-float(np.median(flow[..., 0])) * (w / 320.0)) / max(10.0, px_per_m)
        cam_x = float(np.clip(cam_x + pan_dx_m * 0.85, 6.0, 94.0))

    # 3. Transverse White Pitch-Line Slope (dx / dy) & Solid vs Dashed Classification
    lines = cv2.HoughLinesP(turf_lines, 1, np.pi / 180, threshold=48, minLineLength=int(h * 0.11), maxLineGap=18)
    solid_cnt, dashed_cnt, dx_per_dy = 0, 0, []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4)[:35]:
            if y2 < y1:
                x1, y1, x2, y2 = x2, y2, x1, y1
            dy, dx = float(y2 - y1), float(x2 - x1)
            if dy > h * 0.12 and abs(dx / dy) <= 1.25:
                dx_per_dy.append(dx / dy)
                pxs = np.clip(np.linspace(x1, x2, 24).astype(int), 0, w - 1)
                pys = np.clip(np.linspace(y1, y2, 24).astype(int), 0, h - 1)
                fill = float(np.mean(turf_lines[pys, pxs] > 0))
                if fill >= 0.60: solid_cnt += 1
                elif 0.20 <= fill < 0.60: dashed_cnt += 1
    line_dx_dy = float(np.clip(np.median(dx_per_dy), -0.85, 0.85)) if dx_per_dy else 0.0

    # 4. Asymmetric Goalpost H-Pole Scan & Zone Anchoring
    upper_w = white[:int(h * 0.44), :]
    left_post = bool(np.max(np.sum(upper_w[:, :int(w * 0.46)] > 0, axis=0)) > h * 0.15)
    right_post = bool(np.max(np.sum(upper_w[:, int(w * 0.54):] > 0, axis=0)) > h * 0.15)
    left_green = float(np.mean(green[int(h*0.35):, :int(w * 0.12)] > 0))
    right_green = float(np.mean(green[int(h*0.35):, int(w * 0.88):] > 0))
    zone_tag, goal_side = "MIDFIELD", 0
    if right_post:
        cam_x, zone_tag, goal_side = 0.76 * cam_x + 0.24 * 88.0, "RIGHT 22M / TRY ZONE", 1
    elif left_post:
        cam_x, zone_tag, goal_side = 0.76 * cam_x + 0.24 * 12.0, "LEFT 22M / TRY ZONE", -1
    elif goal_side == 0 and solid_cnt >= 1 and dashed_cnt >= 1 and abs(cam_x - 50.0) < 22.0:
        cam_x, zone_tag = 0.82 * cam_x + 0.18 * 50.0, "HALFWAY_10M_ZONE"
    elif solid_cnt >= 1:
        zone_tag = "22M_SOLID_LINE"

    y_f_avg = 0.5 * (y_far_left + y_far_right)
    b_top = max(0, int(y_f_avg - 0.14 * h))
    b_band = green[b_top:max(b_top+2, int(y_f_avg)), int(w*0.15):int(w*0.85)]
    banner_h_norm = round(float(np.mean(b_band == 0)) * 0.14, 4) if b_band.size > 0 else 0.0
    banner_vis = bool((y_f_avg > h * 0.115) & (banner_h_norm > 0.045))
    homog_meta = {"y_fl": y_far_left / h, "banner_h": banner_h_norm, "banner_px": round(banner_h_norm * h, 1), "banner_vis": banner_vis, "y_fr": y_far_right / h, "y_near": y_near / h, "dx_dy": line_dx_dy, "banner_skew_deg": round(float(np.degrees(np.arctan((y_far_right-y_far_left)/max(1.0,float(w)))+np.arctan(line_dx_dy))),2), "calib_conf": round(min(1.0, 0.35 + 0.15*(solid_cnt+dashed_cnt) + (0.35 if goal_side!=0 else 0.0)), 2)}
    return gray, cam_x, 35.0, zone_tag, goal_side, homog_meta
