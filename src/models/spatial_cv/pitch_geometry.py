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
    if prev_gray is not None and float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))) < 34.0:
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

    y_f_avg = 0.5 * (y_far_left + y_far_right)
    g_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    dy_e = np.abs(cv2.Sobel(g_full, cv2.CV_32F, 0, 1, ksize=3))
    b_top_lim = max(0, int(y_f_avg - 0.22 * h))
    b_bot_lim = max(b_top_lim + 6, int(y_f_avg) - 2)
    if y_f_avg > h * 0.11 and b_bot_lim - b_top_lim >= 8:
        prof = np.mean(dy_e[b_top_lim:b_bot_lim, int(w*0.15):int(w*0.85)], axis=1)
        hits = np.where(prof[:-6] > np.mean(prof)*1.25)[0]; best_r = int(hits[0]) if len(hits) > 0 else (int(np.argmax(prof[:-6])) if len(prof) > 6 else 0)
        b_px = float(max(0, (b_bot_lim - (b_top_lim + best_r))))
    else:
        b_px = 0.0
    banner_h_norm = round(b_px / float(h), 4)
    banner_vis = bool((y_f_avg > h * 0.115) and (b_px >= 10.0))
    turf_band = green[max(0, int(y_f_avg)-4):min(h, int(y_f_avg)+16), :]
    turf_cols = np.any(turf_band > 0, axis=0)
    post_w = white[max(0, int(y_f_avg - 0.34*h)):min(h, int(y_f_avg)+8), :]
    col_h = np.sum(post_w > 0, axis=0) * turf_cols
    left_post = bool(np.max(col_h[:int(w * 0.45)]) > h * 0.14)
    right_post = bool(np.max(col_h[int(w * 0.55):]) > h * 0.14)
    tram_band = turf_lines[min(h-2, int(y_f_avg)+4):min(h, int(y_f_avg + 0.28*h)), int(w*0.12):int(w*0.88)]
    tram_rows = np.mean(tram_band > 0, axis=1) if tram_band.size > 0 else np.array([])
    tramline_vis = bool(np.sum((tram_rows > 0.05) & (tram_rows < 0.42)) >= 2)
    zone_tag, goal_side = "MIDFIELD", 0
    if right_post:
        cam_x, zone_tag, goal_side = 0.55 * cam_x + 0.45 * 88.0, "RIGHT 22M / TRY ZONE", 1
    elif left_post:
        cam_x, zone_tag, goal_side = 0.55 * cam_x + 0.45 * 12.0, "LEFT 22M / TRY ZONE", -1
    elif tramline_vis:
        zone_tag = "LINEOUT_5M_15M_ZONE"
    elif solid_cnt >= 1 and dashed_cnt >= 1 and abs(cam_x - 50.0) < 44.0:
        cam_x, zone_tag = 0.82 * cam_x + 0.18 * 50.0, "HALFWAY_10M_ZONE"
    elif solid_cnt >= 1:
        zone_tag = "22M_SOLID_LINE"
    else:
        cam_x = 0.96 * cam_x + 0.04 * 50.0
    if abs(line_dx_dy) < 0.01: line_dx_dy = float(np.clip((50.0 - cam_x) * 0.0042, -0.18, 0.18))
    homog_meta = {"y_fl": y_far_left / h, "banner_h": banner_h_norm, "banner_px": round(b_px, 1), "banner_vis": banner_vis, "tramline_vis": tramline_vis, "y_fr": y_far_right / h, "y_near": y_near / h, "dx_dy": line_dx_dy, "banner_skew_deg": round(float(np.degrees(np.arctan((y_far_right-y_far_left)/max(1.0,float(w)))+np.arctan(line_dx_dy))),2), "calib_conf": round(min(1.0, 0.35 + 0.15*(solid_cnt+dashed_cnt) + (0.35 if goal_side!=0 else (0.20 if tramline_vis else 0.0))), 2)}
    return gray, cam_x, 35.0, zone_tag, goal_side, homog_meta
