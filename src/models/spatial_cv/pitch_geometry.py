import cv2
import numpy as np

def analyze_pitch_markings_and_flow(frame_bgr, prev_gray, cam_x: float, cam_y: float, px_per_m: float):
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([30, 35, 35]), np.array([90, 255, 255]))
    white = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([180, 55, 255]))
    turf_lines = cv2.bitwise_and(white, cv2.dilate(green, np.ones((7, 7), np.uint8)))

    gray = cv2.cvtColor(cv2.resize(frame_bgr, (320, 180)), cv2.COLOR_BGR2GRAY)
    if prev_gray is not None:
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 2, 15, 2, 5, 1.2, 0)
        pan_dx_m = (-float(np.median(flow[..., 0])) * (w / 320.0)) / max(10.0, px_per_m)
        cam_x = float(np.clip(cam_x + pan_dx_m * 0.85, 6.0, 94.0))

    lines = cv2.HoughLinesP(turf_lines, 1, np.pi / 180, threshold=55, minLineLength=int(h * 0.14), maxLineGap=18)
    solid_count, dashed_count, turf_angles = 0, 0, []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4)[:25]:
            length = float(np.hypot(x2 - x1, y2 - y1))
            angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            if 35.0 <= abs(angle) <= 89.0 and length > h * 0.15:
                turf_angles.append(abs(angle))
                pts_x = np.clip(np.linspace(x1, x2, 24).astype(int), 0, w - 1)
                pts_y = np.clip(np.linspace(y1, y2, 24).astype(int), 0, h - 1)
                fill = float(np.mean(turf_lines[pts_y, pts_x] > 0))
                if fill >= 0.62:
                    solid_count += 1
                elif 0.22 <= fill < 0.62:
                    dashed_count += 1

    turf_angle_deg = float(np.median(turf_angles)) if turf_angles else 78.0
    left_green = float(np.mean(green[:, :int(w * 0.12)] > 0))
    right_green = float(np.mean(green[:, int(w * 0.88):] > 0))
    goalpost_visible = bool(np.max(np.sum(white[:int(h * 0.45), :] > 0, axis=0)) > h * 0.26)

    zone_tag = "MIDFIELD"
    if goalpost_visible or right_green < 0.35:
        cam_x, zone_tag = 0.78 * cam_x + 0.22 * 88.0, "OPP 22M / TRY ZONE"
    elif left_green < 0.35:
        cam_x, zone_tag = 0.78 * cam_x + 0.22 * 12.0, "OWN 22M / TRY ZONE"
    elif solid_count >= 1 and dashed_count >= 1:
        cam_x, zone_tag = 0.82 * cam_x + 0.18 * 50.0, "HALFWAY_10M_ZONE"
    elif solid_count >= 1:
        zone_tag = "22M_SOLID_LINE"

    return gray, cam_x, 35.0, zone_tag, False, turf_angle_deg
