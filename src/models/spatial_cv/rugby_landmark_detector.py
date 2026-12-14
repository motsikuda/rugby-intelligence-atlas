import cv2
import numpy as np

class RugbyLandmarkAndLawEngine:
    def detect_goalposts_and_dives(self, frame_bgr, person_dets, zone_tag: str, goal_side: int):
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 195]), np.array([180, 48, 255]))
        upper = white[:int(h * 0.45), :]
        col_hits = np.where(np.sum(upper > 0, axis=0) > int(h * 0.16))[0]
        post_x_norm, found_post = None, False
        if len(col_hits) >= 2:
            for i in range(len(col_hits) - 1):
                gap = int(col_hits[i + 1] - col_hits[i])
                if gap >= 18 and int(w * 0.18) >= gap:
                    post_x_norm = float((col_hits[i] + col_hits[i + 1]) / (2.0 * w))
                    found_post = True
                    break
        if found_post and post_x_norm is not None:
            if post_x_norm >= 0.55:
                goal_side, zone_tag = 1, "RIGHT 22M / TRY ZONE"
            elif 0.45 >= post_x_norm:
                goal_side, zone_tag = -1, "LEFT 22M / TRY ZONE"
        dive_detected = False
        if len(person_dets) > 0 and "22M" in zone_tag:
            for box in person_dets.xyxy:
                bw, bh = float(box[2] - box[0]), max(1.0, float(box[3] - box[1]))
                if (bw / bh) >= 1.35 and bw >= 55.0:
                    dive_detected = True
                    break
        return goal_side, zone_tag, dive_detected

    def evaluate_spatial_law_trigger(self, ball_x: float, ball_y: float, we_attack: bool, state: str) -> str:
        if we_attack and 22.0 >= ball_x:
            return "LAW 18/19 (OWN 22M EXIT): Direct touch allowed if ball not carried back into 22m"
        if we_attack and ball_x >= 78.0:
            return "LAW 15/21 (OPP 22M RED ZONE): Attack 15m wide channel or fast forward pick-and-go"
        if not we_attack and (ball_x >= 78.0 or 22.0 >= ball_x):
            return "LAW 15 OFFSIDE WALL (RED ZONE DEFENSE): Hold hindmost-foot line, no cynical hands in ruck"
        if we_attack and ball_x >= 22.0 and 50.0 >= ball_x:
            return "LAW 18.8 (50:22 KICK WINDOW): Target empty back-3 corner inside Opp 22m for lineout throw"
        return f"LAW 10/15 GAINLINE ({state}): Maintain pillar guard and 13-man drift spacing"
