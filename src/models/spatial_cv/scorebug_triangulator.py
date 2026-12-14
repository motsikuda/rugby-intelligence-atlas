import cv2, numpy as np

class BroadcastScorebugTriangulator:
    def __init__(self):
        self.last_scores = None
        self._sub_cooldown = -60.0
    def inspect_frame(self, frame_bgr, t_sec: float, clock_str: str) -> dict:
        h, w = frame_bgr.shape[:2]
        roi = frame_bgr[int(h*0.015):int(h*0.145), int(w*0.015):int(w*0.36)]
        if roi.size == 0: return {"card_alert":"15v15","score_event":None,"score_str":"","sub_event":None}
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        y_px = float(np.mean(cv2.inRange(hsv, np.array([20,140,140]), np.array([34,255,255])) > 0))
        r_px = float(np.mean(cv2.inRange(hsv, np.array([0,150,120]), np.array([10,255,255])) > 0))
        card = "RED CARD (14v15)" if r_px > 0.09 else ("YELLOW CARD SIN-BIN (14v15)" if y_px > 0.06 else "15v15 Full Strength")
        low_roi = frame_bgr[int(h*0.76):int(h*0.92), int(w*0.18):int(w*0.82)]
        sub_ev = None
        if low_roi.size > 0 and (t_sec - self._sub_cooldown) >= 45.0:
            lhsv = cv2.cvtColor(low_roi, cv2.COLOR_BGR2HSV)
            non_green = float(np.mean(cv2.inRange(lhsv, np.array([28,30,30]), np.array([92,255,255])) == 0))
            high_contrast = float(np.std(cv2.cvtColor(low_roi, cv2.COLOR_BGR2GRAY)))
            if non_green > 0.72 and high_contrast > 48.0 and t_sec >= 2580.0:
                self._sub_cooldown = t_sec
                sub_ev = f"[{clock_str}] BENCH SUBSTITUTION DETECTED: Fresh Finisher Rotation ON"
        return {"card_alert": card, "score_event": None, "score_str": "", "sub_event": sub_ev}
