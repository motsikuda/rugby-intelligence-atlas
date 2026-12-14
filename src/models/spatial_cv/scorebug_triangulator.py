import re
import cv2
import numpy as np

class BroadcastScorebugTriangulator:
    """Reads top-left TV scorebug & Yellow/Red card banners to retroactively confirm Tries (+5), Conversions (+2), Penalties (+3)."""
    def __init__(self):
        self.ocr = None
        try:
            from rapidocr_onnxruntime import RapidOCR
            self.ocr = RapidOCR()
        except Exception:
            self.ocr = None
        self.last_scores = None
        self.last_half = "1st Half"

    def inspect_frame(self, frame_bgr, t_sec: float, clock_str: str) -> dict:
        h, w = frame_bgr.shape[:2]
        roi = frame_bgr[int(h * 0.015):int(h * 0.145), int(w * 0.015):int(w * 0.36)]
        if roi.size == 0:
            return {"card_alert": "15v15", "score_event": None, "score_str": ""}

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        yellow_px = float(np.mean(cv2.inRange(hsv, np.array([20, 140, 140]), np.array([34, 255, 255])) > 0))
        red_px = float(np.mean(cv2.inRange(hsv, np.array([0, 150, 120]), np.array([10, 255, 255])) > 0))
        card_alert = "RED CARD (14v15)" if red_px > 0.09 else ("YELLOW CARD SIN-BIN (14v15)" if yellow_px > 0.06 else "15v15 Full Strength")

        score_event, score_str = None, ""
        if self.ocr is not None:
            res, _ = self.ocr(roi)
            if res:
                raw_txt = " ".join([item[1] for item in res])
                if "2nd" in raw_txt: self.last_half = "2nd Half"
                elif "1st" in raw_txt: self.last_half = "1st Half"
                nums = [int(n) for n in re.findall(r"\b\d{1,2}\b", raw_txt) if int(n) <= 85]
                if len(nums) >= 2:
                    cur = (nums[0], nums[1])
                    score_str = f"{cur[0]}-{cur[1]} ({self.last_half})"
                    if self.last_scores is not None and cur != self.last_scores:
                        delta = max(cur[0] - self.last_scores[0], cur[1] - self.last_scores[1])
                        if delta in (2, 3, 5, 7):
                            kind = {2: "CONVERSION (+2)", 3: "PENALTY / DROP GOAL (+3)", 5: "TRY CONFIRMED (+5)", 7: "CONVERTED TRY (+7)"}[delta]
                            score_event = f"[{clock_str}] SCOREBUG {kind} -> {cur[0]}-{cur[1]}"
                    self.last_scores = cur
        return {"card_alert": card_alert, "score_event": score_event, "score_str": score_str}
