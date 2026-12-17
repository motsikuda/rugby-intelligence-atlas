import os, numpy as np
from ultralytics import YOLO

DEFAULT_PT = "models/rugby_pitch_keypoints.pt"

class RoboflowPitchKeypointDetector:
    def __init__(self, weights_path: str = DEFAULT_PT):
        self.weights_path = weights_path
        self.model = YOLO(weights_path) if os.path.exists(weights_path) else None
    def detect_landmarks(self, frame_bgr, cam_x: float, zone_tag: str, goal_side: int, homog_meta: dict) -> tuple:
        if self.model is None:
            homog_meta["landmark_src"] = "GEOMETRIC_FALLBACK"
            return cam_x, zone_tag, goal_side, homog_meta
        res = self.model.predict(frame_bgr, imgsz=640, conf=0.25, verbose=False)[0]
        names = getattr(res, "names", {})
        boxes = res.boxes.xywhn.cpu().numpy() if getattr(res, "boxes", None) is not None else np.zeros((0,4))
        cls_ids = res.boxes.cls.cpu().numpy().astype(int) if getattr(res, "boxes", None) is not None else np.zeros(0, dtype=int)
        for b, cid in zip(boxes, cls_ids):
            lbl = str(names.get(int(cid), "")).lower()
            if "goal" in lbl or "post" in lbl:
                goal_side = 1 if b[0] > 0.5 else -1
                zone_tag = "RIGHT 22M / TRY ZONE" if goal_side == 1 else "LEFT 22M / TRY ZONE"
                est_gx = (88.0 if goal_side == 1 else 12.0) + (0.5 - float(b[0])) * 28.0
                cam_x = 0.75 * cam_x + 0.25 * float(np.clip(est_gx, 6.0, 94.0))
            elif "half" in lbl or "50" in lbl:
                est_50 = 50.0 + (0.5 - float(b[0])) * 32.0
                cam_x, zone_tag = 0.80 * cam_x + 0.20 * float(np.clip(est_50, 20.0, 80.0)), "HALFWAY_10M_ZONE"
            elif "banner" in lbl or "board" in lbl:
                homog_meta["banner_vis"], homog_meta["banner_h"] = True, round(float(b[3]), 4)
        homog_meta["landmark_src"] = "ROBOFLOW_PT"
        return cam_x, zone_tag, goal_side, homog_meta
