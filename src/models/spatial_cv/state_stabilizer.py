from collections import Counter
import numpy as np

class TacticalStateStabilizer:
    """Fuses multi-cue pitch triangulation with smooth Kalman-like glide and temporal state hysteresis."""
    def __init__(self, lock_frames: int = 3):
        self.lock_frames = lock_frames
        self.smooth_x = 50.0
        self.smooth_y = 35.0
        self.smooth_bx = 50.0
        self.smooth_by = 35.0
        self.locked_state = "OPEN_PHASE_ATTACK"
        self.locked_dir = 1
        self._state_buf = []
        self._dir_buf = []

    def step(self, raw_cam_x: float, raw_cam_y: float, raw_bx: float, raw_by: float, raw_state: str, raw_dir: int, calib_conf: float = 0.5):
        # 1. Smooth camera & ball coordinates (eliminates erratic teleporting)
        if raw_state != "CLOSEUP_CUT":
            self.smooth_x = round((1.0 - (0.06 + 0.24*calib_conf)) * self.smooth_x + (0.06 + 0.24*calib_conf) * float(raw_cam_x), 2)
            self.smooth_y = round(0.84 * self.smooth_y + 0.16 * float(raw_cam_y), 2)
            self.smooth_bx = round((1.0 - (0.08 + 0.30*calib_conf)) * self.smooth_bx + (0.08 + 0.30*calib_conf) * float(raw_bx), 2)
            self.smooth_by = round(0.78 * self.smooth_by + 0.22 * float(raw_by), 2)

            # 2. Temporal State Hysteresis (requires consensus before switching game phase)
            self._state_buf.append(raw_state)
            if len(self._state_buf) > self.lock_frames:
                self._state_buf.pop(0)
            top_st, cnt = Counter(self._state_buf).most_common(1)[0]
            if cnt >= 2:
                self.locked_state = top_st

            self._dir_buf.append(int(raw_dir))
            if len(self._dir_buf) > 15:
                self._dir_buf.pop(0)
            self.locked_dir = 1 if sum(self._dir_buf) >= 0 else -1

        # 3. Triangulate decisive Pitch Zone from stabilized X-coordinate
        prog_x = self.smooth_bx if self.locked_dir == 1 else (100.0 - self.smooth_bx)
        if prog_x >= 78.0:
            zone = "OPP 22M / RED ZONE"
        elif prog_x >= 50.0:
            zone = "OPP HALF (50m–22m)"
        elif prog_x >= 22.0:
            zone = "OWN HALF (22m–50m)"
        else:
            zone = "OWN 22M EXIT ZONE"

        return self.smooth_x, self.smooth_y, self.smooth_bx, self.smooth_by, self.locked_state, self.locked_dir, zone
