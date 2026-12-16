import numpy as np

class BallInHandPossessionGraph:
    def __init__(self):
        self.carrier_id = None
        self.carrier_side = "Our_XV"
        self.pass_count = 0
        self.hold_frames = 0
    def update(self, players_only: list, bx: float, by: float, prev_we_attack: bool) -> tuple:
        if not players_only:
            return prev_we_attack, self.pass_count, None
        nearest = min(players_only, key=lambda p: np.hypot(p[2] - bx, p[3] - by))
        dist = float(np.hypot(nearest[2] - bx, nearest[3] - by))
        if dist <= 3.2:
            if self.carrier_id is not None and nearest[0] != self.carrier_id and nearest[1] == self.carrier_side:
                self.pass_count += 1
            self.carrier_id = nearest[0]
            self.carrier_side = nearest[1]
            self.hold_frames = 6
        elif self.hold_frames > 0:
            self.hold_frames -= 1
        else:
            self.carrier_side = "Our_XV" if prev_we_attack else "Opponent_XV"
        return (self.carrier_side == "Our_XV"), self.pass_count, self.carrier_id
