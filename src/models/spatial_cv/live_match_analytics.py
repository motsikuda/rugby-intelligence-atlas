import numpy as np

class LiveMatchAnalyticsTracker:
    """Tracks realistic tackles (~88%), true linebreaks (~12%), channel penetration, pack fatigue & try probability."""
    def __init__(self):
        self.tackles_completed = 0
        self.linebreaks = 0
        self.channel_hits = {"Left 15m": 0, "10-12 Seam": 0, "12-13 Seam": 0, "Right 15m": 0}
        self.baseline_pack_spd = None
        self.pack_fatigue_pct = 0.0
        self._last_collision_sec = -10.0

    def _channel_name(self, y_m: float) -> str:
        if y_m < 18.0: return "Left 15m"
        if y_m < 35.0: return "10-12 Seam"
        if y_m < 52.0: return "12-13 Seam"
        return "Right 15m"

    def update(self, t_sec: float, players: list, ball_x: float, ball_y: float, phase_state: str, max_gap: float, attack_dir: int = 1) -> dict:
        us = [p for p in players if p[1] == "Our_XV"]
        opp = [p for p in players if p[1] == "Opponent_XV"]

        all_spds = [p[4] for p in players if p[4] > 0.3]
        if all_spds:
            cur_spd = float(np.mean(all_spds))
            if self.baseline_pack_spd is None:
                self.baseline_pack_spd = max(3.6, cur_spd)
            decay = max(0.0, (self.baseline_pack_spd - cur_spd) / self.baseline_pack_spd) * 100.0
            step_load = 0.08 if cur_spd > 4.2 else (0.03 if cur_spd > 1.8 else -0.05); self.pack_fatigue_pct = round(float(np.clip(self.pack_fatigue_pct + step_load, 4.0, 78.0)), 1)

        # Realistic Collision Physics: Tackle if attacker slows (<4.2 m/s); Linebreak only if attacker pierces past defender at >4.2 m/s
        if (t_sec - self._last_collision_sec) >= 1.8 and us and opp:
            for a in us:
                for d in opp:
                    if np.hypot(a[2] - d[2], a[3] - d[3]) <= 3.4:
                        self._last_collision_sec = t_sec
                        ch = self._channel_name(a[3])
                        pierced = (a[2] > d[2] + 0.6) if attack_dir == 1 else (a[2] < d[2] - 0.6)
                        if a[4] >= 4.2 and pierced:
                            self.linebreaks += 1
                            self.channel_hits[ch] += 1
                        else:
                            self.tackles_completed += 1
                        break

        red_zone = max(0.0, (ball_x - 68.0) / 32.0) if attack_dir == 1 else max(0.0, (32.0 - ball_x) / 32.0)
        seam_f = min(1.0, max_gap / 10.0) if max_gap >= 4.8 else 0.14
        try_prob = int(np.clip(round((0.10 + 0.56 * red_zone + 0.28 * seam_f) * 100), 4, 88))
        return {"tackles": self.tackles_completed, "linebreaks": self.linebreaks, "pack_fatigue_pct": self.pack_fatigue_pct, "try_prob_pct": try_prob, "top_channel": max(self.channel_hits, key=self.channel_hits.get)}
