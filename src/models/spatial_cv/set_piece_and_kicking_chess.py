import numpy as np
import pandas as pd

class SetPieceAndKickingEngine:
    """World 2: Lineout Pod Steal Calculus & Wind-Adjusted 50:22 Projectile Physics."""

    def analyze_lineout_call(self, throw_zone: str = "Middle (4-Man Pod)", throw_speed_mps: float = 14.5, opp_steal_rate: float = 0.12):
        # Longer throws give defensive jumpers more time to read and mirror
        flight_time = {"Front (2-m)": 0.42, "Middle (4-Man Pod)": 0.68, "Tail (6-Man Long)": 0.95}.get(throw_zone, 0.68)
        speed_factor = 14.5 / max(throw_speed_mps, 10.0)
        adj_flight = flight_time * speed_factor

        steal_prob = float(np.clip(opp_steal_rate * (adj_flight / 0.65) ** 1.4, 0.02, 0.65))
        maul_platform_prob = float(np.clip((1.0 - steal_prob) * (0.85 if "Tail" not in throw_zone else 0.55), 0.10, 0.95))
        clean_9_ball_prob = float(np.clip((1.0 - steal_prob) * (0.92 if "Tail" in throw_zone else 0.78), 0.15, 0.96))

        return {
            "flight_time_sec": round(adj_flight, 2),
            "steal_risk_pct": round(steal_prob * 100, 1),
            "maul_launch_prob_pct": round(maul_platform_prob * 100, 1),
            "quick_strike_9_prob_pct": round(clean_9_ball_prob * 100, 1),
        }

    def simulate_50_22_kick(self, kicker_x: float, kicker_y: float, kick_power_mps: float = 28.0, launch_deg: float = 34.0, wind_mps: float = 4.0, wind_dir: str = "Tailwind"):
        # Projectile kinematics with aerodynamic drag & wind vector
        g = 9.81
        rad = np.radians(launch_deg)
        v_x0 = kick_power_mps * np.cos(rad)
        v_z0 = kick_power_mps * np.sin(rad)

        wind_vx = wind_mps if wind_dir == "Tailwind" else (-wind_mps if wind_dir == "Headwind" else 0.0)
        wind_vy = wind_mps * 0.6 if wind_dir == "Crosswind (L->R)" else (-wind_mps * 0.6 if wind_dir == "Crosswind (R->L)" else 0.0)

        t_air = (2.0 * v_z0) / g * 0.88  # spiral drag factor
        carry_x = (v_x0 * 0.64 + wind_vx * 0.50) * t_air
        land_x = float(np.clip(kicker_x + carry_x, 0.0, 100.0))

        # Aim toward nearest touchline (y=0 or y=70)
        target_side = 68.0 if kicker_y >= 35.0 else 2.0
        lateral_v = (target_side - kicker_y) / max(t_air * 1.25, 0.5) + wind_vy * 0.6
        land_y = float(np.clip(kicker_y + lateral_v * t_air, 0.0, 70.0))

        # Bounce & roll ~11m after landing
        roll_x = float(np.clip(land_x + 11.0 + wind_vx * 0.5, 0.0, 100.0))
        roll_y = float(np.clip(land_y + (5.5 if target_side > 35 else -5.5) + wind_vy * 0.4, -2.0, 72.0))

        bounced_in_field = (0.0 < land_y < 70.0) and (land_x < 100.0)
        crossed_touch_in_22 = (78.0 <= roll_x < 100.0) and (roll_y <= 0.0 or roll_y >= 70.0)
        legal_origin = kicker_x <= 50.0

        is_50_22 = legal_origin and bounced_in_field and crossed_touch_in_22
        return {
            "land_xy": (round(land_x, 1), round(land_y, 1)),
            "touch_xy": (round(roll_x, 1), round(np.clip(roll_y, 0.0, 70.0), 1)),
            "hang_time_sec": round(t_air, 2),
            "is_50_22_success": is_50_22,
            "reason": "50:22 LINEOUT WON!" if is_50_22 else ("Ball went out on the full" if not bounced_in_field else ("Failed to reach 22m / touchline" if not crossed_touch_in_22 else "Kicked from opp half"))
        }

if __name__ == "__main__":
    sp = SetPieceAndKickingEngine()
    print("Lineout Audit:", sp.analyze_lineout_call("Middle (4-Man Pod)", 15.0, 0.14))
    print("50:22 Kick Sim:", sp.simulate_50_22_kick(38.0, 48.0, 29.0, 33.0, 5.0, "Tailwind"))
