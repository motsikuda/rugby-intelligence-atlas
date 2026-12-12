import numpy as np

class SetPieceAndKickingEngine:
    """World 2: Lineout Pod Steal Calculus, Wind-Adjusted 50:22 Physics & Set-Piece Strike Designer."""

    def analyze_lineout_call(self, throw_zone: str = "Middle (4-Man Pod)", throw_speed_mps: float = 14.5, opp_steal_rate: float = 0.12):
        flight_time = {"Front (2-m)": 0.42, "Middle (4-Man Pod)": 0.68, "Tail (6-Man Long)": 0.95}.get(throw_zone, 0.68)
        adj_flight = flight_time * (14.5 / max(throw_speed_mps, 10.0))
        steal_prob = float(np.clip(opp_steal_rate * (adj_flight / 0.65) ** 1.4, 0.02, 0.65))
        maul_prob = float(np.clip((1.0 - steal_prob) * (0.85 if "Tail" not in throw_zone else 0.55), 0.10, 0.95))
        strike_prob = float(np.clip((1.0 - steal_prob) * (0.92 if "Tail" in throw_zone else 0.78), 0.15, 0.96))
        return {
            "flight_time_sec": round(adj_flight, 2),
            "steal_risk_pct": round(steal_prob * 100, 1),
            "maul_launch_prob_pct": round(maul_prob * 100, 1),
            "quick_strike_9_prob_pct": round(strike_prob * 100, 1),
        }

    def simulate_50_22_kick(self, kicker_x: float, kicker_y: float, kick_power_mps: float = 28.0, launch_deg: float = 34.0, wind_mps: float = 4.0, wind_dir: str = "Tailwind"):
        g = 9.81
        rad = np.radians(launch_deg)
        v_x0, v_z0 = kick_power_mps * np.cos(rad), kick_power_mps * np.sin(rad)
        wind_vx = wind_mps if wind_dir == "Tailwind" else (-wind_mps if wind_dir == "Headwind" else 0.0)
        wind_vy = wind_mps * 0.6 if wind_dir == "Crosswind (L->R)" else (-wind_mps * 0.6 if wind_dir == "Crosswind (R->L)" else 0.0)

        t_air = (2.0 * v_z0) / g * 0.88
        land_x = float(np.clip(kicker_x + (v_x0 * 0.64 + wind_vx * 0.50) * t_air, 0.0, 100.0))
        target_side = 68.0 if kicker_y >= 35.0 else 2.0
        lateral_v = (target_side - kicker_y) / max(t_air * 1.25, 0.5) + wind_vy * 0.6
        land_y = float(np.clip(kicker_y + lateral_v * t_air, 0.0, 70.0))

        roll_x = float(np.clip(land_x + 11.0 + wind_vx * 0.5, 0.0, 100.0))
        roll_y = float(np.clip(land_y + (5.5 if target_side > 35 else -5.5) + wind_vy * 0.4, -2.0, 72.0))

        bounced_in_field = (0.0 < land_y < 70.0) and (land_x < 100.0)
        crossed_touch_in_22 = (78.0 <= roll_x < 100.0) and (roll_y <= 0.0 or roll_y >= 70.0)
        is_50_22 = (kicker_x <= 50.0) and bounced_in_field and crossed_touch_in_22
        return {
            "land_xy": (round(land_x, 1), round(land_y, 1)),
            "touch_xy": (round(roll_x, 1), round(np.clip(roll_y, 0.0, 70.0), 1)),
            "hang_time_sec": round(t_air, 2),
            "is_50_22_success": is_50_22,
            "reason": "50:22 LINEOUT WON!" if is_50_22 else ("Out on the full" if not bounced_in_field else "Short of 22m / touchline")
        }

    def design_set_piece_play(self, set_piece: str = "Lineout (6-Man Pod)", play_call: str = "Tail Ball -> 10-12 Switch Strike", lineout_x: float = 68.0):
        if "Lineout" in set_piece:
            fwd_y = np.linspace(63.0, 51.0, 6) if "6-Man" in set_piece else np.linspace(63.0, 55.0, 4)
            forwards = np.column_stack([np.full_like(fwd_y, lineout_x), fwd_y])
            backs = np.array([
                [lineout_x - 2.0, 48.0], [lineout_x - 7.0, 38.0], [lineout_x - 9.0, 28.0],
                [lineout_x - 11.0, 19.0], [lineout_x - 13.0, 10.0], [lineout_x - 6.0, 66.0], [lineout_x - 16.0, 24.0]
            ])
            if "Maul" in play_call:
                strike_path = np.array([[lineout_x, 59.0], [lineout_x + 4.0, 58.5], [lineout_x + 9.0, 58.0]])
                gain_m, try_prob = 8.4, 24.5
            elif "Switch" in play_call:
                strike_path = np.array([[lineout_x - 2.0, 48.0], [lineout_x - 7.0, 38.0], [lineout_x - 2.0, 33.0], [lineout_x + 7.5, 35.0]])
                gain_m, try_prob = 11.2, 29.0
            else:
                strike_path = np.array([[lineout_x, 62.0], [lineout_x + 2.0, 66.0], [lineout_x + 10.5, 67.0]])
                gain_m, try_prob = 9.6, 26.0
        else:
            forwards = np.array([
                [lineout_x, 33.0], [lineout_x, 35.0], [lineout_x, 37.0],
                [lineout_x - 1.5, 34.0], [lineout_x - 1.5, 36.0],
                [lineout_x - 2.0, 32.0], [lineout_x - 2.0, 38.0], [lineout_x - 3.0, 35.0]
            ])
            backs = np.array([
                [lineout_x - 3.5, 33.5], [lineout_x - 8.0, 25.0], [lineout_x - 10.0, 17.0],
                [lineout_x - 12.0, 10.0], [lineout_x - 13.0, 4.0], [lineout_x - 6.0, 52.0], [lineout_x - 16.0, 20.0]
            ])
            if "No. 8" in play_call:
                strike_path = np.array([[lineout_x - 3.0, 35.0], [lineout_x - 1.0, 44.0], [lineout_x + 8.0, 50.0]])
                gain_m, try_prob = 9.1, 23.0
            else:
                strike_path = np.array([[lineout_x - 3.5, 33.5], [lineout_x - 8.0, 25.0], [lineout_x - 3.0, 18.0], [lineout_x + 9.0, 13.0]])
                gain_m, try_prob = 11.8, 31.0

        return {
            "forwards": forwards, "backs": backs, "strike_path": strike_path,
            "expected_gain_m": gain_m, "strike_try_prob_pct": try_prob
        }

if __name__ == "__main__":
    sp = SetPieceAndKickingEngine()
    print("50:22 Calibrated Sim:", sp.simulate_50_22_kick(38.0, 48.0, 28.5, 33.0, 5.0, "Tailwind"))
    play = sp.design_set_piece_play()
    print("Set-Piece Strike Gain:", play["expected_gain_m"], "m | Try Prob:", play["strike_try_prob_pct"], "%")
