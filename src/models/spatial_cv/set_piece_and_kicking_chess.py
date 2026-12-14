import numpy as np

class SetPieceAndKickingEngine:
    def design_set_piece_play(self, set_piece: str, strike_call: str, opp_lineout_pct: float) -> dict:
        forwards = np.array([[48, 12], [49, 14], [50, 16], [51, 18], [50, 20], [49, 22], [52, 15], [47, 17]], dtype=float)
        backs = np.array([[46, 25], [44, 32], [42, 40], [40, 48], [38, 56], [35, 62], [32, 35]], dtype=float)
        if "Maul" in strike_call:
            path = np.array([[50, 16], [54, 16], [59, 17], [63, 18]], dtype=float)
            gain, prob = round(7.8 + (100.0 - opp_lineout_pct) * 0.08, 1), round(26.0 + (100.0 - opp_lineout_pct) * 0.15, 1)
        elif "Peel" in strike_call:
            path = np.array([[47, 17], [51, 10], [57, 8], [62, 9]], dtype=float)
            gain, prob = 8.4, 24.5
        else:
            path = np.array([[46, 25], [48, 34], [53, 42], [61, 49]], dtype=float)
            gain, prob = round(9.6 + (100.0 - opp_lineout_pct) * 0.06, 1), round(27.5 + (100.0 - opp_lineout_pct) * 0.12, 1)
        return {"forwards": forwards, "backs": backs, "strike_path": path, "expected_gain_m": gain, "strike_try_prob_pct": prob}

    def design_defensive_counter(self, phase_state: str, ball_x: float, ball_y: float, opp_lineout_pct: float) -> dict:
        if "LINEOUT" in phase_state:
            steal_prob = round((1.0 - opp_lineout_pct) * 100.0 + 12.0, 1)
            return {"formation": "Front/Middle Pod Mirror + Tail Sweeper", "trigger": f"Contest jumper #4 at {ball_x:.0f}m ({steal_prob}% steal prob)", "fwd_cue": "Forwards: Mirror front pod; #7 tails off for flat 10-channel chop", "back_cue": "Backs: Press up hard on #12; #15 covers 50:22 touchline"}
        if "SCRUM" in phase_state:
            return {"formation": "7-Man Blitz Drift + Blindside #7 Lock", "trigger": f"Lock openside flanker on #10 at {ball_x:.0f}m", "fwd_cue": "Forwards: Square scrum wheel; #7 shoots on #9 pass release", "back_cue": "Backs: Umbrella drift outside-in; force play toward touchline"}
        return {"formation": "2-Pillar Ruck Guard + Back-3 Pendulum", "trigger": f"Hold 2-man guard around ({ball_x:.0f}m, {ball_y:.0f}m)", "fwd_cue": "Forwards: Guard A/B pillars; 1 jackal threat if isolated (<1.1s)", "back_cue": "Backs: Fan 13-man wall; #15/#11/#14 cover deep 50:22 corners"}
