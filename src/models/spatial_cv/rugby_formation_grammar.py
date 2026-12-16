import numpy as np

def classify_rugby_formation(players_only: list, t_us: str, t_opp: str, ema_bx: float, ema_by: float, ball_dx: float, ball_airborne: bool, prev_we_attack: bool, half_our_dir: int = 1, topo_state: str = "") -> tuple:
    us_pts = [p for p in players_only if p[1] == "Our_XV"]
    opp_pts = [p for p in players_only if p[1] == "Opponent_XV"]
    xs, ys, spds = np.array([p[2] for p in players_only]), np.array([p[3] for p in players_only]), np.array([p[4] for p in players_only])
    mean_spd = float(np.mean(spds))
    us_near = sorted(us_pts, key=lambda p: np.hypot(p[2] - ema_bx, p[3] - ema_by))[:3]
    opp_near = sorted(opp_pts, key=lambda p: np.hypot(p[2] - ema_bx, p[3] - ema_by))[:3]
    us_mom = sum(p[4] for p in us_near) + len(us_near) * 1.5
    opp_mom = sum(p[4] for p in opp_near) + len(opp_near) * 1.5
    us_asp = (np.std([p[3] for p in us_pts])/max(1.2, np.std([p[2] for p in us_pts]))) if len(us_pts) >= 3 else 2.0
    op_asp = (np.std([p[3] for p in opp_pts])/max(1.2, np.std([p[2] for p in opp_pts]))) if len(opp_pts) >= 3 else 2.0
    if us_asp >= 2.6 and op_asp <= 1.9: we_attack = False
    elif op_asp >= 2.6 and us_asp <= 1.9: we_attack = True
    else: we_attack = us_mom >= opp_mom if (us_near or opp_near) else prev_we_attack
    attack_dir = half_our_dir if we_attack else -half_our_dir
    arrow = "Left to Right" if attack_dir == 1 else "Right to Left"
    possession = f"{t_us} Attacking ({arrow})" if we_attack else f"{t_opp} Attacking ({arrow}) - {t_us} Defending"
    pack = sorted(players_only, key=lambda p: np.hypot(p[2] - ema_bx, p[3] - ema_by))[:min(8, len(players_only))]
    p_us, p_opp = [p for p in pack if p[1] == "Our_XV"], [p for p in pack if p[1] == "Opponent_XV"]
    p_std_x = float(np.std([p[2] for p in pack])) if len(pack) >= 3 else 8.0
    p_std_y = float(np.std([p[3] for p in pack])) if len(pack) >= 3 else 8.0
    tight_cnt = int(np.sum(np.hypot(xs - ema_bx, ys - ema_by) <= 4.6))
    if topo_state in ("SCRUM_PLATFORM","LINEOUT_CONTEST","DRIVING_MAUL","RED_ZONE_GOAL_LINE_STAND"):
        state = topo_state
    elif ball_airborne or (ball_dx > 10.5 and mean_spd > 4.2):
        state = "TERRITORIAL_KICK_CHASE"
    elif len(p_us) >= 2 and len(p_opp) >= 2 and mean_spd < 3.0 and (topo_state == "LINEOUT_CHAIN" or ((ema_by <= 18.5 or ema_by >= 51.5 or (p_std_x < 5.5 and p_std_y > 6.5)))):
        state = "LINEOUT_CONTEST"
    elif len(p_us) >= 2 and len(p_opp) >= 2 and tight_cnt >= 5 and mean_spd < 1.55:
        state = "SCRUM_PLATFORM"
    elif tight_cnt >= 5 and 0.35 <= mean_spd <= 2.6:
        state = "DRIVING_MAUL"
    elif (ema_bx >= 85.0 or ema_bx <= 15.0) and tight_cnt >= 3 and mean_spd < 3.4:
        state = "RED_ZONE_GOAL_LINE_STAND"
    elif tight_cnt >= 3 and mean_spd < 3.6:
        state = "RUCK_BREAKDOWN"
    elif (we_attack != prev_we_attack) and mean_spd > 4.4:
        state = "TURNOVER_COUNTER_ATTACK"
    else:
        state = "OPEN_PHASE_ATTACK"
    return state, possession, attack_dir, we_attack
