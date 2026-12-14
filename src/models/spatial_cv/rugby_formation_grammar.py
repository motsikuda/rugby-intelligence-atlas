import numpy as np

def classify_rugby_formation(players_only: list, t_us: str, t_opp: str, ema_bx: float, ema_by: float, ball_dx: float, ball_airborne: bool, prev_we_attack: bool) -> tuple:
    us_pts = [p for p in players_only if p[1] == "Our_XV"]
    opp_pts = [p for p in players_only if p[1] == "Opponent_XV"]
    xs, ys, spds = np.array([p[2] for p in players_only]), np.array([p[3] for p in players_only]), np.array([p[4] for p in players_only])
    mean_spd = float(np.mean(spds))

    # 1. True Possession & Attack Direction from ball proximity + forward momentum (independent of half end)
    us_near = [p for p in us_pts if np.hypot(p[2] - ema_bx, p[3] - ema_by) <= 7.5]
    opp_near = [p for p in opp_pts if np.hypot(p[2] - ema_bx, p[3] - ema_by) <= 7.5]
    us_mean_x = float(np.mean([p[2] for p in us_pts])) if us_pts else 45.0
    opp_mean_x = float(np.mean([p[2] for p in opp_pts])) if opp_pts else 55.0
    us_mom = sum(p[4] for p in us_near) + len(us_near) * 1.4
    opp_mom = sum(p[4] for p in opp_near) + len(opp_near) * 1.4
    we_attack = us_mom >= opp_mom if (us_near or opp_near) else prev_we_attack
    flipped = (we_attack != prev_we_attack) and (mean_spd > 4.4)

    if we_attack:
        attack_dir = 1 if us_mean_x <= opp_mean_x else -1
        possession = f"{t_us} Attacking ({'Left -> Right' if attack_dir == 1 else 'Right <- Left'})"
    else:
        attack_dir = 1 if opp_mean_x <= us_mean_x else -1
        possession = f"{t_opp} Attacking ({'Left -> Right' if attack_dir == 1 else 'Right <- Left'}) | {t_us} Defending"

    # 2. Local Pack (8 players nearest ball) vs Outer Backline Geometry
    pack = sorted(players_only, key=lambda p: np.hypot(p[2] - ema_bx, p[3] - ema_by))[:min(8, len(players_only))]
    p_us, p_opp = [p for p in pack if p[1] == "Our_XV"], [p for p in pack if p[1] == "Opponent_XV"]
    p_std_x = float(np.std([p[2] for p in pack])) if len(pack) >= 3 else 5.0
    p_std_y = float(np.std([p[3] for p in pack])) if len(pack) >= 3 else 5.0
    tight_cnt = int(np.sum(np.hypot(xs - ema_bx, ys - ema_by) <= 5.2))
    us_std_x = float(np.std([p[2] for p in us_pts])) if len(us_pts) >= 3 else 5.0
    opp_std_x = float(np.std([p[2] for p in opp_pts])) if len(opp_pts) >= 3 else 5.0

    if ball_airborne or (ball_dx > 11.0 and mean_spd > 4.3):
        state = "TERRITORIAL_KICK_CHASE"
    elif abs(us_mean_x - opp_mean_x) > 12.0 and min(us_std_x, opp_std_x) < 2.4 and float(np.std(ys)) > 11.0:
        state = "KICKOFF_OR_RESTART"
    elif len(p_us) >= 3 and len(p_opp) >= 3 and p_std_x < 3.5 and p_std_y > 5.0 and mean_spd < 2.6:
        state = "LINEOUT_CONTEST"
    elif len(p_us) >= 3 and len(p_opp) >= 3 and p_std_x < 2.9 and p_std_y < 3.4 and mean_spd < 1.35:
        state = "SCRUM_PLATFORM"
    elif tight_cnt >= 6 and p_std_x < 3.5 and 1.35 <= mean_spd <= 3.3:
        state = "DRIVING_MAUL"
    elif (ema_bx >= 88.0 or ema_bx <= 12.0) and tight_cnt >= 4 and mean_spd < 3.2:
        state = "RED_ZONE_GOAL_LINE_STAND"
    elif tight_cnt >= 4 and mean_spd < 3.3:
        state = "RUCK_BREAKDOWN"
    elif flipped:
        state = "TURNOVER_COUNTER_ATTACK"
    else:
        state = "OPEN_PHASE_ATTACK"
    return state, possession, attack_dir, we_attack
