from typing import Dict, List, Tuple
from pydantic import BaseModel, Field

class TacticalAction(BaseModel):
    action_type: str  # e.g., "kick_50_22", "counter_ruck", "lineout_maul", "sub_front_row", "drop_goal"
    origin_zone: str  # "own_22", "own_half", "opp_half", "opp_22"
    passed_back_into_half: bool = False
    ball_bounced_in_field: bool = False
    defender_on_feet: bool = True
    entered_through_gate: bool = True
    active_players_on_pitch: int = 15
    red_card_duration_mins: int = 0
    front_row_players_available: int = 3
    bench_forwards: int = 5
    bench_backs: int = 3

class WorldRugbyLawVerifier:
    """Deterministic Neuro-Symbolic Verifier for World Rugby Laws (15s Union)."""

    def verify_action(self, action: TacticalAction) -> Tuple[bool, List[str]]:
        violations: List[str] = []

        # Law 3: Matchday Squad & Bench Split (Max 23 players = 15 starters + 8 replacements)
        if (15 + action.bench_forwards + action.bench_backs) > 23:
            violations.append("Law 3.4 Violation: Matchday squad cannot exceed 23 players (max 8 replacements).")

        # Law 3.13: Front-Row Replacement & Uncontested Scrum Trigger
        if action.front_row_players_available < 3:
            violations.append("Law 3.13 Constraint: Fewer than 3 trained front-row players available; scrums must go uncontested (may trigger player reduction under Law 3.16).")

        # Law 18.8 / 50:22 Kick Eligibility
        if action.action_type == "kick_50_22":
            if action.origin_zone not in ("own_22", "own_half"):
                violations.append("Law 18.8 Violation: 50:22 kick must originate from inside the kicking team's own half.")
            if action.passed_back_into_half:
                violations.append("Law 18.8 Violation: Ball cannot be passed/carried back into own half by kicking team prior to 50:22 kick.")
            if not action.ball_bounced_in_field:
                violations.append("Law 18.8 Violation: Kick must bounce in the field of play before crossing the touchline inside the 22m.")

        # Law 15: Breakdown & Counter-Ruck Legality
        if action.action_type == "counter_ruck":
            if not action.defender_on_feet:
                violations.append("Law 15.12 Violation: Players must remain on their feet at the ruck; going off feet incurs a penalty.")
            if not action.entered_through_gate:
                violations.append("Law 15.5 Violation: Arriving players must enter the ruck through the gate (from behind hindmost foot).")

        # Law 14.10: Offside Line at Tackle/Ruck
        if action.active_players_on_pitch < 12:
            violations.append("Law 3 / Minimum Players Alert: Team has dropped below critical player threshold.")

        return (len(violations) == 0, violations)

if __name__ == "__main__":
    verifier = WorldRugbyLawVerifier()
    valid_5022 = TacticalAction(action_type="kick_50_22", origin_zone="own_half", passed_back_into_half=False, ball_bounced_in_field=True)
    illegal_5022 = TacticalAction(action_type="kick_50_22", origin_zone="own_half", passed_back_into_half=True, ball_bounced_in_field=True)
    print("Valid 50:22 Check:", verifier.verify_action(valid_5022))
    print("Illegal 50:22 Check:", verifier.verify_action(illegal_5022))
