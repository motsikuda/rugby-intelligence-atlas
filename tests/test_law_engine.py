from src.laws_neuro_symbolic.law_engine import TacticalAction, WorldRugbyLawVerifier

def test_valid_50_22():
    v = WorldRugbyLawVerifier()
    ok, errs = v.verify_action(TacticalAction(action_type="kick_50_22", origin_zone="own_half", ball_bounced_in_field=True))
    assert ok and len(errs) == 0

def test_illegal_50_22_passed_back():
    v = WorldRugbyLawVerifier()
    ok, errs = v.verify_action(TacticalAction(action_type="kick_50_22", origin_zone="own_half", passed_back_into_half=True, ball_bounced_in_field=True))
    assert not ok and any("passed/carried back" in e for e in errs)

def test_illegal_side_entry_ruck():
    v = WorldRugbyLawVerifier()
    ok, errs = v.verify_action(TacticalAction(action_type="counter_ruck", origin_zone="opp_half", entered_through_gate=False))
    assert not ok and any("through the gate" in e for e in errs)

def test_7_1_bomb_squad_bench_legal():
    v = WorldRugbyLawVerifier()
    ok, errs = v.verify_action(TacticalAction(action_type="lineout_maul", origin_zone="opp_22", bench_forwards=7, bench_backs=1))
    assert ok and len(errs) == 0

def test_24_man_squad_illegal():
    v = WorldRugbyLawVerifier()
    ok, errs = v.verify_action(TacticalAction(action_type="lineout_maul", origin_zone="opp_22", bench_forwards=7, bench_backs=2))
    assert not ok
