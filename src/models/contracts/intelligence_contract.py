from dataclasses import dataclass, asdict
import pandas as pd

@dataclass
class EnvironmentalAnchors:
    hoarding_y_far: float
    hoarding_tilt: float
    goalpost_anchor_m: float
    calib_conf: float
    evidence_state: str

@dataclass
class IntelligenceOutput:
    clock: str
    time_sec: float
    observation: dict
    interpretation: dict
    prediction: dict
    recommendation: dict
    uncertainty: dict
    law_version_id: str = "world_rugby_2026_11"
    def to_dict(self): return asdict(self)

@dataclass
class PossessionSequence:
    seq_id: int
    team: str
    start_clock: str
    end_clock: str
    start_x: float
    end_x: float
    net_gain_m: float
    xgv_delta: float
    phases: list

def build_intelligence_stream(tracks_df: pd.DataFrame, t_us: str, t_opp: str) -> list:
    if len(tracks_df) == 0: return []
    f = tracks_df.drop_duplicates("time_sec").sort_values("time_sec")
    out = []
    for r in f.itertuples():
        bx = float(getattr(r, "ball_x_rts", getattr(r, "ball_x", 50.0)))
        by = float(getattr(r, "ball_y_rts", getattr(r, "ball_y", 35.0)))
        conf = float(getattr(r, "calib_conf", 0.5))
        ev = str(getattr(r, "evidence_state", "INFERRED"))
        out.append(IntelligenceOutput(clock=str(r.clock), time_sec=float(r.time_sec), observation={"ball_x_m": bx, "ball_y_m": by, "banner_clearance_m": 5.0, "banner_rel_shear_deg": round(float(getattr(r, "banner_skew_deg", 0.0)), 2)}, interpretation={"state": str(r.state), "possession": str(r.possession), "zone": str(r.zone_tag), "topo": str(getattr(r, "topo_state", "OPEN_SPREAD"))}, prediction={"xgv": float(getattr(r, "xgv", 0.0)), "try_prob": float(getattr(r, "try_prob", 15.0))}, recommendation={"tactical_cue": str(getattr(r, "tactical_cue", "Hold shape"))}, uncertainty={"calib_conf": conf, "evidence_state": ev, "err_radius_m": round(2.5 + 12.0*(1.0-conf), 1)}).to_dict())
    return out
