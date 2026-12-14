import math, os
import numpy as np
import pandas as pd

TEAM_KIT_PROFILES = {
    "Zimbabwe": {"primary": "Green/White", "hsv_ranges": [((35, 45, 45), (85, 255, 255)), ((0, 0, 195), (180, 45, 255))], "hex": "#16a34a"},
    "Chile": {"primary": "Red/Blue", "hsv_ranges": [((0, 70, 50), (12, 255, 255)), ((165, 70, 50), (180, 255, 255))], "hex": "#dc2626"},
    "South Africa": {"primary": "Springbok Green/Gold", "hsv_ranges": [((35, 50, 40), (85, 255, 220)), ((20, 80, 120), (34, 255, 255))], "hex": "#15803d"},
    "New Zealand": {"primary": "All Blacks Black", "hsv_ranges": [((0, 0, 10), (180, 75, 65))], "hex": "#18181b"},
    "Ireland": {"primary": "Emerald Green", "hsv_ranges": [((40, 55, 45), (85, 255, 240))], "hex": "#10b981"},
    "France": {"primary": "Les Bleus Blue", "hsv_ranges": [((100, 70, 45), (130, 255, 240))], "hex": "#2563eb"},
    "England": {"primary": "Crisp White", "hsv_ranges": [((0, 0, 190), (180, 40, 255))], "hex": "#f8fafc"},
    "Australia": {"primary": "Wallaby Gold", "hsv_ranges": [((18, 90, 120), (34, 255, 255))], "hex": "#eab308"},
    "Argentina": {"primary": "Sky Blue/White", "hsv_ranges": [((90, 45, 110), (112, 220, 255)), ((0, 0, 195), (180, 40, 255))], "hex": "#38bdf8"},
    "Scotland": {"primary": "Navy Blue", "hsv_ranges": [((105, 60, 25), (132, 255, 140))], "hex": "#1e3a8a"},
    "Wales": {"primary": "Scarlet Red", "hsv_ranges": [((0, 80, 50), (10, 255, 255)), ((168, 80, 50), (180, 255, 255))], "hex": "#e11d48"},
    "Fiji": {"primary": "White/Black", "hsv_ranges": [((0, 0, 190), (180, 40, 255))], "hex": "#e2e8f0"},
    "Uruguay": {"primary": "Celeste Sky Blue", "hsv_ranges": [((90, 55, 110), (112, 240, 255))], "hex": "#0ea5e9"},
}

def get_team_kit(team_name: str, override_color: str = "Auto (Team Official Kit)") -> dict:
    presets = {
        "Green / White": {"primary": "Green/White", "hsv_ranges": [((35, 45, 45), (85, 255, 255)), ((0, 0, 195), (180, 45, 255))], "hex": "#16a34a"},
        "Red / Crimson": {"primary": "Red/Crimson", "hsv_ranges": [((0, 70, 50), (12, 255, 255)), ((165, 70, 50), (180, 255, 255))], "hex": "#dc2626"},
        "Blue / Navy": {"primary": "Blue/Navy", "hsv_ranges": [((95, 60, 35), (132, 255, 250))], "hex": "#2563eb"},
        "White": {"primary": "White", "hsv_ranges": [((0, 0, 190), (180, 45, 255))], "hex": "#f8fafc"},
        "Gold / Yellow": {"primary": "Gold/Yellow", "hsv_ranges": [((18, 85, 115), (34, 255, 255))], "hex": "#eab308"},
        "Black": {"primary": "Black", "hsv_ranges": [((0, 0, 10), (180, 75, 65))], "hex": "#18181b"},
    }
    if override_color != "Auto (Team Official Kit)" and override_color in presets:
        return presets[override_color]
    return TEAM_KIT_PROFILES.get(team_name, presets["Blue / Navy"])

class TacticalExperienceBank:
    """UCB1 Multi-Armed Bandit Tactical Memory conditioned on Game State, Pitch Zone & Team DNA."""
    def __init__(self, path: str = "data/processed/tactical_experience_bank.parquet"):
        self.path = path
        if os.path.exists(path):
            df = pd.read_parquet(path)
            if "zone" in df.columns and "play_type" in df.columns:
                self.df = df
                return
        self.df = pd.DataFrame([
            {"state": "OPEN_PHASE_ATTACK", "zone": "Midfield", "play_type": "BACKLINE_SWITCH", "tactic": "Flat 10-12 Switch Into Midfield Seam", "trials": 14, "avg_gain_m": 8.6, "success_rate": 0.69},
            {"state": "OPEN_PHASE_ATTACK", "zone": "Own_22m", "play_type": "KICK_50_22", "tactic": "Territorial Exit Spiral / 50:22 Kick", "trials": 16, "avg_gain_m": 26.5, "success_rate": 0.74},
            {"state": "OPEN_PHASE_ATTACK", "zone": "Red_Zone", "play_type": "FORWARD_POD", "tactic": "2-Pod Short Punch + Wide Cutout Pass", "trials": 12, "avg_gain_m": 6.4, "success_rate": 0.71},
            {"state": "RUCK_BREAKDOWN", "zone": "Midfield", "play_type": "BLINDSIDE_SNIPE", "tactic": "0-Pass #9 Blindside Snipe & Speed Recycle", "trials": 18, "avg_gain_m": 6.1, "success_rate": 0.66},
            {"state": "RUCK_BREAKDOWN", "zone": "Own_22m", "play_type": "BOX_KICK", "tactic": "Caterpillar Box-Kick Contest on 10m Line", "trials": 20, "avg_gain_m": 21.0, "success_rate": 0.76},
            {"state": "RUCK_BREAKDOWN", "zone": "Red_Zone", "play_type": "PICK_AND_GO", "tactic": "Heavy Forward Latch Pick-and-Go Sequence", "trials": 15, "avg_gain_m": 4.8, "success_rate": 0.73},
            {"state": "LINEOUT_CONTEST", "zone": "Red_Zone", "play_type": "DRIVING_MAUL", "tactic": "6-Man Front-Pod Catch & Driving Maul", "trials": 19, "avg_gain_m": 8.2, "success_rate": 0.75},
            {"state": "LINEOUT_CONTEST", "zone": "Midfield", "play_type": "TAIL_STRIKE", "tactic": "4-Man Tail Ball to 10-12 Inside Crash", "trials": 13, "avg_gain_m": 9.5, "success_rate": 0.67},
            {"state": "DRIVING_MAUL", "zone": "Red_Zone", "play_type": "MAUL_WHEEL", "tactic": "Bind Tight-Five & Splinter Blindside Peel", "trials": 14, "avg_gain_m": 7.8, "success_rate": 0.74},
            {"state": "SCRUM_PLATFORM", "zone": "Midfield", "play_type": "NO8_PEEL", "tactic": "No.8 Pick & Blindside 9-14 Overload", "trials": 11, "avg_gain_m": 8.9, "success_rate": 0.65},
            {"state": "TERRITORIAL_KICK_CHASE", "zone": "Midfield", "play_type": "COUNTER_ATTACK", "tactic": "Back-3 Counter-Attack Into Broken Field", "trials": 12, "avg_gain_m": 14.2, "success_rate": 0.64},
        ])
        self.df.to_parquet(self.path, index=False)

    def record_observation(self, state: str, zone: str, tactic: str, observed_gain_m: float, succeeded: bool):
        mask = (self.df["state"] == state) & (self.df["zone"] == zone) & (self.df["tactic"] == tactic)
        if mask.any():
            idx = self.df[mask].index[0]
            n = int(self.df.loc[idx, "trials"])
            self.df.loc[idx, "avg_gain_m"] = round((self.df.loc[idx, "avg_gain_m"] * n + observed_gain_m) / (n + 1), 2)
            self.df.loc[idx, "success_rate"] = round((self.df.loc[idx, "success_rate"] * n + (1.0 if succeeded else 0.0)) / (n + 1), 3)
            self.df.loc[idx, "trials"] = n + 1
            self.df.to_parquet(self.path, index=False)

    def recommend_ucb1(self, state: str, ball_x: float, opp_lineout_pct: float = 0.82, us_tempo_passes: float = 135.0) -> dict:
        zone = "Own_22m" if ball_x < 25.0 else ("Red_Zone" if ball_x > 72.0 else "Midfield")
        sub = self.df[(self.df["state"] == state) & (self.df["zone"] == zone)].copy()
        if len(sub) == 0:
            sub = self.df[self.df["state"] == state].copy()
        if len(sub) == 0:
            sub = self.df.copy()

        total_n = max(1, int(self.df["trials"].sum()))
        scores = []
        for _, r in sub.iterrows():
            ucb = float(r["success_rate"]) + 0.25 * math.sqrt(math.log(total_n) / max(1, int(r["trials"])))
            # Adapt payoff to opponent weakness & our DNA style
            if "KICK" in str(r["play_type"]) and opp_lineout_pct < 0.80:
                ucb += 0.14
            if "BACKLINE" in str(r["play_type"]) and us_tempo_passes > 130:
                ucb += 0.10
            scores.append(ucb)
        sub["ucb_score"] = scores
        best = sub.sort_values(by="ucb_score", ascending=False).iloc[0].to_dict()
        best["resolved_zone"] = zone
        return best
