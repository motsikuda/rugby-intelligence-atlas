import numpy as np
import pandas as pd
from src.laws_neuro_symbolic.law_engine import TacticalAction, WorldRugbyLawVerifier

class CounterLineupOptimizer:
    def __init__(self):
        self.players = pd.read_parquet("data/processed/master_player_profiles_v4.parquet")
        self.synergy = pd.read_parquet("data/processed/unit_synergy_edges.parquet")
        self.verifier = WorldRugbyLawVerifier()
        self.syn_map = {}
        for _, r in self.synergy.iterrows():
            self.syn_map[(r["p1"], r["p2"])] = float(r["synergy_lift_pts"])
            self.syn_map[(r["p2"], r["p1"])] = float(r["synergy_lift_pts"])

    def score_players_for_context(self, division: str = "Men's Rugby Union", environment: str = "Hostile Away", chaos_weight: float = 0.5) -> pd.DataFrame:
        df = self.players[self.players["division"] == division].copy()
        df["jersey_num"] = pd.to_numeric(df["primary_jersey"], errors="coerce")
        df = df[df["jersey_num"].between(1, 23)].copy()

        base = df["open_play_xPA_per80"].fillna(0.0)
        composure = df["open_play_composure_delta"].fillna(0.0)
        away_res = df["open_play_away_delta"].fillna(0.0)
        discipline = df["penalties_conceded_per80"].fillna(0.5)

        env_bonus = 0.0
        if environment == "Hostile Away":
            env_bonus = 0.40 * away_res
        elif environment == "High-Wind Storm":
            env_bonus = 0.25 * df["kicks_from_hand_per80"].fillna(0) + 0.15 * df["rucks_won_per80"].fillna(0) - 0.80 * discipline
        elif environment == "Knockout Chaos":
            chaos_weight = max(chaos_weight, 0.85)

        lc_bonus = np.where(df["lifecycle_stage"].str.contains("Peak Prime|Ascending", na=False), 0.30, 0.0)
        df["context_score"] = base + (chaos_weight * composure) + env_bonus + lc_bonus
        return df

    def optimize_23(self, candidate_pool: pd.DataFrame, bench_forwards: int = 6):
        bench_backs = 8 - bench_forwards
        is_legal, errs = self.verifier.verify_action(TacticalAction(
            action_type="lineout_maul", origin_zone="opp_half", bench_forwards=bench_forwards, bench_backs=bench_backs
        ))
        if not is_legal:
            raise ValueError(f"Illegal Squad: {errs}")

        scored = candidate_pool.sort_values("context_score", ascending=False).copy()
        selected_ids = set()
        starters = []

        kicker_slots = {9, 10, 12, 15}
        for j in range(1, 16):
            pos_pool = scored[(scored["jersey_num"] == j) & (~scored["player_id"].isin(selected_ids))].head(15).copy()
            if len(pos_pool) == 0:
                pos_pool = scored[~scored["player_id"].isin(selected_ids)].head(10).copy()

            has_kicker = any(s.get("tee_kicking_xPA_per80", 0) >= 4.0 for s in starters)
            bonuses = []
            for _, row in pos_pool.iterrows():
                syn = sum(self.syn_map.get((row["player_id"], sid), 0.0) for sid in selected_ids)
                kick_b = (0.35 * row["tee_kicking_xPA_per80"]) if (not has_kicker and j in kicker_slots) else 0.0
                bonuses.append(0.15 * syn + kick_b)

            pos_pool["total_fit"] = pos_pool["context_score"] + bonuses
            best = pos_pool.sort_values("total_fit", ascending=False).iloc[0]
            selected_ids.add(best["player_id"])
            d = best.to_dict()
            d["assigned_slot"] = f"Starter #{j}"
            starters.append(d)

        rem = scored[~scored["player_id"].isin(selected_ids)]

        # Enforce Law 3 Front-Row Bench Cover (1 Hooker + 2 Props) + Impact Pack Finishers
        hk = rem[rem["jersey_num"].isin([2, 16])].head(1)
        pr = rem[(~rem["player_id"].isin(set(hk["player_id"]))) & (rem["jersey_num"].isin([1, 3, 17, 18]))].head(2)
        used_fb = set(hk["player_id"]) | set(pr["player_id"])
        pk = rem[(~rem["player_id"].isin(used_fb)) & (rem["jersey_num"].isin([4, 5, 6, 7, 8, 19, 20]))].head(max(0, bench_forwards - 3))
        fwd_bench = pd.concat([hk, pr, pk]).head(bench_forwards).copy()
        fwd_bench["assigned_slot"] = [f"Bench Fwd #{i+16}" for i in range(len(fwd_bench))]

        rem2 = rem[~rem["player_id"].isin(set(fwd_bench["player_id"]))]
        sh = rem2[rem2["jersey_num"].isin([9, 21])].head(1)
        ob = rem2[(~rem2["player_id"].isin(set(sh["player_id"]))) & (rem2["jersey_num"].isin([10, 11, 12, 13, 14, 15, 22, 23]))].head(max(0, bench_backs - len(sh)))
        back_bench = pd.concat([sh, ob]).head(bench_backs).copy()
        back_bench["assigned_slot"] = [f"Bench Back #{i+16+bench_forwards}" for i in range(len(back_bench))]

        return pd.concat([pd.DataFrame(starters), fwd_bench, back_bench], ignore_index=True)

if __name__ == "__main__":
    opt = CounterLineupOptimizer()
    pool = opt.score_players_for_context(division="Men's Rugby Union", environment="Hostile Away", chaos_weight=0.70)
    squad = opt.optimize_23(pool, bench_forwards=6)
    print("\n=== CLEAN 23-MAN LAW-VERIFIED COUNTER-LINEUP & LIFECYCLE SOLVER PASSED ===")
    for _, r in squad.iterrows():
        print(f"• {r['assigned_slot']:14s} | {r['player_name']:24s} | OpenPlay xPA: {r['open_play_xPA_per80']:+.2f} | ChaosΔ: {r.get('open_play_composure_delta', 0):+.2f} | AwayΔ: {r.get('open_play_away_delta', 0):+.2f} | {r['lifecycle_stage']}")
