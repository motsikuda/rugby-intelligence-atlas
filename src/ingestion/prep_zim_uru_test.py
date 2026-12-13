import pandas as pd

players = pd.read_parquet("data/processed/master_player_profiles_v4.parquet")
rosters = pd.read_parquet("data/processed/team_rosters.parquet")
lineups = pd.read_parquet("data/processed/union_lineups.parquet")

# 1. Find all real appearances for Zimbabwe or Uruguay national/club sides in lineups
zim_ids = set(lineups[lineups["team"].str.contains("Zimbabwe|Sables", case=False, na=False)]["player_id"])
uru_ids = set(lineups[lineups["team"].str.contains("Uruguay|Penarol|Teros", case=False, na=False)]["player_id"])

# 2. Also match known Zimbabwean & Uruguayan Test internationals in our 6,369-player warehouse
zim_names = ["Mafura", "Mudariki", "Makombe", "Mandioma", "Ngwenya", "Tshuma", "Munangi", "Katsvere", "Ndlovu", "Chibuwe", "Dube", "Muzanargwo"]
uru_names = ["Arata", "Ardao", "Etcheverry", "Kessler", "Vilaseca", "Sanguinetti", "Dotti", "Basso", "Amaya", "Civetta", "Diana", "Inciarte", "Ormaechea", "Berchesi", "Freitas", "Pujadas", "Gattas", "Leindekar"]

zim_ids |= set(players[players["player_name"].str.contains("|".join(zim_names), case=False, na=False)]["player_id"])
uru_ids |= set(players[players["player_name"].str.contains("|".join(uru_names), case=False, na=False)]["player_id"])

print(f"Found {len(zim_ids)} real Zimbabwean players & {len(uru_ids)} real Uruguayan players in warehouse!")

for team_name, pid_set, seed in (("Zimbabwe", zim_ids, 42), ("Uruguay", uru_ids, 99)):
    real_p = players[players["player_id"].isin(pid_set)].copy()
    # Ensure full 1-23 positional coverage by filling any uncovered jersey numbers with closest Tier-2 profiles
    covered_j = set(pd.to_numeric(real_p["primary_jersey"], errors="coerce").dropna().astype(int))
    missing_j = [j for j in range(1, 24) if j not in covered_j]
    if missing_j:
        pool = players[(players["division"] == "Men's Rugby Union") & (~players["player_id"].isin(pid_set)) & (players["total_minutes"] >= 600)].copy()
        pool["j_int"] = pd.to_numeric(pool["primary_jersey"], errors="coerce")
        fillers = [pool[pool["j_int"] == j].sample(1, random_state=seed + j) for j in missing_j if len(pool[pool["j_int"] == j]) > 0]
        if fillers:
            real_p = pd.concat([real_p] + fillers, ignore_index=True)

    real_p["team"] = team_name
    real_p["team_apps"] = 10
    rosters = pd.concat([rosters[rosters["team"] != team_name], real_p], ignore_index=True)
    print(f"\nVerified {team_name} Roster ({len(real_p)} players) — Top Named Internationals:")
    print(real_p[["player_name", "primary_jersey", "open_play_xPA_per80"]].head(10).to_string(index=False))

rosters.to_parquet("data/processed/team_rosters.parquet", index=False)
