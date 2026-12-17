import os, re, json, subprocess, difflib, urllib.request, urllib.parse, imageio_ffmpeg
import numpy as np, pandas as pd
from faster_whisper import WhisperModel
from src.models.wargaming_marl.live_match_theatre import LiveMatchTheatreEngine

CONSISTENCY_PATH = "data/processed/player_consistency_ledger.parquet"
ACTION_RULES = [("TRY_SCORED",["\btry\b","\btries\b","dotted down","over the line"]),("SANCTION_CARD",["penalty","yellow card","red card","high tackle","not releasing","offside"]),("HANDLING_ERROR",["knock-on","knock on","forward pass","dropped","spilled"]),("RUCK_TURNOVER",["turnover","jackal","steal","ruck","breakdown"]),("LINEOUT_EVENT",["lineout","line-out","throw in","maul"]),("SCRUM_EVENT",["scrum","front row","scrum feed"]),("KICK_50_22",["50:22","50 22"]),("TERRITORIAL_KICK",["box kick","up and under","garryowen","kicks","kick"]),("CARRY_BREAK",["linebreak","line break","beats","steps","carry","offload","bursts"])]

def default_roster_lines(team: str) -> list:
    df = LiveMatchTheatreEngine().build_team_23(team, "Standard Home", 6)
    return [f"{int(r['jersey_num'])}. {r['player_name']}" for _, r in df.iterrows()]

def fetch_online_matchday_rosters(our_team: str, opp_team: str, fixture_label: str = "") -> dict:
    out = {"our_lines": default_roster_lines(our_team), "opp_lines": default_roster_lines(opp_team), "source": "LOCAL_SQUAD_REGISTRY"}
    try:
        q = urllib.parse.quote(f"{our_team} vs {opp_team} {fixture_label} rugby lineup 15 23")
        req = urllib.request.Request(f"https://duckduckgo.com{q}", headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=6).read().decode("utf-8", errors="ignore")
        txt = re.sub(r"<[^>]+>", " ", html)
        nums = re.findall(r"\b(1[0-5]|[1-9])\s+([A-Z][a-z]+\s+[A-Z][a-zA-Z'-]+)", txt)
        if len(nums) >= 15:
            seen, parsed = set(), []
            for n_s, nm in nums:
                if n_s not in seen and len(nm) < 28:
                    seen.add(n_s); parsed.append(f"{n_s}. {nm.strip()}")
            if len(parsed) >= 12:
                out["our_lines"] = parsed[:23]; out["source"] = "WEB_MATCH_SHEET_SNIPPET"
    except Exception:
        pass
    return out

def parse_roster_text(raw_txt: str, fallback_team: str) -> list:
    rows = []
    for i, ln in enumerate([x.strip() for x in raw_txt.splitlines() if x.strip()][:23], start=1):
        m = re.match(r"^#?(\d{1,2})[\.:\)\-\s]+(.+)$", ln)
        num = int(m.group(1)) if m else i
        nm = m.group(2).strip() if m else ln
        rows.append({"jersey_num": num, "player_name": nm})
    if len(rows) < 15:
        fb = LiveMatchTheatreEngine().build_team_23(fallback_team, "Standard Home", 6)
        have = {r['jersey_num'] for r in rows}
        for _, r in fb.iterrows():
            jn = int(r['jersey_num'])
            if jn not in have: rows.append({"jersey_num": jn, "player_name": str(r['player_name'])})
    return sorted(rows, key=lambda x: x["jersey_num"])[:23]

def _match_player(text: str, roster_map: dict) -> tuple:
    words = re.findall(r"[A-Za-z'-]{3,}", text)
    surnames = list(roster_map.keys())
    for w in words:
        wl = w.lower()
        if wl in roster_map: return roster_map[wl]
        hit = difflib.get_close_matches(wl, surnames, n=1, cutoff=0.76)
        if hit: return roster_map[hit[0]]
    return None, 0, "Unattributed"

def transcribe_and_triangulate_match(video_path: str, bdir: str, mid: str, our_team: str, opp_team: str, our_roster: list, opp_roster: list, model_size: str = "base.en", progress_cb=None) -> dict:
    os.makedirs(bdir, exist_ok=True)
    wav_p = os.path.join(bdir, "audio_16k.wav")
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ff, "-y", "-i", video_path, "-vn", "-ac", "1", "-ar", "16000", wav_p], check=False)
    roster_map, all_names = {}, []
    for team_lbl, r_list in [(our_team, our_roster), (opp_team, opp_roster)]:
        for r in r_list:
            nm = str(r['player_name']).strip()
            all_names.append(nm)
            sur = nm.split()[-1].lower()
            roster_map[sur] = (team_lbl, int(r['jersey_num']), nm)
    prompt = "Rugby test match " + our_team + " vs " + opp_team + ". Players: " + ", ".join(all_names) + ". Terms: scrum, lineout, driving maul, ruck breakdown, jackal, 50:22 kick, knock-on, penalty, yellow card, red card, try."
    if progress_cb: progress_cb(0.62, "[NLP] Transcribing commentary with " + str(len(all_names)) + "-player roster bias...")
    wm = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, _ = wm.transcribe(wav_p, beam_size=1, vad_filter=True, initial_prompt=prompt)
    ledger = []
    for s in segs:
        txt = s.text.strip()
        if not txt: continue
        tl = txt.lower()
        act = "OPEN_COMMENTARY"
        for a_lbl, kws in ACTION_RULES:
            if any((re.search(k, tl) if k.startswith(chr(92)) else (k in tl)) for k in kws): act = a_lbl; break
        tm, jn, pn = _match_player(txt, roster_map)
        if act != "OPEN_COMMENTARY" or pn != "Unattributed":
            ledger.append({"match_id": mid, "time_sec": round(0.5*(s.start+s.end), 2), "start_sec": round(s.start, 2), "end_sec": round(s.end, 2), "team": tm or "Unknown", "jersey_num": jn, "player_name": pn, "action_type": act, "raw_text": txt[:180]})
    cols_l = ["match_id","time_sec","start_sec","end_sec","team","jersey_num","player_name","action_type","raw_text"]
    ldf = pd.DataFrame(ledger) if ledger else pd.DataFrame(columns=cols_l)
    ldf.to_parquet(os.path.join(bdir, "match_ledger.parquet"), index=False)
    p_rows = []
    for (tm, jn, pn), grp in ldf[ldf["player_name"] != "Unattributed"].groupby(["team","jersey_num","player_name"]):
        acts = grp["action_type"].tolist()
        p_rows.append({"match_id": mid, "team": tm, "jersey_num": int(jn), "player_name": pn, "mentions": len(grp), "carries_breaks": acts.count("CARRY_BREAK"), "set_piece_involvements": acts.count("LINEOUT_EVENT")+acts.count("SCRUM_EVENT"), "turnovers_rucks": acts.count("RUCK_TURNOVER"), "kicks_50_22": acts.count("KICK_50_22"), "errors_sanctions": acts.count("HANDLING_ERROR")+acts.count("SANCTION_CARD"), "tries": acts.count("TRY_SCORED")})
    cols_p = ["match_id","team","jersey_num","player_name","mentions","carries_breaks","set_piece_involvements","turnovers_rucks","kicks_50_22","errors_sanctions","tries"]
    pdf = pd.DataFrame(p_rows) if p_rows else pd.DataFrame(columns=cols_p)
    pdf.to_parquet(os.path.join(bdir, "player_stats.parquet"), index=False)
    if len(pdf) > 0:
        os.makedirs("data/processed", exist_ok=True)
        prev_c = pd.read_parquet(CONSISTENCY_PATH) if os.path.exists(CONSISTENCY_PATH) else pd.DataFrame()
        comb = pd.concat([prev_c[prev_c["match_id"] != mid] if len(prev_c) else pd.DataFrame(), pdf], ignore_index=True)
        comb.to_parquet(CONSISTENCY_PATH, index=False)
    if os.path.exists(wav_p): os.remove(wav_p)
    return {"ledger_events": len(ldf), "attributed_players": len(pdf)}
