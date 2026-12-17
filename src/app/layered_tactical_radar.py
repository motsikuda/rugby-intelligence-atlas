import json
import os, time
from src.models.analytics.spatial_control_and_audit import compute_pitch_control_field
from src.models.analytics.opponent_archetype_engine import infer_opponent_archetype
import pandas as pd
import streamlit.components.v1 as components
from src.models.spatial_cv.team_kit_and_memory import get_team_kit, TacticalExperienceBank
from src.models.spatial_cv.set_piece_and_kicking_chess import SetPieceAndKickingEngine

def render_unified_tactical_stage(
    win_tracks: pd.DataFrame, win_events: pd.DataFrame,
    start_sec: float, t_us: str, t_opp: str,
    us_kit_override: str, opp_kit_override: str,
    loophole: dict, opp_lineout_pct: float, ref_jackal_sec: float, margin_gain: float,
    star_runner: str = "Top Strike Back", base_margin: float = 0.0
):
    us_kit, opp_kit = get_team_kit(t_us, us_kit_override), get_team_kit(t_opp, opp_kit_override)
    exp_df = TacticalExperienceBank().df.to_dict(orient="records")
    sp_eng = SetPieceAndKickingEngine()
    arch_info = infer_opponent_archetype(win_tracks, win_events, pd.Series({"dna_lineout_win_pct": opp_lineout_pct}), t_opp)

    frames_payload, last_valid_players = [], []
    base_t = float(win_tracks['clip_start_sec'].iloc[0]) if ('clip_start_sec' in win_tracks.columns and len(win_tracks) > 0) else float(start_sec)
    if len(win_tracks) > 0:
        for t_abs, grp in win_tracks.groupby("time_sec"):
            rel_t = round(max(0.0, float(t_abs) - base_t), 2)
            r0 = grp.iloc[0]
            bx, by, st_name = float(r0.get("ball_x_rts", r0.get("ball_x", 50.0))), float(r0.get("ball_y_rts", r0.get("ball_y", 35.0))), str(r0.get("state", "OPEN_PHASE_ATTACK"))
            def_plan = sp_eng.design_defensive_counter(st_name, bx, by, opp_lineout_pct)
            raw_p = [{"id": str(r.get("pos_label", r["track_id"])), "side": str(r["side"]), "x": float(r["x_m"]), "y": float(r["y_m"]), "spd": float(r["speed_mps"])} for _, r in grp.iterrows()]
            if st_name == "CLOSEUP_CUT" and last_valid_players: players = last_valid_players
            else:
                players = raw_p
                if len(raw_p) >= 6: last_valid_players = raw_p
            frames_payload.append({
                "t": rel_t, "clock": str(r0.get("clock", "00:00")), "state": st_name,
                "zone": str(r0.get("zone_tag", "MIDFIELD")), "poss": str(r0.get("possession", f"{t_us} Attacking")),
                "dir": int(r0.get("attack_dir", 1)), "bx": bx, "by": by,
                "tkl": int(r0.get("tackles", 0)), "lb": int(r0.get("linebreaks", 0)),
                "fat": float(r0.get("fatigue", 0.0)), "tp": int(r0.get("try_prob", 15)),
                "tch": str(r0.get("top_ch", "10-12 Seam")), "nlp_player": str(r0.get("nlp_player", "Unattributed")), "nlp_quote": str(r0.get("nlp_quote", "")), "law": str(r0.get("law_rule", "LAW 15 GAINLINE")), "conf": float(r0.get("calib_conf", 0.5)), "ev_st": str(r0.get("evidence_state", "INFERRED")), "ovl": int(r0.get("local_overload", 0)), "xgv": float(r0.get("xgv", 0.0)), "pc": compute_pitch_control_field([(0,p["side"],p["x"],p["y"],p.get("spd",2.0)) for p in players], bx, by), "atk_plan": sp_eng.design_set_piece_play(st_name, "Maul" if "MAUL" in st_name or "LINEOUT" in st_name else "Backline", opp_lineout_pct*100.0), "def_plan": def_plan, "players": players
            })
    frames_payload.sort(key=lambda d: d["t"])

    events_payload = []
    if len(win_events) > 0:
        for _, r in win_events.iterrows():
            rel_t = round(max(0.0, float(r["time_sec"]) - base_t), 2)
            events_payload.append({
                "t": rel_t, "clock": str(r["clock"]), "state": str(r.get("state", "OPEN_PHASE_ATTACK")),
                "dir": int(r.get("attack_dir", 1)), "gap": float(r["gap_m"]), "channel": str(r["channel"]),
                "bx": float(r.get("ball_x", 50.0)), "by": float(r.get("ball_y", 35.0)),
                "sit": str(r.get("situational", r.get("call", ""))),
                "fwd": str(r.get("fwd_action", "Forwards (1-8): Set 2-man latch")),
                "back": str(r.get("back_action", f"Backs (9-15): Route ball to {star_runner}"))
            })

    cache_bust = int(os.path.getmtime("static/active_clip.mp4")) if os.path.exists("static/active_clip.mp4") else int(time.time())
    vid_url = "http://127.0.0.1" + chr(58) + "8502/active_clip.mp4?v=" + str(cache_bust)
    return frames_payload, events_payload, us_kit, opp_kit, exp_df, vid_url
def render_unified_js(frames_payload, events_payload, us_kit, opp_kit, exp_df, t_us, t_opp, loophole, opp_lineout_pct, ref_jackal_sec, margin_gain, vid_url="", star_runner="Top Strike Back", base_margin=0.0):
    html = f"""
    <div style="font-family:'Segoe UI',system-ui,sans-serif; background:linear-gradient(145deg,#070d1d,#0b152c); color:#f8fafc; border-radius:14px; padding:16px; border:1px solid #1e293b; box-shadow:0 10px 30px rgba(0,0,0,0.45);">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:12px; border-bottom:1px solid #1e293b; padding-bottom:10px;">
        <div>
          <span style="font-weight:800; font-size:14.5px; color:#38bdf8; letter-spacing:0.4px;">STAGE 2: LIVE SYNCHRONIZED FILM & MULTI-LAYER 2D STADIUM ({t_us.upper()} vs {t_opp.upper()})</span>
          <div style="font-size:11.5px; color:#94a3b8; margin-top:2px;">Strike Runner: <b style="color:#10b981;">{star_runner}</b> | Loophole: <b style="color:#f87171;">#{loophole['jersey_num']} {loophole['player_name']}</b> | Opp Lineout: <b>{opp_lineout_pct*100:.1f}%</b> | Ref Jackal: <b>{ref_jackal_sec}s</b></div>
        </div>
        <div style="display:flex; gap:6px; flex-wrap:wrap;">
          <button id="tog-roles" style="background:#f59e0b; color:#070d1d; border:none; border-radius:6px; padding:5px 10px; font-weight:700; font-size:11px; cursor:pointer;">⚡ L2: Strike / Counter Vectors (ON)</button>
          <button id="tog-sp" style="background:#38bdf8; color:#070d1d; border:none; border-radius:6px; padding:5px 10px; font-weight:700; font-size:11px; cursor:pointer;">🏉 L3: Set-Piece & Ruck Zone (ON)</button>
          <button id="tog-vuln" style="background:#ef4444; color:#fff; border:none; border-radius:6px; padding:5px 10px; font-weight:700; font-size:11px; cursor:pointer;">🎯 L4: Offside & Gainline (ON)</button>
        </div>
      </div>
      <div style="display:grid; grid-template-columns: 1fr 1.18fr; gap:14px; align-items:start;">
        <div>
          <video id="master-vid" controls playsinline preload="auto" crossorigin="anonymous" style="width:100%; border-radius:8px; border:1px solid #334155; background:#000;">
            <source src="{vid_url}" type="video/mp4">
          </video>
          <div id="pill-bar" style="margin-top:8px; display:flex; gap:5px; flex-wrap:wrap; align-items:center;"><span style="font-size:11px; color:#94a3b8; font-weight:700;">Jump to Phase:</span></div>
          <div id="live-stats-strip" style="margin-top:8px; display:grid; grid-template-columns:repeat(4,1fr); gap:6px; background:#0f172a; padding:8px; border-radius:8px; border:1px solid #1e293b; text-align:center;">
            <div><div style="font-size:9.5px; color:#94a3b8; font-weight:700;">TACKLES</div><div id="st-tkl" style="font-size:15px; font-weight:800; color:#f8fafc;">0</div></div>
            <div><div style="font-size:9.5px; color:#94a3b8; font-weight:700;">LINEBREAKS</div><div id="st-lb" style="font-size:15px; font-weight:800; color:#10b981;">0</div></div>
            <div><div style="font-size:9.5px; color:#94a3b8; font-weight:700;">PACK FATIGUE</div><div id="st-fat" style="font-size:15px; font-weight:800; color:#fbbf24;">0%</div></div>
            <div><div style="font-size:9.5px; color:#94a3b8; font-weight:700;">LIVE TRY PROB</div><div id="st-tp" style="font-size:15px; font-weight:800; color:#38bdf8;">15%</div></div>
          </div>
        </div>
        <div id="pitch-wrap" style="width:100%;"><canvas id="stadium-canvas" style="width:100%; display:block; border-radius:8px; border:1px solid #334155; background:#14532d;"></canvas><canvas id="xgv-spark" style="width:100%; height:44px; margin-top:6px; display:block; border-radius:6px; border:1px solid #1e293b; background:#091122;"></canvas></div>
      </div>
      <div style="margin-top:12px; display:grid; grid-template-columns: 1fr 1.18fr; gap:12px;">
        <div id="box-sit" style="background:#0f172a; border-left:4px solid #38bdf8; padding:10px 12px; border-radius:6px;">
          <div style="font-size:10.5px; font-weight:800; color:#38bdf8; text-transform:uppercase;">1. Live Situational Understanding (Triangulated Field State)</div>
          <div id="txt-sit" style="font-size:12.5px; margin-top:4px; color:#f1f5f9;">Press Play on the match film to begin synchronized tracking...</div>
        </div>
        <div id="box-act" style="background:#0f172a; border-left:4px solid #10b981; padding:10px 12px; border-radius:6px;">
          <div id="txt-act" style="font-size:12.5px; margin-top:4px; color:#f1f5f9;">Attacking & Defensive Set-Piece Counter-Plans adapt live to possession.</div>
        </div>
      </div>
    </div>
    """
    js = f"""
    <script>
      const frames = {json.dumps(frames_payload, default=lambda o: o.tolist())}, events = {json.dumps(events_payload)}, expBank = {json.dumps(exp_df)};
      const usHex = {json.dumps(us_kit['hex'])}, oppHex = {json.dumps(opp_kit['hex'])}, tUs = {json.dumps(t_us)}, starRunner = {json.dumps(star_runner)};
      const baseMargin = {float(base_margin)}, marginGain = {float(margin_gain)}, refSec = {float(ref_jackal_sec)};
      const vid = document.getElementById("master-vid"), wrap = document.getElementById("pitch-wrap"), canvas = document.getElementById("stadium-canvas"), ctx = canvas.getContext("2d");
      const spk = document.getElementById("xgv-spark"), sctx = spk.getContext("2d");
      const txtSit = document.getElementById("txt-sit"), txtAct = document.getElementById("txt-act"), boxSit = document.getElementById("box-sit"), boxAct = document.getElementById("box-act");
      let showRoles = true, showSP = true, showVuln = true, lastBriefT = -10, lastExecT = -20, lastPoss = "", lastState = "", lastPlayer = "", cachedActHtml = "", cachedSitHtml = "";

      document.getElementById("tog-roles").onclick = (e) => {{ showRoles = !showRoles; e.target.style.background = showRoles ? "#f59e0b" : "#334155"; syncToVideo(); }};
      document.getElementById("tog-sp").onclick = (e) => {{ showSP = !showSP; e.target.style.background = showSP ? "#38bdf8" : "#334155"; syncToVideo(); }};
      document.getElementById("tog-vuln").onclick = (e) => {{ showVuln = !showVuln; e.target.style.background = showVuln ? "#ef4444" : "#334155"; syncToVideo(); }};

      const pillBar = document.getElementById("pill-bar");
      const stepEv = Math.max(1, Math.floor(events.length / 8)); events.filter((_, idxE) => idxE % stepEv === 0).slice(0, 8).forEach(ev => {{
        const b = document.createElement("button");
        b.innerText = `${{ev.clock}} [${{ev.state.replace(/_/g,' ')}}]`;
        b.style.cssText = "background:#1e293b; color:#fbbf24; border:1px solid #f59e0b; border-radius:10px; padding:2px 8px; font-size:10.5px; cursor:pointer;";
        b.onclick = () => {{ vid.currentTime = ev.t; vid.play(); }};
        pillBar.appendChild(b);
      }});

      function resizeCanvas() {{ const w = Math.max(320, wrap.clientWidth || 540); canvas.width = w; canvas.height = Math.round(w * 0.62); }}
      window.addEventListener("resize", () => {{ resizeCanvas(); syncToVideo(); }}); resizeCanvas();
      let lastWide = frames.find(f => f.state !== "CLOSEUP_CUT") || (frames[0] || {{players:[], bx:50, by:35, clock:"00:00", state:"OPEN_PHASE_ATTACK", poss:`${{tUs}} Attacking`, dir:1, zone:"MIDFIELD", tkl:0, lb:0, fat:0, tp:15, tch:"10-12 Seam", def_plan:{{formation:"2-Pillar Guard", fwd_cue:"Hold pillars", back_cue:"Fan wall"}}}});

      function drawStadium(fr, activeEv) {{
        const W = canvas.width, H = canvas.height, padX = Math.round(W*0.05), padY = Math.round(H*0.08), pw = W - padX*2, ph = H - padY*2;
        const toX = (m) => padX + (m/100)*pw, toY = (m) => padY + (m/70)*ph;
        ctx.clearRect(0, 0, W, H);
        for (let i = 0; i < 10; i++) {{ ctx.fillStyle = i%2===0 ? "#15803d" : "#166534"; ctx.fillRect(padX + i*(pw/10), padY, pw/10, ph); }}
        ctx.strokeStyle = "rgba(255,255,255,0.85)"; ctx.lineWidth = 1.5; ctx.strokeRect(padX, padY, pw, ph);
        [22, 50, 78].forEach(m => {{ ctx.beginPath(); ctx.moveTo(toX(m), padY); ctx.lineTo(toX(m), padY+ph); ctx.stroke(); }});
        ctx.setLineDash([4,4]); ctx.strokeStyle = "rgba(255,255,255,0.45)";
        [5, 15, 55, 65].forEach(m => {{ ctx.beginPath(); ctx.moveTo(padX, toY(m)); ctx.lineTo(padX+pw, toY(m)); ctx.stroke(); }}); ctx.setLineDash([]);
        if (!fr) return;
        const isCut = (fr.state === "CLOSEUP_CUT") && ((fr.players || []).length < 4); if (!isCut) lastWide = fr;
        const cur = lastWide, bx = toX(cur.bx), by = toY(cur.by), dir = cur.dir || 1;
        const weAttack = cur.poss.startsWith(tUs);

        if (showSP) {{
          ctx.fillStyle = weAttack ? "rgba(251, 191, 36, 0.22)" : "rgba(56, 189, 248, 0.22)";
          ctx.beginPath(); ctx.arc(bx, by, 18, 0, Math.PI*2); ctx.fill();
          ctx.strokeStyle = weAttack ? "#fbbf24" : "#38bdf8"; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.arc(bx, by, 18, 0, Math.PI*2); ctx.stroke();
          ctx.fillStyle = "#fde047"; ctx.font = "bold 9px sans-serif"; ctx.textAlign = "center";
          const defMap = {{"OPEN_PHASE_ATTACK":"13-MAN DRIFT WALL","RUCK_BREAKDOWN":"2-PILLAR RUCK GUARD","RED_ZONE_GOAL_LINE_STAND":"GOAL-LINE STAND","SCRUM_PLATFORM":"SCRUM BLITZ WALL","LINEOUT_CONTEST":"POD MIRROR + SWEEP"}}; const lblTxt = weAttack ? `ATK: ${{cur.state.replace(/_/g," ")}}` : `DEF: ${{defMap[cur.state] || "DEFENSIVE WALL"}}`; const ly = Math.max(padY + 16, by - 30); ctx.fillStyle = weAttack ? "rgba(6,78,59,0.92)" : "rgba(153,27,27,0.92)"; ctx.fillRect(bx-76, ly-11, 152, 15); ctx.fillStyle = weAttack ? "#6ee7b7" : "#fecaca"; ctx.fillText(lblTxt, bx, ly);
        }}
        if (showVuln) {{
          const defs = cur.players.filter(p => p.side === (weAttack ? "Opponent_XV" : "Our_XV"));
          if (defs.length >= 1) {{
            const defX = toX(defs.reduce((s, p) => s + p.x, 0) / defs.length);
            ctx.strokeStyle = "rgba(239, 68, 68, 0.85)"; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(defX, padY); ctx.lineTo(defX, padY + ph); ctx.stroke();
          }}
          ctx.strokeStyle = "rgba(16, 185, 129, 0.75)"; ctx.lineWidth = 1.8; ctx.setLineDash([5, 4]);
          ctx.beginPath(); ctx.moveTo(bx, padY); ctx.lineTo(bx, padY + ph); ctx.stroke(); ctx.setLineDash([]);
        }}
        if (showRoles) {{ const rawCy = (cur.pc && cur.pc.open_corridor_y) ? cur.pc.open_corridor_y : 35; const cyM = Math.max(8, Math.min(62, cur.by + Math.max(-18, Math.min(18, rawCy - cur.by)))); const cyPx = toY(cyM); const sx1 = Math.max(padX+12, Math.min(W-padX-12, bx + dir*pw*0.10)); const sx2 = Math.max(padX+16, Math.min(W-padX-16, bx + dir*pw*0.24)); ctx.strokeStyle = weAttack ? "#38bdf8" : "#ef4444"; ctx.lineWidth = 2.8; ctx.beginPath(); ctx.moveTo(bx, by); ctx.quadraticCurveTo(sx1, by, sx2, cyPx); ctx.stroke(); ctx.beginPath(); ctx.arc(sx2, cyPx, 8, 0, Math.PI*2); ctx.stroke(); ctx.beginPath(); ctx.arc(sx2, cyPx, 15, 0, Math.PI*2); ctx.stroke(); }} if (showRoles && activeEv && activeEv.gap >= 4.8) {{
          const targetY = activeEv.channel.includes("Right") ? toY(54) : (activeEv.channel.includes("Left") ? toY(16) : toY(35));
          const sx2 = Math.max(padX + 10, Math.min(W - padX - 10, bx + dir * pw * 0.16));
          ctx.strokeStyle = weAttack ? "#38bdf8" : "#f59e0b"; ctx.lineWidth = 2.8; ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(sx2, targetY); ctx.stroke();
        }}
        cur.players.forEach((p, idxP) => {{
          const px = toX(p.x) + ((idxP % 3) - 1) * 4, py = toY(p.y) + (((idxP >> 1) % 3) - 1) * 4;
          ctx.beginPath(); ctx.arc(px, py, p.side === "Referee" ? 5.5 : 7.5, 0, Math.PI*2);
          ctx.fillStyle = p.side === "Our_XV" ? usHex : (p.side === "Opponent_XV" ? oppHex : "#0f172a");
          ctx.fill(); ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.2; ctx.stroke();
          ctx.fillStyle = "#fff"; ctx.font = "bold 8px sans-serif"; ctx.textAlign = "center"; ctx.fillText(p.id, px, py + 2.8);
        }});
        if ((cur.conf||0.5) < 0.5) {{ ctx.save(); ctx.setLineDash([3,3]); ctx.strokeStyle="#fbbf24"; ctx.lineWidth=1.5; ctx.beginPath(); ctx.arc(bx, by, 26, 0, Math.PI*2); ctx.stroke(); ctx.restore(); }} ctx.beginPath(); ctx.arc(bx, by, 6, 0, Math.PI*2); ctx.fillStyle = "#fde047"; ctx.fill(); ctx.strokeStyle = "#000"; ctx.lineWidth = 1.8; ctx.stroke();
        ctx.fillStyle = "rgba(7,13,29,0.88)"; ctx.fillRect(padX, 2, pw, padY - 4);
        ctx.fillStyle = isCut ? "#fbbf24" : "#10b981"; ctx.font = "bold 10.5px sans-serif"; ctx.textAlign = "left";
        ctx.fillText(isCut ? `CLOCK ${{fr.clock}} | CLOSE-UP CUT (HOLDING SHAPE)` : `CLOCK ${{fr.clock}} | ${{cur.poss.toUpperCase().replace("DEFENDING","DEF").replace("GOAL-LINE DEFENSE","GOAL DEF")}} [${{cur.state}} | ${{cur.zone}}]`, padX + 6, padY - 7);
        document.getElementById("st-tkl").innerText = cur.tkl || 0; document.getElementById("st-lb").innerText = cur.lb || 0;
        document.getElementById("st-fat").innerText = (cur.fat || 0) + "%"; document.getElementById("st-tp").innerText = (cur.tp || 15) + "%"; spk.width = Math.max(320, wrap.clientWidth) || 480; spk.height = 44; sctx.clearRect(0,0,spk.width,44); if (frames.length > 1) {{ const maxT = Math.max(1, frames[frames.length-1].t); sctx.strokeStyle="#38bdf8"; sctx.lineWidth=1.8; sctx.beginPath(); frames.forEach((f,i)=>{{ const sx=(f.t/maxT)*spk.width; const smX=((f.xgv||0)+(frames[Math.max(0,i-1)].xgv||0)+(frames[Math.min(frames.length-1,i+1)].xgv||0))/3; const sy=40 - Math.min(24, Math.max(0, (smX+1)*7.5)); i===0?sctx.moveTo(sx,sy):sctx.lineTo(sx,sy); }}); sctx.stroke(); const px=((fr.t||0)/maxT)*spk.width; sctx.strokeStyle="#fbbf24"; sctx.lineWidth=2; sctx.beginPath(); sctx.moveTo(px,2); sctx.lineTo(px,42); sctx.stroke(); sctx.fillStyle="#94a3b8"; sctx.font="bold 9px sans-serif"; sctx.fillText("LIVE xGV MOMENTUM TIMELINE (SYNCED PLAYHEAD)", 8, 11); }}
      }}

      function syncToVideo() {{
        const curT = vid.currentTime || 0;
        let closest = frames[0] || null, minDiff = 999;
        for (let i = 0; i < frames.length; i++) {{ const d = Math.abs(frames[i].t - curT); if (d < minDiff) {{ minDiff = d; closest = frames[i]; }} }}
        const activeEv = events.find(e => Math.abs(e.t - curT) <= 2.4);
        drawStadium(closest, activeEv);
        const cur = lastWide, weAttack = cur.poss.startsWith(tUs);
        const liveMargin = (baseMargin + (activeEv ? marginGain : marginGain * 0.4)).toFixed(1);
        const winPct = Math.round(100 / (1 + Math.exp(-parseFloat(liveMargin) / 8.5)));
        boxSit.style.borderLeftColor = weAttack ? "#10b981" : "#f59e0b";
        const hasNlpP = (cur.nlp_player && cur.nlp_player !== "Unattributed" && cur.nlp_player !== starRunner);
        const pTag = hasNlpP ? ` | <b>Player: ${{cur.nlp_player}}</b>` : "";
        const qHtml = cur.nlp_quote ? `<br><span style="color:#38bdf8;font-size:11px;">🎙️ Voice Cue: "${{cur.nlp_quote}}"</span>` : "";
        if (Math.abs(curT - lastExecT) >= 3.0 || cur.poss !== lastPoss || cur.state !== lastState || !cachedSitHtml) {{
          lastExecT = curT;
          const phTitle = cur.state.replace(/_/g, " ");
          cachedSitHtml = `<strong>[LIVE SENSOR FUSION | ${{cur.clock}}] ${{cur.poss}}</strong> — <span style="color:#38bdf8;font-weight:700;">${{phTitle}}</span><br><span style="color:#94a3b8;font-size:11px;">Zone: <b>${{cur.zone}}</b> | Control: <b>${{(cur.pc && cur.pc.our_control_pct) ?? 50}}%</b> | Overload: <b>${{cur.ovl ?? 0}}</b> | xGV: <b>${{cur.xgv ?? 0}}</b>${{pTag}}</span>${{qHtml}}`;
        }}
        txtSit.innerHTML = cachedSitHtml;
        if (Math.abs(curT - lastBriefT) >= 2.5 || cur.poss !== lastPoss || cur.state !== lastState || cur.nlp_player !== lastPlayer || !cachedActHtml) {{
          lastBriefT = curT; lastPoss = cur.poss; lastState = cur.state; lastPlayer = cur.nlp_player || "";
          const zTag = cur.bx < 25 ? "Own_22m" : (cur.bx > 72 ? "Red_Zone" : "Midfield");
          const spProb = (cur.atk_plan && cur.atk_plan.strike_try_prob_pct) ? cur.atk_plan.strike_try_prob_pct : 25;
  """ + """
        const prevF = frames[Math.max(0, frames.indexOf(cur) - 6)] || cur;
        const dXgv = ((cur.xgv || 0) - (prevF.xgv || 0));
        const momArc = dXgv > 0.12 ? `accelerating (+${dXgv.toFixed(2)} xGV surge over last phase)` : (dXgv < -0.12 ? `stalling (${dXgv.toFixed(2)} xGV drop under pressure)` : `holding steady (${(cur.xgv||0).toFixed(2)} xGV)`);
        const ctrlPct = (cur.pc && cur.pc.our_control_pct) ? cur.pc.our_control_pct : 50;
        const spatialStory = (cur.ovl >= 2) ? `Numerical +${cur.ovl} overload on open side — attack outer channel before drift arrives.` : (ctrlPct >= 56 ? `Commanding ${ctrlPct}% pitch control supports multi-phase tempo.` : `Contested territory (${ctrlPct}% control) demands <1.5s ruck speed or kick exit.`);
        const voiceStory = cur.nlp_quote ? ` Commentary confirms: "${cur.nlp_quote}".` : ` Spatial and law telemetry locked on ${cur.zone.toLowerCase()} contest.`;
        if (cur.state === "LINEOUT_CONTEST") {
          boxAct.style.borderLeftColor = "#38bdf8";
          const loAct = weAttack ? "Vary throw away from primary pod and launch bound maul or #10-#12 flat strike." : `Mirror front jumper while #7/#9 stay detached to sack maul legally under ${cur.law}.`;
          cachedActHtml = `<span style="color:#38bdf8;font-weight:700;">STRATEGIC SYNTHESIS [LINEOUT SET-PIECE]:</span> Momentum is ${momArc}. ${loAct}${voiceStory}`;
        } else if (cur.state === "SCRUM_PLATFORM") {
          boxAct.style.borderLeftColor = "#f59e0b";
          const scAct = weAttack ? "Use #8 base control to fix openside flanker, then release 9-14 blindside overload." : `Maintain square front-row bind and send #7/#9 drift press onto #10 (${cur.law}).`;
          cachedActHtml = `<span style="color:#fbbf24;font-weight:700;">STRATEGIC SYNTHESIS [SCRUM ENGAGEMENT]:</span> ${spatialStory} ${scAct}${voiceStory}`;
        } else if (weAttack) {
          const cands = expBank.filter(x => x.state === cur.state && x.zone === zTag); const pool = cands.length ? cands : expBank.filter(x => x.state === cur.state); const learned = (pool.length ? pool : expBank).slice().sort((a,b) => (b.success_rate||0) - (a.success_rate||0))[0] || {tactic:"Flat 10-12 Switch", avg_gain_m:8.5, success_rate:0.68};
          boxAct.style.borderLeftColor = "#10b981";
          const rawCy = (cur.pc && cur.pc.open_corridor_y) ? cur.pc.open_corridor_y : 35; const cyM = Math.max(8, Math.min(62, cur.by + Math.max(-18, Math.min(18, rawCy - cur.by)))); const lane = cyM < 23 ? "left 5m-15m touchline" : (cyM > 47 ? "right 5m-15m touchline" : cur.tch);
          const fatNarrative = (cur.fat > 35) ? `Cumulative fatigue at ${cur.fat}% (${cur.tkl||0} tackles absorbed) — shift to tight 1-out pods and execute 50:22 kick into ${lane}.` : `Pack conditioning sharp (${cur.fat}% fatigue, ${cur.lb||0} breaks) and momentum ${momArc} — deploy <b>${learned.tactic}</b> (${(learned.success_rate*100).toFixed(0)}% UCB1) into <b>${lane}</b> (${cur.law}).`;
          cachedActHtml = `<span style="color:#10b981;font-weight:700;">STRATEGIC SYNTHESIS [${zTag.toUpperCase()} | TRY PROB ${spProb}%]:</span> ${fatNarrative} ${spatialStory}${voiceStory}`;
        } else {
          const dp = cur.def_plan || {formation:"2-Pillar Guard", fwd_cue:"Hold A/B pillars", back_cue:"Fan 13-man umbrella wall"};
          boxAct.style.borderLeftColor = "#ef4444";
          cachedActHtml = `<span style="color:#fca5a5;font-weight:700;">DEFENSIVE SYNTHESIS [${dp.formation.toUpperCase()}]:</span> Opposition momentum is ${momArc} inside ${cur.zone.toLowerCase()}. ${dp.fwd_cue}, while backs ${dp.back_cue.toLowerCase()} under ${cur.law}.${voiceStory}`;
        }
        }
""" + f"""        txtAct.innerHTML = cachedActHtml;
        if (!vid.paused && !vid.ended) requestAnimationFrame(syncToVideo);
      }}
      vid.addEventListener("play", () => requestAnimationFrame(syncToVideo));
      vid.addEventListener("seeked", syncToVideo);
      vid.addEventListener("timeupdate", syncToVideo);
      syncToVideo();
    </script>
    """
    components.html(html + js, height=740)
