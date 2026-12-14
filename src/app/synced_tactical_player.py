import json, os
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

def render_synced_video_and_pitch(
    video_path: str, win_tracks: pd.DataFrame, win_events: pd.DataFrame,
    start_sec: float, t_us: str, t_opp: str, loophole: dict, margin_gain: float
):
    if not os.path.exists(video_path):
        return

    frames_payload = []
    if len(win_tracks) > 0:
        for t_abs, grp in win_tracks.groupby("time_sec"):
            rel_t = round(max(0.0, float(t_abs) - float(start_sec)), 2)
            players = [{"id": int(r["track_id"]), "side": str(r["side"]), "x": float(r["x_m"]), "y": float(r["y_m"]), "spd": float(r["speed_mps"])} for _, r in grp.iterrows()]
            frames_payload.append({"t": rel_t, "clock": str(grp.iloc[0].get("clock", "00:00")), "players": players})
    frames_payload.sort(key=lambda d: d["t"])

    events_payload = []
    if len(win_events) > 0:
        for _, r in win_events.iterrows():
            rel_t = round(max(0.0, float(r["time_sec"]) - float(start_sec)), 2)
            events_payload.append({"t": rel_t, "clock": str(r["clock"]), "gap": float(r["gap_m"]), "channel": str(r["channel"]), "call": str(r["call"])})

    c_vid, c_rad = st.columns((1.05, 1.0))
    with c_vid:
        st.markdown(f"**BROADCAST FILM ({t_us.upper()} v {t_opp.upper()})**")
        st.video(video_path)

    with c_rad:
        html_code = f"""
        <div style="font-family: 'Segoe UI', system-ui, sans-serif; background:#0b132b; color:#f8fafc; border-radius:10px; padding:12px; border:1px solid #1e293b;">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <span style="font-weight:700; font-size:13px; color:#38bdf8;">2D SPATIAL RADAR & SEAM CONSOLE</span>
            <button id="play-radar" style="background:#10b981; color:#0b132b; border:none; border-radius:6px; padding:4px 12px; font-weight:700; cursor:pointer;">▶ Play Radar</button>
          </div>
          <canvas id="pitch-canvas" width="520" height="310" style="width:100%; border-radius:8px; border:1px solid #334155; background:#14532d;"></canvas>
          <div id="event-pills" style="margin-top:6px; display:flex; gap:4px; flex-wrap:wrap;"></div>
          <div id="live-ai-box" style="margin-top:8px; background:#111827; border-left:4px solid #10b981; padding:8px 10px; border-radius:6px; min-height:58px;">
            <div style="font-size:10px; text-transform:uppercase; color:#38bdf8; font-weight:700;">Real-Time AI Tactical Feed</div>
            <div id="live-ai-text" style="font-size:12.5px; margin-top:3px; color:#e2e8f0;">Click ▶ Play Radar or select a seam timestamp pill below to inspect lateral spacing...</div>
          </div>
        </div>
        <script>
          const frames = {json.dumps(frames_payload)};
          const events = {json.dumps(events_payload)};
          const loopholeName = {json.dumps(f"#{loophole['jersey_num']} {loophole['player_name']}")};
          const marginGain = {json.dumps(f"{margin_gain:+.1f} pts")};
          const canvas = document.getElementById("pitch-canvas"), ctx = canvas.getContext("2d");
          const aiBox = document.getElementById("live-ai-box"), aiText = document.getElementById("live-ai-text"), pillsEl = document.getElementById("event-pills");
          let idx = 0, playing = false, timer = null;

          events.slice(0, 10).forEach(ev => {{
            const btn = document.createElement("button");
            btn.innerText = `${{ev.clock}} (${{ev.gap}}m)`;
            btn.style.cssText = "background:#1e293b; color:#fbbf24; border:1px solid #f59e0b; border-radius:10px; padding:2px 7px; font-size:11px; cursor:pointer;";
            btn.onclick = () => {{
              const found = frames.findIndex(f => Math.abs(f.t - ev.t) <= 0.5);
              if (found >= 0) {{ idx = found; renderIdx(idx); }}
            }};
            pillsEl.appendChild(btn);
          }});

          function renderIdx(i) {{
            const W = canvas.width, H = canvas.height;
            ctx.clearRect(0, 0, W, H);
            for (let k = 0; k < 10; k++) {{ ctx.fillStyle = k % 2 === 0 ? "#15803d" : "#166534"; ctx.fillRect(k * (W / 10), 0, W / 10, H); }}
            ctx.strokeStyle = "rgba(255,255,255,0.65)"; ctx.lineWidth = 1.5; ctx.strokeRect(16, 12, W - 32, H - 24);
            [0.22, 0.5, 0.78].forEach(f => {{ const lx = 16 + f * (W - 32); ctx.beginPath(); ctx.moveTo(lx, 12); ctx.lineTo(lx, H - 12); ctx.stroke(); }});
            if (!frames.length) return;
            const fr = frames[i % frames.length];
            const activeEv = events.find(e => Math.abs(e.t - fr.t) <= 1.8);
            if (activeEv) {{
              ctx.fillStyle = "rgba(239, 68, 68, 0.28)"; ctx.fillRect(W * 0.45, H * 0.25, W * 0.25, H * 0.50);
              aiBox.style.borderLeftColor = "#ef4444";
              aiText.innerHTML = `<strong style="color:#fca5a5;">${{activeEv.call}}</strong><br><span style="color:#94a3b8; font-size:11.5px;">Target ${{loopholeName}} → Swing: <strong>${{marginGain}}</strong></span>`;
            }} else {{
              aiBox.style.borderLeftColor = "#10b981";
              aiText.innerHTML = `<strong>Clock ${{fr.clock}} (${{fr.players.length}} tracked):</strong> Monitoring lateral spacing (&ge; 4.8m)...`;
            }}
            const defs = fr.players.filter(p => p.side === "Defense_Line").sort((a,b) => a.y - b.y);
            if (defs.length >= 2) {{
              ctx.strokeStyle = "rgba(244, 63, 94, 0.75)"; ctx.lineWidth = 2; ctx.beginPath();
              defs.forEach((p, k) => {{ const px = 16 + (p.x/100)*(W-32), py = 12 + (p.y/70)*(H-24); if (k===0) ctx.moveTo(px,py); else ctx.lineTo(px,py); }});
              ctx.stroke();
            }}
            fr.players.forEach(p => {{
              const px = 16 + (p.x/100)*(W-32), py = 12 + (p.y/70)*(H-24);
              ctx.beginPath(); ctx.arc(px, py, 7.5, 0, Math.PI*2); ctx.fillStyle = p.side === "Defense_Line" ? "#f43f5e" : "#10b981"; ctx.fill();
              ctx.fillStyle = "#fff"; ctx.font = "bold 9px sans-serif"; ctx.textAlign = "center"; ctx.fillText(p.id, px, py + 3);
            }});
          }}

          document.getElementById("play-radar").onclick = (e) => {{
            playing = !playing;
            e.target.innerText = playing ? "⏸ Pause Radar" : "▶ Play Radar";
            if (playing) {{ timer = setInterval(() => {{ idx = (idx + 1) % Math.max(1, frames.length); renderIdx(idx); }}, 250); }}
            else clearInterval(timer);
          }};
          renderIdx(0);
        </script>
        """
        components.html(html_code, height=455)
