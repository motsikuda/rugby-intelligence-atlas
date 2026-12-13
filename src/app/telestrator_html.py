import json

def render_telestrator_html(match_payload: dict) -> str:
    data_json = json.dumps(match_payload)
    return f"""<!DOCTYPE html>
<html>
<head>
<style>
  body {{ margin: 0; background: #0b132b; color: #f8f9fa; font-family: 'Segoe UI', system-ui, sans-serif; }}
  .hud {{ display: flex; justify-content: space-between; align-items: center; background: #1c2541; padding: 10px 18px; border-bottom: 2px solid #06d6a0; }}
  .score {{ font-size: 20px; font-weight: 800; }}
  .badge {{ background: #06d6a0; color: #0b132b; padding: 3px 10px; border-radius: 12px; font-size: 12px; font-weight: 700; margin-left: 8px; }}
  .bar {{ display: flex; gap: 8px; padding: 8px 18px; background: #111b36; flex-wrap: wrap; }}
  button {{ background: #1f305e; color: #fff; border: 1px solid #3a506b; padding: 7px 12px; border-radius: 6px; font-weight: 600; cursor: pointer; }}
  button:hover {{ background: #06d6a0; color: #0b132b; }}
  .grid {{ display: grid; grid-template-columns: 2.15fr 1fr; gap: 12px; padding: 12px 18px; }}
  canvas {{ width: 100%; border-radius: 8px; border: 2px solid #3a506b; }}
  .feed {{ background: #1c2541; border-radius: 8px; padding: 12px; display: flex; flex-direction: column; gap: 8px; }}
  .card {{ background: #0b132b; padding: 8px 10px; border-left: 4px solid #06d6a0; font-size: 12.5px; }}
  .ticker {{ font-family: monospace; font-size: 11.5px; color: #a8dadc; height: 215px; overflow-y: auto; background: #070d1f; padding: 8px; }}
</style>
</head>
<body>
<div class="hud">
  <div class="score" id="sb">00:00 | LOADING...</div>
  <div><span class="badge" id="gb"></span><span class="badge" style="background:#ffd166" id="wb">Pack WCS: 100%</span></div>
</div>
<div class="bar">
  <button style="background:#06d6a0;color:#0b132b" onclick="playing=!playing">Pause / Play</button>
  <button onclick="callPlay('switch')">Call 10-12 Switch at Loophole</button>
  <button onclick="callPlay('kick5022')">Execute 50:22 Kick</button>
  <button onclick="callPlay('maul')">Driving Lineout Maul</button>
  <button style="background:#ef476f" onclick="deploySubs()">Unleash Bomb Squad (#16-#21)</button>
</div>
<div class="grid">
  <canvas id="c" width="880" height="500"></canvas>
  <div class="feed">
    <div class="card" style="border-left-color:#ef476f"><strong>AI LOOPHOLE TARGET:</strong><br><span id="lh"></span></div>
    <div class="card" style="border-left-color:#ffd166"><strong>REFEREE & LAW CALL:</strong><br><span id="rf"></span></div>
    <div class="card"><strong>LIVE MATCH TELEMETRY:</strong><div class="ticker" id="tk"></div></div>
  </div>
</div>
<script>
const D = {data_json};
document.getElementById("gb").innerText = "GNN Edge: " + (D.gnn_diff >= 0 ? "+" : "") + D.gnn_diff.toFixed(2) + " pts";
document.getElementById("lh").innerText = D.loophole.exploit_call;
document.getElementById("rf").innerText = D.ref_advice;

const c = document.getElementById("c"), ctx = c.getContext("2d");
let playing = true, sec = 0, usPts = 0, oppPts = 0, subs = false, playMode = "phase", pTimer = 0;
let ruckX = 36, ruckY = 35, phaseNum = 1, phaseTick = 0;
const ux0 = JSON.parse('[44,44,44,41,41,39,39,37,35,30,27,25,22,22,14]');
const uy0 = JSON.parse('[42,35,28,39,31,47,23,35,35,28,60,21,14,6,35]');
const ox0 = JSON.parse('[48,48,48,50,50,52,52,53,55,58,62,59,61,63,76]');
const oy0 = JSON.parse('[42,35,28,39,31,47,23,35,35,28,60,21,14,6,35]');

function log(m) {{ const el = document.getElementById("tk"); el.innerHTML = "<div>> " + m + "</div>" + el.innerHTML; }}
log("KICKOFF: " + D.us_name + " vs " + D.opp_name + " (" + D.env_mode + ")");
function callPlay(t) {{ playMode = t; pTimer = 150; log("COACHING CALL: " + t.toUpperCase() + " -> targeting #" + D.loophole.jersey_num + " " + D.loophole.player_name); }}
function deploySubs() {{ if (!subs) {{ subs = true; log("BOMB SQUAD ON: " + D.subs_names + " deployed!"); }} }}
function tx(m) {{ return 40 + (m / 100) * 800; }}
function ty(m) {{ return 25 + (m / 70) * 450; }}

function loop() {{
  if (playing) {{
    sec += 0.35;
    phaseTick++;
    if (sec >= 4800) {{ sec = 0; usPts = 0; oppPts = 0; subs = false; ruckX = 36; }}
  }}
  const min = Math.floor(sec / 60), sRem = String(Math.floor(sec % 60)).padStart(2, "0");
  const wcs = subs ? Math.max(74, 108 - Math.floor(min * 0.45)) : Math.max(44, 100 - Math.floor(min * 0.65));
  if (min >= 55 && !subs) deploySubs();

  // Multi-phase progression: every 120 frames (~2s), advance phase or score/turnover
  if (playing && phaseTick >= 120) {{
    phaseTick = 0;
    phaseNum++;
    const gain = (playMode === "switch" || playMode === "maul") ? 11.5 : (Math.random() < D.win_prob ? 7.5 : -4.5);
    ruckX = Math.max(22, Math.min(96, ruckX + gain));
    ruckY = Math.max(12, Math.min(58, ruckY + (Math.random() - 0.5) * 18));
    if (ruckX >= 94) {{
      usPts += 7;
      log(min + "' TRY SCORED (" + D.us_name + ") after " + phaseNum + " phases! Loophole broken.");
      ruckX = 34; ruckY = 35; phaseNum = 1;
    }} else if (phaseNum > 6 && Math.random() > D.win_prob) {{
      oppPts += 3;
      log(min + "' TURNOVER PENALTY (" + D.opp_name + "): Kick slotted from 38m.");
      ruckX = 32; ruckY = 35; phaseNum = 1;
    }}
  }}

  document.getElementById("sb").innerText = String(min).padStart(2,"0") + ":" + sRem + " | " + D.us_name.toUpperCase() + " " + usPts + " - " + oppPts + " " + D.opp_name.toUpperCase() + " (Phase " + phaseNum + ")";
  document.getElementById("wb").innerText = "Pack WCS: " + wcs + "%";

  ctx.fillStyle = "#1b6b28"; ctx.fillRect(0, 0, 880, 500);
  ctx.fillStyle = "rgba(255,255,255,0.04)";
  for (let i = 0; i < 10; i += 2) ctx.fillRect(40 + i * 80, 25, 80, 450);
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.strokeRect(40, 25, 800, 450);
  [22, 50, 78].forEach(x => {{ ctx.setLineDash([6,6]); ctx.beginPath(); ctx.moveTo(tx(x), 25); ctx.lineTo(tx(x), 475); ctx.stroke(); }});
  ctx.setLineDash([]);

  const shiftX = ruckX - 42;
  const subStep = (phaseTick / 120) * 6.5;
  if (pTimer > 0) pTimer--; else playMode = "phase";

  const oCur = [];
  for (let i = 0; i < 15; i++) {{
    const rush = i < 11 ? -subStep * 0.45 : 0;
    const ox = Math.min(98, ox0[i] + shiftX + rush);
    const oy = Math.max(4, Math.min(66, oy0[i] + (ruckY - 35) * 0.35));
    oCur.push([ox, oy]);
    ctx.fillStyle = "#ef476f"; ctx.beginPath(); ctx.arc(tx(ox), ty(oy), 8, 0, 6.28); ctx.fill();
    ctx.fillStyle = "#ffccd5"; ctx.font = "bold 10px sans-serif"; ctx.fillText("#" + (i+1) + " " + D.opp_starters[i], tx(ox) - 16, ty(oy) - 11);
  }}

  const li = D.loophole.jersey_idx, lx = tx(oCur[li][0]), ly = ty(oCur[li][1]);
  ctx.strokeStyle = "#06d6a0"; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(lx, ly, 16 + Math.sin(Date.now()*0.008)*5, 0, 6.28); ctx.stroke();

  const uCur = [], uNames = subs ? D.us_finishers : D.us_starters;
  for (let i = 0; i < 15; i++) {{
    let ux = Math.min(96, ux0[i] + shiftX + subStep * 0.6);
    let uy = Math.max(4, Math.min(66, uy0[i] + (ruckY - 35) * 0.35));
    if (playMode === "switch" && (i === 9 || i === 11)) {{ ux += 6; uy = oCur[li][1]; }}
    if (playMode === "maul" && i < 8) {{ ux = ruckX + subStep * 0.8; uy = 62; }}
    uCur.push([ux, uy]);
    ctx.fillStyle = (subs && i < 6) ? "#06d6a0" : "#ffd166";
    ctx.beginPath(); ctx.arc(tx(ux), ty(uy), 8, 0, 6.28); ctx.fill();
    ctx.fillStyle = "#fff3b0"; ctx.font = "bold 10px sans-serif"; ctx.fillText("#" + (i+1) + " " + uNames[i], tx(ux) - 16, ty(uy) + 18);
  }}

  ctx.strokeStyle = "rgba(6,214,160,0.85)"; ctx.lineWidth = 2.5; ctx.setLineDash([4,4]);
  ctx.beginPath(); ctx.moveTo(tx(uCur[9][0]), ty(uCur[9][1])); ctx.lineTo(lx, ly); ctx.stroke(); ctx.setLineDash([]);

  // Pass sequence: #9 -> #10 -> #12 -> #13 across the phase
  const passStage = Math.min(3, Math.floor((phaseTick / 120) * 4));
  const holderIdx = [8, 9, 11, 12][passStage];
  const bx = playMode === "kick5022" ? Math.min(92, uCur[9][0] + (1 - pTimer/150) * 48) : uCur[holderIdx][0] + 1.5;
  const by = playMode === "kick5022" ? 68 : uCur[holderIdx][1];
  ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.ellipse(tx(bx), ty(by), 6, 4, 0.3, 0, 6.28); ctx.fill();
  requestAnimationFrame(loop);
}}
loop();
</script>
</body>
</html>"""
