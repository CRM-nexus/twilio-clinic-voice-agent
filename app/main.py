"""FastAPI Twilio ConversationRelay Voice AI Hotline + Live Judge Dashboard."""

from __future__ import annotations

import asyncio
import html
import os
from contextlib import suppress

from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from app.clinic_db import ClinicDB
from app.voice_agent import generate_voice_reply

load_dotenv()

app = FastAPI(title="Twilio Voice AI Clinic Hotline", version="0.1.0")


def get_db() -> ClinicDB:
    return ClinicDB(os.getenv("DB_PATH", "./clinic_hotline.db"))


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "clinic": os.getenv("CLINIC_NAME", "Smile Dental Clinic")}


@app.api_route("/twiml", methods=["GET", "POST"])
async def twiml_webhook(request: Request) -> Response:
    """Twilio Voice webhook returning <Connect><ConversationRelay> TwiML."""
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or "localhost:8000"
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    ws_scheme = "wss" if proto == "https" or "modal.run" in host else "ws"
    ws_url = f"{ws_scheme}://{host}/ws/conversation"

    clinic = html.escape(os.getenv("CLINIC_NAME", "Smile Dental Clinic"))
    greeting = html.escape(
        f"Hello! Thanks for calling {clinic}. I'm your AI receptionist. "
        "I can check open times, book or cancel an appointment, or alert our on-call dentist for emergencies. "
        "How can I help you today?"
    )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <ConversationRelay
      url="{ws_url}"
      welcomeGreeting="{greeting}"
      interruptible="true"
      ttsProvider="Google"
      voice="en-US-Journey-F"
      transcriptionProvider="Deepgram"
      speechModel="nova-2-general"
    />
  </Connect>
</Response>"""
    return Response(content=xml, media_type="application/xml")


@app.websocket("/ws/conversation")
async def conversation_ws(ws: WebSocket) -> None:
    """Twilio ConversationRelay full-duplex WebSocket endpoint."""
    await ws.accept()
    db = get_db()
    call_sid = "unknown"
    caller_phone = ""
    history: list[dict] = []
    inflight_task: asyncio.Task | None = None

    async def _handle_prompt(voice_prompt: str) -> None:
        db.log_event(call_sid, caller_phone, "caller_speech", {"text": voice_prompt})
        reply = await generate_voice_reply(db, call_sid, caller_phone, history, voice_prompt)
        db.log_event(call_sid, caller_phone, "agent_speech", {"text": reply})
        await ws.send_json({"type": "text", "token": reply, "last": True})

    try:
        while True:
            data = await ws.receive_json()
            msg_type = data.get("type", "")

            if msg_type == "setup":
                call_sid = data.get("callSid") or data.get("sessionId") or "call_local"
                caller_phone = data.get("from") or ""
                db.log_event(
                    call_sid,
                    caller_phone,
                    "call_started",
                    {"to": data.get("to", ""), "direction": data.get("direction", "inbound")},
                )

            elif msg_type == "prompt":
                voice_prompt = (data.get("voicePrompt") or "").strip()
                if not voice_prompt:
                    continue
                if inflight_task and not inflight_task.done():
                    inflight_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await inflight_task
                inflight_task = asyncio.create_task(_handle_prompt(voice_prompt))

            elif msg_type == "interrupt":
                # True barge-in handling: cancel pending response and trim last assistant turn
                if inflight_task and not inflight_task.done():
                    inflight_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await inflight_task
                spoken_so_far = (data.get("utteranceUntilInterrupt") or "").strip()
                if history and history[-1].get("role") == "assistant" and spoken_so_far:
                    history[-1]["content"] = spoken_so_far
                db.log_event(
                    call_sid,
                    caller_phone,
                    "barge_in_interrupt",
                    {"utteranceUntilInterrupt": spoken_so_far},
                )

            elif msg_type == "dtmf":
                digit = str(data.get("digit") or "")
                db.log_event(call_sid, caller_phone, "dtmf", {"digit": digit})
                if digit == "0":
                    db.escalate_urgent_case("Keypad Caller", caller_phone, "Pressed 0 for urgent callback")
                    await ws.send_json(
                        {
                            "type": "text",
                            "token": "I have flagged our front desk to call you right back.",
                            "last": True,
                        }
                    )

    except WebSocketDisconnect:
        if inflight_task and not inflight_task.done():
            inflight_task.cancel()
        db.log_event(call_sid, caller_phone, "call_ended", {"turns": len(history)})


@app.get("/api/state")
async def api_state() -> JSONResponse:
    db = get_db()
    return JSONResponse(db.dashboard_snapshot())


class SimTurn(BaseModel):
    phone: str = "+15550109999"
    text: str


@app.post("/api/simulate")
async def simulate_turn(body: SimTurn) -> JSONResponse:
    """Allow judges to test tool-calling directly from the dashboard."""
    db = get_db()
    call_sid = "sim_dashboard"
    db.log_event(call_sid, body.phone, "caller_speech", {"text": body.text})
    reply = await generate_voice_reply(db, call_sid, body.phone, [], body.text)
    db.log_event(call_sid, body.phone, "agent_speech", {"text": reply})
    return JSONResponse({"reply": reply, "state": db.dashboard_snapshot()})


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Twilio Voice AI Clinic Hotline — Live Dashboard</title>
  <style>
    :root { --bg:#0b1020; --card:#131b31; --border:#243054; --text:#e8eefc; --muted:#8fa2cb; --ok:#22c55e; --warn:#f59e0b; --danger:#ef4444; --accent:#38bdf8; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:24px; }
    header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:20px; border-bottom:1px solid var(--border); padding-bottom:16px; }
    h1 { margin:0; font-size:22px; }
    .badge { background:#102a1d; color:var(--ok); border:1px solid #1e5638; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    h2 { margin:0 0 12px; font-size:15px; color:var(--accent); text-transform:uppercase; letter-spacing:.05em; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th, td { text-align:left; padding:8px 6px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-weight:600; }
    .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; }
    .pill-ok { background:#102a1d; color:var(--ok); }
    .pill-warn { background:#2f2209; color:var(--warn); }
    .pill-danger { background:#351115; color:var(--danger); }
    .feed { max-height:380px; overflow-y:auto; display:flex; flex-direction:column; gap:8px; }
    .ev { padding:8px 10px; border-radius:8px; background:#0e1528; border-left:3px solid var(--accent); font-size:13px; }
    .ev.barge_in_interrupt { border-left-color:var(--warn); }
    .ev.tool_call { border-left-color:var(--ok); }
    .ev small { color:var(--muted); display:block; margin-bottom:2px; font-size:11px; }
    .sim { display:flex; gap:8px; margin-top:10px; }
    input { flex:1; background:#0b1020; border:1px solid var(--border); color:var(--text); padding:9px 12px; border-radius:8px; }
    button { background:var(--accent); color:#04111d; border:none; padding:9px 14px; border-radius:8px; font-weight:700; cursor:pointer; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Twilio ConversationRelay — Live Clinic Voice AI Hotline</h1>
      <div style="color:var(--muted);font-size:13px;margin-top:4px;">Real-time phone booking, interruption handling, SQLite calendar &amp; urgent triage</div>
    </div>
    <span class="badge">LIVE · AUTO-REFRESH 2s</span>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Booked Appointments</h2>
      <table>
        <thead><tr><th>Patient</th><th>Service</th><th>Date</th><th>Time</th><th>Status</th></tr></thead>
        <tbody id="appts"><tr><td colspan="5" style="color:var(--muted)">No appointments yet</td></tr></tbody>
      </table>
      <div style="margin-top:12px;font-size:12px;color:var(--muted)" id="slots"></div>
    </div>

    <div class="card">
      <h2>Urgent Dentist Alerts</h2>
      <div id="alerts" class="feed"><div style="color:var(--muted);font-size:13px;">No active emergencies</div></div>
      <h2 style="margin-top:18px;">Quick Test Simulator</h2>
      <div class="sim">
        <input id="simInput" placeholder="e.g. Book a cleaning tomorrow at 14:00" />
        <button onclick="runSim()">Send</button>
      </div>
      <div id="simReply" style="margin-top:8px;font-size:13px;color:var(--ok);"></div>
    </div>

    <div class="card" style="grid-column:1/-1;">
      <h2>Live Call Transcript, Barge-In &amp; Tool Calls</h2>
      <div id="events" class="feed"><div style="color:var(--muted);font-size:13px;">Waiting for calls on /twiml ...</div></div>
    </div>
  </div>

  <script>
    async function refresh() {
      const r = await fetch('/api/state');
      const d = await r.json();
      const appts = document.getElementById('appts');
      appts.innerHTML = d.appointments.length
        ? d.appointments.map(a => `<tr><td>${a.patient_name}<br><small style="color:var(--muted)">${a.phone}</small></td><td>${a.service}</td><td>${a.appt_date}</td><td>${a.time_slot}</td><td><span class="pill ${a.status==='confirmed'?'pill-ok':'pill-warn'}">${a.status}</span></td></tr>`).join('')
        : '<tr><td colspan="5" style="color:var(--muted)">No appointments yet</td></tr>';
      document.getElementById('slots').innerText =
        `Today (${d.today_slots.date}) open: ${d.today_slots.available_slots.join(', ') || 'full'} | Tomorrow (${d.tomorrow_slots.date}) open: ${d.tomorrow_slots.available_slots.join(', ') || 'full'}`;

      const alerts = document.getElementById('alerts');
      alerts.innerHTML = d.urgent_alerts.length
        ? d.urgent_alerts.map(u => `<div class="ev" style="border-left-color:var(--danger)"><small>${u.created_at} · ${u.phone} · <span class="pill pill-danger">${u.severity}</span></small><b>${u.patient_name}:</b> ${u.symptoms}</div>`).join('')
        : '<div style="color:var(--muted);font-size:13px;">No active emergencies</div>';

      const evs = document.getElementById('events');
      evs.innerHTML = d.call_events.length
        ? d.call_events.map(e => `<div class="ev ${e.event_type}"><small>${e.created_at} · ${e.event_type} · ${e.caller_phone || e.call_sid}</small>${typeof e.payload === 'string' ? e.payload : JSON.stringify(e.payload)}</div>`).join('')
        : '<div style="color:var(--muted);font-size:13px;">Waiting for calls on /twiml ...</div>';
    }
    async function runSim() {
      const inp = document.getElementById('simInput');
      if (!inp.value.trim()) return;
      const r = await fetch('/api/simulate', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:inp.value})});
      const d = await r.json();
      document.getElementById('simReply').innerText = 'AI: ' + d.reply;
      inp.value = '';
      refresh();
    }
    refresh();
    setInterval(refresh, 2000);
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    return HTMLResponse(DASHBOARD_HTML)
