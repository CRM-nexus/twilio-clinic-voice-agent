"""FastAPI Twilio ConversationRelay Voice AI Hotline + Live Judge Dashboard."""

from __future__ import annotations

import asyncio
import html
import os
import time
import uuid
from contextlib import suppress

import httpx
import jwt
from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

from app.clinic_db import ClinicDB
from app.languages import ELEVENLABS_VOICE_SPEC, normalize_language, render_twiml_language_tags
from app.media_stream import handle_media_stream_ws
from app.notifier import notify_on_call_dentist
from app.voice_agent import generate_voice_reply

load_dotenv()

app = FastAPI(title="Twilio Voice AI Clinic Hotline", version="0.2.0")


def get_db() -> ClinicDB:
    return ClinicDB(os.getenv("DB_PATH", "./clinic_hotline.db"))


@app.get("/health")
async def health() -> dict:
    mode = "media_streams" if os.getenv("ELEVENLABS_API_KEY", "").strip() and os.getenv("VOICE_MODE", "stream") != "relay" else "conversation_relay"
    return {
        "status": "ok",
        "mode": mode,
        "clinic": os.getenv("CLINIC_NAME", "Smile Dental Clinic"),
        "languages": ["en-US", "fr-FR", "ru-RU", "ar-SA"],
    }


@app.api_route("/twiml", methods=["GET", "POST"])
async def twiml_webhook(request: Request) -> Response:
    """Twilio Voice webhook returning <Connect><Stream> (auto 4-lang Whisper + ElevenLabs) or <ConversationRelay>."""
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or "localhost:8000"
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    ws_scheme = "wss" if proto == "https" or "modal.run" in host else "ws"

    caller_param = ""
    with suppress(Exception):
        form = await request.form()
        raw_phone = str(form.get("CallerPhone") or form.get("From") or "").strip()
        if raw_phone and not raw_phone.startswith("client:"):
            caller_param = f'\n      <Parameter name="callerPhone" value="{html.escape(raw_phone)}" />'

    use_stream = bool(os.getenv("ELEVENLABS_API_KEY", "").strip()) and os.getenv("VOICE_MODE", "stream") != "relay"
    if use_stream:
        stream_url = f"{ws_scheme}://{host}/ws/media-stream"
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="{stream_url}">{caller_param}
    </Stream>
  </Connect>
</Response>"""
        return Response(content=xml, media_type="application/xml")

    ws_url = f"{ws_scheme}://{host}/ws/conversation"
    clinic = html.escape(os.getenv("CLINIC_NAME", "Smile Dental Clinic"))
    greeting = html.escape(
        f"Hello! Thanks for calling {clinic}. I'm your multilingual AI receptionist, "
        "and you can speak English, Arabic, French, or Russian at any time. "
        "How can I help you today?"
    )
    lang_tags = render_twiml_language_tags()
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <ConversationRelay
      url="{ws_url}"
      welcomeGreeting="{greeting}"
      welcomeGreetingInterruptible="any"
      interruptible="any"
      language="en-US"
      ttsProvider="ElevenLabs"
      voice="{ELEVENLABS_VOICE_SPEC}"
      transcriptionProvider="Google"
      speechModel="long"
      hints="Smile Dental Clinic, French, français, Arabic, arabe, Russian, русский, English, cleaning, whitening, emergency, bleeding"
    >
{lang_tags}{caller_param}
    </ConversationRelay>
  </Connect>
</Response>"""
    return Response(content=xml, media_type="application/xml")


@app.websocket("/ws/media-stream")
async def media_stream_ws(ws: WebSocket) -> None:
    """Twilio Media Streams full-duplex WebSocket (Groq Whisper v3 Turbo 99-lang auto-STT + ElevenLabs ulaw TTS)."""
    await handle_media_stream_ws(ws, get_db())


@app.websocket("/ws/conversation")
async def conversation_ws(ws: WebSocket) -> None:
    """Twilio ConversationRelay full-duplex WebSocket with live barge-in & mid-call language switching."""
    await ws.accept()
    db = get_db()
    call_sid = "unknown"
    caller_phone = ""
    history: list[dict] = []
    session_state: dict = {"language": "en", "sent_bcp47": "en-US"}
    inflight_task: asyncio.Task | None = None

    async def _handle_prompt(voice_prompt: str, stt_lang: str = "") -> None:
        cleaned_prompt = voice_prompt.lstrip("\u200e\u200f").strip()
        db.log_event(call_sid, caller_phone, "caller_speech", {"text": cleaned_prompt, "stt_lang": stt_lang})
        reply = await generate_voice_reply(
            db, call_sid, caller_phone, history, cleaned_prompt, session_state=session_state
        )
        target = normalize_language(session_state.get("language", "en"))
        if target.bcp47 != session_state.get("sent_bcp47"):
            session_state["sent_bcp47"] = target.bcp47
            await ws.send_json(
                {
                    "type": "language",
                    "ttsLanguage": target.bcp47,
                    "transcriptionLanguage": target.bcp47,
                }
            )
        db.log_event(
            call_sid,
            caller_phone,
            "agent_speech",
            {"text": reply, "language": target.key},
        )
        await ws.send_json({"type": "text", "token": reply, "lang": target.bcp47, "last": True})

    try:
        while True:
            data = await ws.receive_json()
            msg_type = data.get("type", "")

            if msg_type == "setup":
                call_sid = data.get("callSid") or data.get("sessionId") or "call_local"
                custom_params = data.get("customParameters") or {}
                caller_phone = custom_params.get("callerPhone") or data.get("from") or ""
                if caller_phone.startswith("client:"):
                    caller_phone = ""
                db.log_event(
                    call_sid,
                    caller_phone,
                    "call_started",
                    {
                        "to": data.get("to", ""),
                        "direction": data.get("direction", "inbound"),
                        "language": session_state["language"],
                    },
                )

            elif msg_type == "prompt":
                voice_prompt = (data.get("voicePrompt") or "").strip()
                stt_lang = (data.get("lang") or "").strip()
                if not voice_prompt:
                    continue
                if inflight_task and not inflight_task.done():
                    inflight_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await inflight_task
                inflight_task = asyncio.create_task(_handle_prompt(voice_prompt, stt_lang))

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
                    alert = db.escalate_urgent_case(
                        "Keypad Caller",
                        caller_phone,
                        "Pressed 0 for urgent callback",
                        severity="high",
                        language=session_state.get("language", "en"),
                    )
                    dispatch = await notify_on_call_dentist(
                        "Keypad Caller",
                        caller_phone,
                        "Pressed 0 for urgent callback",
                        severity="high",
                        language=session_state.get("language", "en"),
                    )
                    status_label = (
                        "sent_whatsapp"
                        if dispatch.get("whatsapp") == "sent"
                        else "sent_sms"
                        if dispatch.get("sms") == "sent"
                        else "logged_only"
                    )
                    db.update_urgent_alert_status(int(alert["alert_id"]), status_label)
                    await ws.send_json(
                        {
                            "type": "text",
                            "token": "I have alerted our on-call dentist right away to call you back.",
                            "last": True,
                        }
                    )

    except WebSocketDisconnect:
        if inflight_task and not inflight_task.done():
            inflight_task.cancel()
        db.log_event(
            call_sid,
            caller_phone,
            "call_ended",
            {"turns": len(history), "final_language": session_state.get("language", "en")},
        )


@app.get("/api/voice-token")
async def voice_token() -> JSONResponse:
    """Issue a short-lived Twilio Programmable Voice WebRTC Access Token JWT."""
    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    api_key_sid = os.getenv("TWILIO_API_KEY_SID", "").strip()
    api_key_secret = os.getenv("TWILIO_API_KEY_SECRET", "").strip()
    twiml_app_sid = os.getenv("TWILIO_TWIML_APP_SID", "").strip()
    if not (account_sid and api_key_sid and api_key_secret and twiml_app_sid):
        return JSONResponse({"ok": False, "error": "Twilio Voice WebRTC credentials not configured."}, status_code=503)

    now = int(time.time())
    identity = f"judge_{uuid.uuid4().hex[:8]}"
    payload = {
        "jti": f"{api_key_sid}-{now}-{uuid.uuid4().hex[:6]}",
        "iss": api_key_sid,
        "sub": account_sid,
        "nbf": now,
        "exp": now + 3600,
        "grants": {
            "identity": identity,
            "voice": {
                "incoming": {"allow": False},
                "outgoing": {"application_sid": twiml_app_sid},
            },
        },
    }
    token = jwt.encode(
        payload,
        api_key_secret,
        algorithm="HS256",
        headers={"cty": "twilio-fpa;v=1", "typ": "JWT"},
    )
    return JSONResponse({"ok": True, "token": token, "identity": identity})


@app.get("/api/state")
async def api_state() -> JSONResponse:
    db = get_db()
    return JSONResponse(db.dashboard_snapshot())


@app.post("/api/reset")
async def api_reset() -> JSONResponse:
    """Clear test appointments, alerts, and events before recording a clean demo."""
    db = get_db()
    db.reset_demo_data()
    return JSONResponse({"ok": True, "state": db.dashboard_snapshot()})


class SimTurn(BaseModel):
    phone: str = "+15550109999"
    text: str
    language: str = "en"


class OutboundCallRequest(BaseModel):
    to_phone: str


_OUTBOUND_TIMESTAMPS: list[float] = []


@app.post("/api/call-me")
async def trigger_outbound_demo_call(request: Request, body: OutboundCallRequest) -> JSONResponse:
    """Place a live Twilio ConversationRelay call to a judge or tester's phone (rate-limited)."""
    now = time.time()
    _OUTBOUND_TIMESTAMPS[:] = [ts for ts in _OUTBOUND_TIMESTAMPS if now - ts < 3600]
    if len(_OUTBOUND_TIMESTAMPS) >= 10:
        return JSONResponse({"ok": False, "error": "Hourly demo call limit reached. Try again later."}, status_code=429)

    to_phone = body.to_phone.strip()
    if not to_phone.startswith("+") or len("".join(ch for ch in to_phone if ch.isdigit())) < 10:
        return JSONResponse({"ok": False, "error": "Enter a valid E.164 phone number starting with + (e.g. +15551234567)."}, status_code=400)

    sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    from_num = os.getenv("TWILIO_PHONE_NUMBER", "").strip()
    if not (sid and token and from_num):
        return JSONResponse({"ok": False, "error": "Twilio outbound credentials not configured yet."}, status_code=503)

    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or "localhost:8000"
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    scheme = "https" if proto == "https" or "modal.run" in host else "http"
    twiml_url = f"{scheme}://{host}/twiml"

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Calls.json",
                auth=(sid, token),
                data={"To": to_phone, "From": from_num, "Url": twiml_url, "Method": "POST"},
            )
        if r.status_code not in (200, 201):
            return JSONResponse({"ok": False, "error": f"Twilio error {r.status_code}: {r.text[:200]}"}, status_code=502)
        payload = r.json()
        _OUTBOUND_TIMESTAMPS.append(now)
        db = get_db()
        db.log_event(payload.get("sid", "outbound"), to_phone, "outbound_demo_call", {"from": from_num, "to": to_phone})
        return JSONResponse({"ok": True, "call_sid": payload.get("sid"), "from": from_num, "to": to_phone})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, status_code=502)


@app.post("/api/simulate")
async def simulate_turn(body: SimTurn) -> JSONResponse:
    """Allow judges to test multilingual switching, booking, and urgent escalation from the dashboard."""
    db = get_db()
    call_sid = "sim_dashboard"
    session_state: dict = {"language": normalize_language(body.language).key}
    db.log_event(call_sid, body.phone, "caller_speech", {"text": body.text})
    reply = await generate_voice_reply(
        db, call_sid, body.phone, [], body.text, session_state=session_state
    )
    db.log_event(
        call_sid,
        body.phone,
        "agent_speech",
        {"text": reply, "language": session_state["language"]},
    )
    return JSONResponse(
        {
            "reply": reply,
            "language": session_state["language"],
            "language_changed": bool(session_state.get("language_changed")),
            "state": db.dashboard_snapshot(),
        }
    )


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Twilio Voice AI Clinic Hotline — Live Multilingual Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/@twilio/voice-sdk@2.12.3/dist/twilio.min.js"></script>
  <style>
    :root {
      --bg:#0b1020; --card:#131b31; --border:#243054; --text:#f1f5f9;
      --muted:#94a3b8; --ok:#22c55e; --warn:#f59e0b; --danger:#ef4444;
      --accent:#38bdf8; --lang:#a78bfa;
    }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Inter,system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:24px; }
    header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:16px; }
    h1 { margin:0; font-size:22px; color:var(--text); }
    .header-right { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
    .badge { background:#102a1d; color:var(--ok); border:1px solid #1e5638; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; }
    .lang-bar { display:flex; gap:6px; align-items:center; }
    .lang-chip { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:700; border:1px solid var(--border); color:var(--muted); background:#0e1528; }
    .lang-chip.active { background:#2e1065; color:#e9d5ff; border-color:var(--lang); }
    .emergency-banner { display:none; margin-bottom:18px; padding:14px 18px; border-radius:12px; background:#3b0d14; border:1px solid var(--danger); color:#fee2e2; }
    .emergency-banner.show { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:16px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    h2 { margin:0 0 12px; font-size:14px; color:var(--accent); text-transform:uppercase; letter-spacing:.05em; }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th, td { text-align:left; padding:8px 6px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-weight:600; }
    .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }
    .pill-ok { background:#102a1d; color:var(--ok); }
    .pill-warn { background:#2f2209; color:var(--warn); }
    .pill-danger { background:#351115; color:#fca5a5; }
    .pill-lang { background:#2e1065; color:#e9d5ff; }
    .feed { max-height:380px; overflow-y:auto; display:flex; flex-direction:column; gap:8px; }
    .ev { padding:8px 10px; border-radius:8px; background:#0e1528; border-left:3px solid var(--accent); font-size:13px; }
    .ev.barge_in_interrupt { border-left-color:var(--warn); }
    .ev.tool_call { border-left-color:var(--ok); }
    .ev.language_switched { border-left-color:var(--lang); }
    .ev small { color:var(--muted); display:block; margin-bottom:2px; font-size:11px; }
    .sim { display:flex; gap:8px; margin-top:10px; }
    input { flex:1; background:#0b1020; border:1px solid var(--border); color:var(--text); padding:9px 12px; border-radius:8px; }
    button { background:var(--accent); color:#04111d; border:none; padding:9px 14px; border-radius:8px; font-weight:700; cursor:pointer; }
    .presets { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
    .preset-btn { background:#1e293b; color:var(--text); border:1px solid var(--border); padding:6px 10px; border-radius:8px; font-size:12px; font-weight:600; cursor:pointer; }
    .preset-btn:hover { border-color:var(--accent); }
    .preset-btn.danger { background:#3b0d14; border-color:var(--danger); color:#fecaca; }
    .rtc-card { margin-bottom:16px; background:#0f1d2e; border:1px solid #1d4ed8; border-radius:12px; padding:16px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    .rtc-controls { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
    .btn-call { background:#22c55e; color:#052e16; border:none; padding:10px 16px; border-radius:8px; font-weight:800; cursor:pointer; }
    .btn-hangup { background:#ef4444; color:#ffffff; border:none; padding:10px 16px; border-radius:8px; font-weight:800; cursor:pointer; display:none; }
    footer { margin-top:20px; text-align:center; font-size:12px; color:var(--muted); }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Twilio Voice AI — Auto-Multilingual Clinic Hotline</h1>
      <div style="color:var(--muted);font-size:13px;margin-top:4px;">Zero-prompt auto EN / FR / AR / RU detection (Groq Whisper v3 Turbo) · ElevenLabs streaming voice · Instant barge-in · SQLite &amp; WhatsApp triage</div>
    </div>
    <div class="header-right">
      <div class="lang-bar" id="langBar">
        <span class="lang-chip active" data-lang="en">EN</span>
        <span class="lang-chip" data-lang="fr">FR</span>
        <span class="lang-chip" data-lang="ar">AR</span>
        <span class="lang-chip" data-lang="ru">RU</span>
      </div>
      <span class="badge">LIVE · AUTO-REFRESH 2s</span>
    </div>
  </header>

  <div id="emergencyBanner" class="emergency-banner">
    <div>
      <strong style="color:#fca5a5;letter-spacing:.04em;">URGENT DENTAL TRIAGE ACTIVE</strong>
      <div id="emergencyDetail" style="margin-top:4px;font-size:13px;"></div>
    </div>
    <span id="emergencyDispatch" class="pill pill-danger">ON-CALL DENTIST ALERTED</span>
  </div>

  <div class="rtc-card">
    <div>
      <strong style="font-size:15px;color:var(--text);">Talk Live Now — Real Twilio Media Streams WebRTC (Whisper Auto-Lang + ElevenLabs)</strong>
      <div id="rtcStatus" style="margin-top:4px;font-size:13px;color:var(--muted);">Just speak English, French, Arabic, or Russian naturally at any moment — auto-detected on every sentence (or dial +1 850-813-5520).</div>
    </div>
    <div class="rtc-controls">
      <input id="rtcPhone" value="+77085195860" placeholder="WhatsApp/SMS phone (optional)" style="width:170px;" />
      <button id="btnStartCall" class="btn-call" onclick="startWebRTCCall()">Start Live Call (Mic)</button>
      <button id="btnHangup" class="btn-hangup" onclick="hangupWebRTCCall()">Hang Up</button>
      <button class="preset-btn" onclick="resetDemo()">Reset Demo</button>
    </div>
  </div>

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
      <h2 style="margin-top:18px;">Judge Test Simulator (EN / FR / AR / RU)</h2>
      <div class="sim">
        <input id="simInput" placeholder="Type in English, French, Arabic, or Russian..." />
        <button onclick="runSim()">Send</button>
      </div>
      <div class="presets">
        <button class="preset-btn" onclick="runPreset('What slots are open tomorrow?')">EN: Open Slots</button>
        <button class="preset-btn" onclick="runPreset('Bonjour, pouvons-nous parler français et réserver un nettoyage demain à 14:00 ?')">FR: Switch &amp; Book</button>
        <button class="preset-btn" onclick="runPreset('مرحبا، هل يمكننا التحدث بالعربية ومعرفة المواعيد المتاحة غدا؟')">AR: Switch to Arabic</button>
        <button class="preset-btn" onclick="runPreset('Здравствуйте, давайте на русском, какие слоты свободны завтра?')">RU: Switch to Russian</button>
        <button class="preset-btn danger" onclick="runPreset('Emergency! My tooth broke and it is bleeding badly')">URGENT: Dentist Alert</button>
      </div>
      <div id="simReply" style="margin-top:10px;font-size:13px;color:var(--ok);"></div>
      <h2 style="margin-top:18px;">Live Phone Test (Twilio Calls You)</h2>
      <div class="sim">
        <input id="callPhone" placeholder="+15551234567 or +77085195860" />
        <button onclick="callMe()">Call Me Now</button>
      </div>
      <div id="callStatus" style="margin-top:8px;font-size:12px;color:var(--muted);">Or dial +1 (850) 813-5520 directly</div>
    </div>

    <div class="card" style="grid-column:1/-1;">
      <h2>Live Call Transcript, Language Switches, Barge-In &amp; Tool Calls</h2>
      <div id="events" class="feed"><div style="color:var(--muted);font-size:13px;">Waiting for calls on /twiml ...</div></div>
    </div>
  </div>

  <footer>Built by Nexora AI, Inc. (NVIDIA Inception &amp; ElevenLabs Grants Member) · Twilio ConversationRelay Voice AI Hackathon</footer>

  <script>
    function esc(v) {
      return String(v ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    }
    let currentLang = 'en';
    let twilioDevice = null;
    let activeCall = null;

    async function startWebRTCCall() {
      const st = document.getElementById('rtcStatus');
      const btnStart = document.getElementById('btnStartCall');
      const btnHang = document.getElementById('btnHangup');
      if (typeof Twilio === 'undefined' || !Twilio.Device) {
        st.style.color = 'var(--danger)';
        st.innerText = 'Twilio Voice SDK failed to load. Please refresh the page.';
        return;
      }
      try {
        btnStart.disabled = true;
        st.style.color = 'var(--accent)';
        st.innerText = 'Requesting Twilio Voice token & microphone...';
        const r = await fetch('/api/voice-token');
        const d = await r.json();
        if (!d.ok) throw new Error(d.error || 'Token error');
        if (twilioDevice) { twilioDevice.destroy(); }
        twilioDevice = new Twilio.Device(d.token, { codecPreferences: ['opus', 'pcmu'], logLevel: 1 });
        const callerPhone = (document.getElementById('rtcPhone').value || '').trim();
        st.innerText = 'Connecting live Twilio ConversationRelay call...';
        activeCall = await twilioDevice.connect({ params: { To: '+18508135520', CallerPhone: callerPhone } });
        activeCall.on('accept', () => {
          st.style.color = 'var(--ok)';
          st.innerText = 'LIVE CALL CONNECTED — Speak in English, French, Arabic, or Russian (interrupt anytime!)';
          btnStart.style.display = 'none';
          btnHang.style.display = 'inline-block';
          refresh();
        });
        activeCall.on('disconnect', () => {
          st.style.color = 'var(--muted)';
          st.innerText = 'Call ended. Click Start Live Call anytime to test again.';
          btnStart.disabled = false;
          btnStart.style.display = 'inline-block';
          btnHang.style.display = 'none';
          activeCall = null;
          refresh();
        });
        activeCall.on('error', (err) => {
          st.style.color = 'var(--danger)';
          st.innerText = 'Call error: ' + (err.message || err);
          btnStart.disabled = false;
          btnStart.style.display = 'inline-block';
          btnHang.style.display = 'none';
        });
      } catch (err) {
        st.style.color = 'var(--danger)';
        st.innerText = 'Could not start call: ' + (err.message || err);
        btnStart.disabled = false;
      }
    }

    function hangupWebRTCCall() {
      if (activeCall) activeCall.disconnect();
      if (twilioDevice) twilioDevice.disconnectAll();
    }

    async function resetDemo() {
      await fetch('/api/reset', { method: 'POST' });
      document.getElementById('simReply').innerText = '';
      refresh();
    }
    function updateLangBar(lang) {
      currentLang = lang || 'en';
      document.querySelectorAll('.lang-chip').forEach(el => {
        el.classList.toggle('active', el.dataset.lang === currentLang);
      });
    }
    async function refresh() {
      const r = await fetch('/api/state');
      const d = await r.json();
      updateLangBar(d.active_language || 'en');

      const banner = document.getElementById('emergencyBanner');
      if (d.urgent_alerts && d.urgent_alerts.length) {
        const latest = d.urgent_alerts[0];
        banner.classList.add('show');
        document.getElementById('emergencyDetail').innerText =
          `${latest.patient_name} (${latest.phone}) [${(latest.language||'en').toUpperCase()}]: ${latest.symptoms}`;
        document.getElementById('emergencyDispatch').innerText =
          `SEVERITY: ${(latest.severity||'high').toUpperCase()} · ALERT: ${(latest.dentist_notified||'logged').toUpperCase()}`;
      } else {
        banner.classList.remove('show');
      }

      const appts = document.getElementById('appts');
      appts.innerHTML = d.appointments.length
        ? d.appointments.map(a => `<tr><td>${esc(a.patient_name)}<br><small style="color:var(--muted)">${esc(a.phone)}</small></td><td>${esc(a.service)}</td><td>${esc(a.appt_date)}</td><td>${esc(a.time_slot)}</td><td><span class="pill ${a.status==='confirmed'?'pill-ok':'pill-warn'}">${esc(a.status)}</span></td></tr>`).join('')
        : '<tr><td colspan="5" style="color:var(--muted)">No appointments yet</td></tr>';
      document.getElementById('slots').innerText =
        `Today (${d.today_slots.date}) open: ${d.today_slots.available_slots.join(', ') || 'full'} | Tomorrow (${d.tomorrow_slots.date}) open: ${d.tomorrow_slots.available_slots.join(', ') || 'full'}`;

      const alerts = document.getElementById('alerts');
      alerts.innerHTML = d.urgent_alerts.length
        ? d.urgent_alerts.map(u => `<div class="ev" style="border-left-color:var(--danger)"><small>${esc(u.created_at)} · ${esc(u.phone)} · <span class="pill pill-danger">${esc(u.severity)}</span> <span class="pill pill-lang">${esc((u.language||'en').toUpperCase())}</span> <span class="pill pill-warn">${esc(u.dentist_notified||'logged')}</span></small><b>${esc(u.patient_name)}:</b> ${esc(u.symptoms)}</div>`).join('')
        : '<div style="color:var(--muted);font-size:13px;">No active emergencies</div>';

      const evs = document.getElementById('events');
      evs.innerHTML = d.call_events.length
        ? d.call_events.map(e => `<div class="ev ${esc(e.event_type)}"><small>${esc(e.created_at)} · ${esc(e.event_type)} · ${esc(e.caller_phone || e.call_sid)}</small>${esc(typeof e.payload === 'string' ? e.payload : JSON.stringify(e.payload))}</div>`).join('')
        : '<div style="color:var(--muted);font-size:13px;">Waiting for calls on /twiml ...</div>';
    }
    async function runPreset(text) {
      document.getElementById('simInput').value = text;
      await runSim();
    }
    async function runSim() {
      const inp = document.getElementById('simInput');
      if (!inp.value.trim()) return;
      const r = await fetch('/api/simulate', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({text:inp.value, language:currentLang})
      });
      const d = await r.json();
      updateLangBar(d.language);
      document.getElementById('simReply').innerText = `[${(d.language||'en').toUpperCase()}] AI: ` + d.reply;
      inp.value = '';
      async function callMe() {
      const inp = document.getElementById('callPhone');
      const st = document.getElementById('callStatus');
      if (!inp.value.trim()) return;
      st.style.color = 'var(--accent)';
      st.innerText = 'Placing live Twilio ConversationRelay call...';
      const r = await fetch('/api/call-me', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({to_phone:inp.value.trim()})
      });
      const d = await r.json();
      if (d.ok) {
        st.style.color = 'var(--ok)';
        st.innerText = `Ringing ${d.to} from ${d.from} (SID: ${d.call_sid})`;
        refresh();
      } else {
        st.style.color = 'var(--danger)';
        st.innerText = d.error || 'Could not place call';
      }
    }
    refresh();
    }
    async function callMe() {
      const inp = document.getElementById('callPhone');
      const st = document.getElementById('callStatus');
      if (!inp.value.trim()) return;
      st.style.color = 'var(--accent)';
      st.innerText = 'Placing live Twilio ConversationRelay call...';
      const r = await fetch('/api/call-me', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({to_phone:inp.value.trim()})
      });
      const d = await r.json();
      if (d.ok) {
        st.style.color = 'var(--ok)';
        st.innerText = `Ringing ${d.to} from ${d.from} (SID: ${d.call_sid})`;
        refresh();
      } else {
        st.style.color = 'var(--danger)';
        st.innerText = d.error || 'Could not place call';
      }
    }
    refresh();
    setInterval(refresh, 2000);
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    return HTMLResponse(DASHBOARD_HTML)
