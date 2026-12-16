# Twilio Voice AI Clinic Hotline — Live 4-Language ConversationRelay Agent

A real-time, voice-first multilingual AI dental clinic receptionist built with **Twilio ConversationRelay**, **Twilio Programmable Voice WebRTC SDK**, **ElevenLabs v4**, **Deepgram Nova-3 (`multi`)**, **Google STT (`ar-SA`)**, **FastAPI**, **SQLite**, and **Modal** — built by **Nexora AI, Inc.** (*NVIDIA Inception & ElevenLabs Grants Member*) for **Track 1 (The Voice AI Agent)** of the Twilio Voice AI Hackathon.

- **Live Judge Dashboard (1-Click WebRTC Call + Simulator):** https://creatsong2024ai--twilio-clinic-voice-agent-web.us-east.modal.run
- **Live Twilio Hotline Number:** `+1 (850) 813-5520`

## What It Does ("Big Work, Not Small Talk")

During a single live phone or browser WebRTC call, the agent speaks naturally with **ElevenLabs v4** and executes real backend actions **mid-call**:
- **Live mid-call 4-language switching (`EN / FR / AR / RU`)** — starts on Deepgram `nova-3-general` (`transcriptionLanguage="multi"`) for automatic English, French, and Russian detection, and switches both Twilio ConversationRelay TTS (`ttsLanguage`) and STT (`transcriptionLanguage`, including Google `ar-SA` `long` for Arabic) live without dropping the call.
- **True barge-in / interruption handling** — cancels in-flight LLM generation on Twilio `interrupt` events, trims conversation memory to `utteranceUntilInterrupt`, and streams `barge_in_interrupt` events live to the dashboard.
- **Real-time calendar lookup & double-booking-safe booking (`list_available_slots`, `book_appointment`)** — normalizes localized spoken times (`14h`, `2pm`, `3:30 PM`, `14:00`), checks SQLite slots, and enforces `UNIQUE(appt_date, time_slot, status)`.
- **Appointment lookup & cancellation (`lookup_appointments`, `cancel_appointment`)** — callers check or cancel bookings by phone number.
- **Urgent dental triage + on-call dentist WhatsApp/SMS escalation (`escalate_urgent_case`)** — detects severe pain, swelling, bleeding, or broken teeth (or keypad `0`), triggers a red live dashboard alert banner, and immediately pings the on-call dentist via WhatsApp (WAHA) and/or Twilio SMS.
- **Mid-call booking confirmations (`send_confirmation_message`)** — sends live WhatsApp/SMS confirmations written in the caller's active language while still on the call.
- **Zero-barrier Judge Testing** — judges worldwide can click **Start Live Call (Mic)** right on the dashboard (powered by a real Twilio Programmable Voice WebRTC Access Token + TwiML App) or dial `+1 (850) 813-5520` directly.

## Architecture

```text
Patient Phone (+1 850-813-5520) OR Browser WebRTC (@twilio/voice-sdk)
   │
   ▼  Twilio Voice Webhook (POST /twiml)
[ Twilio ConversationRelay ]
   ├─ TTS: ElevenLabs v4 (tnSpp4vdxKPjI9w0GnoV-v4, multilingual EN/FR/AR/RU)
   ├─ STT: Deepgram nova-3-general (multi) + Google (ar-SA / long)
   └─ True Barge-In (interruptible="true")
   │
   ▼  Full-Duplex WebSocket (WSS /ws/conversation)
[ FastAPI Voice Agent (app/main.py + app/voice_agent.py + app/languages.py) ]
   ├─ Tool Calls ──► [ SQLite Clinic DB (app/clinic_db.py) ]
   ├─ Mid-Call   ──► [ Twilio SMS + WAHA WhatsApp + On-Call Dentist Alert (app/notifier.py) ]
   └─ Live Feed  ──► [ Judge Dashboard (GET /) + WebRTC Token (GET /api/voice-token) ]
```

## Quickstart (Local)

```bash
git clone https://github.com/CRM-nexus/twilio-clinic-voice-agent.git
cd twilio-clinic-voice-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload --port 8000
```

## Serverless Deploy (Modal — HTTPS + WSS)

```bash
modal deploy modal_app.py
```

## Running Tests

```bash
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
