# Twilio Voice AI Clinic Hotline (ConversationRelay)

A real-time, voice-first AI dental clinic receptionist built with **Twilio ConversationRelay**, **FastAPI**, **SQLite**, and **Modal** — engineered for **Track 1 (The Voice AI Agent)** of the Twilio Voice AI Hackathon.

## What It Does ("Big Work, Not Small Talk")

When a patient calls the Twilio phone number, the agent holds a natural, low-latency phone conversation and executes real backend actions **mid-call**:
- **Real-time calendar lookup (`list_available_slots`)** — checks live open clinic slots in SQLite.
- **Double-booking-safe booking (`book_appointment`)** — reserves the slot immediately and updates the live dashboard.
- **Appointment lookup & cancellation (`lookup_appointments`, `cancel_appointment`)** — callers can check or cancel existing bookings by caller ID.
- **Urgent dental triage (`escalate_urgent_case`)** — detects severe pain, swelling, bleeding, or broken teeth and fires a priority alert to the on-call dentist.
- **Mid-call confirmation (`send_confirmation_message`)** — sends an instant SMS (Twilio REST API) or WhatsApp (self-hosted WAHA) booking confirmation while still on the phone.
- **True barge-in / interruption handling** — cancels in-flight LLM generation on Twilio `interrupt` events and trims conversation memory to `utteranceUntilInterrupt`.
- **Multilingual support** — automatically responds in English, Russian, Kazakh, Georgian, or Armenian.

## Architecture

```text
Patient Phone Call
   │
   ▼  Twilio Voice Webhook (POST /twiml)
[ Twilio ConversationRelay ]  (Deepgram nova-2 STT + Google Journey TTS + Barge-In)
   │
   ▼  Full-Duplex WebSocket (WSS /ws/conversation)
[ FastAPI Voice Agent (app/main.py + app/voice_agent.py) ]
   ├─ Tool Calls ──► [ SQLite Clinic DB (app/clinic_db.py) ]
   ├─ Mid-Call   ──► [ Twilio SMS / WAHA WhatsApp (app/notifier.py) ]
   └─ Live Feed  ──► [ Judge Dashboard (GET /) ]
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

Open `http://127.0.0.1:8000` to view the live dashboard and simulator.

## One-Command Serverless Deploy (Modal — HTTPS + WSS)

```bash
modal secret create twilio-hotline-secrets \
  LLM_API_KEY=... \
  LLM_BASE_URL=https://api.groq.com/openai/v1 \
  LLM_MODEL=llama-3.3-70b-versatile \
  TWILIO_ACCOUNT_SID=AC... \
  TWILIO_AUTH_TOKEN=... \
  TWILIO_PHONE_NUMBER=+1...

modal deploy modal_app.py
```

Then in your **Twilio Console -> Phone Numbers -> Active Numbers -> Voice Configuration**, set **"A call comes in"** to:
- Webhook: `https://<your-modal-url>/twiml` (`HTTP POST`)

## Running Tests

```bash
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
