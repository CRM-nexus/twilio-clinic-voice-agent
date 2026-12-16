"""End-to-end tests for multilingual TwiML, SQLite clinic booking, urgent dentist alerts, and ConversationRelay WS."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.clinic_db import ClinicDB
from app.main import app
from app.media_stream import frame_rms_ulaw, pcm16_to_wav_bytes, ulaw_to_pcm16


def test_twiml_returns_valid_multilingual_conversation_relay(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "clinic.db"))
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    client = TestClient(app)
    r = client.post("/twiml", headers={"host": "example.modal.run", "x-forwarded-proto": "https"})
    assert r.status_code == 200
    assert "application/xml" in r.headers["content-type"]
    assert "<ConversationRelay" in r.text
    assert 'url="wss://example.modal.run/ws/conversation"' in r.text
    assert 'interruptible="any"' in r.text
    assert 'transcriptionProvider="Google"' in r.text
    assert 'ttsProvider="ElevenLabs"' in r.text
    assert "tnSpp4vdxKPjI9w0GnoV-v4" in r.text
    for code in ('code="en-US"', 'code="fr-FR"', 'code="ru-RU"', 'code="ar-SA"'):
        assert code in r.text


def test_sqlite_booking_prevents_double_booking_and_handles_cancel(tmp_path):
    db = ClinicDB(str(tmp_path / "clinic.db"))
    first = db.book_appointment("Alice", "+15550001111", "cleaning", "2027-01-15", "10:30")
    assert first["ok"] is True

    dup = db.book_appointment("Bob", "+15550002222", "checkup", "2027-01-15", "10:30")
    assert dup["ok"] is False
    assert "already booked" in dup["error"]

    found = db.lookup_appointments("+15550001111")
    assert len(found) == 1
    assert found[0]["patient_name"] == "Alice"

    cancelled = db.cancel_appointment(first["appointment_id"])
    assert cancelled["ok"] is True
    assert "10:30" in db.list_available_slots("2027-01-15")["available_slots"]


def test_conversation_relay_websocket_multilingual_switching_barge_in_and_urgent_triage(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "ws.db"))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ON_CALL_DENTIST_PHONE", raising=False)
    client = TestClient(app)

    with client.websocket_connect("/ws/conversation") as ws:
        ws.send_json({"type": "setup", "callSid": "CA123", "from": "+15550101234", "to": "+15550109999"})

        # 1. English slot check
        ws.send_json({"type": "prompt", "voicePrompt": "What slots are open tomorrow?"})
        msg1 = ws.receive_json()
        assert msg1["type"] == "text"
        assert msg1["last"] is True
        assert "09:00" in msg1["token"]

        # 2. Simulate caller barge-in interruption
        ws.send_json({"type": "interrupt", "utteranceUntilInterrupt": "For tomorrow, we have"})

        # 3. Mid-call switch to French + booking
        ws.send_json(
            {"type": "prompt", "voicePrompt": "Bonjour, pouvons-nous parler français et réserver demain à 14:00 ?"}
        )
        lang_fr = ws.receive_json()
        assert lang_fr == {"type": "language", "ttsLanguage": "fr-FR", "transcriptionLanguage": "fr-FR"}
        msg_fr = ws.receive_json()
        assert msg_fr["type"] == "text"
        assert "14:00" in msg_fr["token"]

        # 4. Mid-call switch to Arabic
        ws.send_json({"type": "prompt", "voicePrompt": "مرحبا، هل يمكننا التحدث بالعربية الآن؟"})
        lang_ar = ws.receive_json()
        assert lang_ar == {"type": "language", "ttsLanguage": "ar-SA", "transcriptionLanguage": "ar-SA"}
        msg_ar = ws.receive_json()
        assert msg_ar["type"] == "text"
        assert "العربية" in msg_ar["token"]

        # 5. Mid-call switch to Russian + urgent dental emergency
        ws.send_json({"type": "prompt", "voicePrompt": "У меня сильная зубная боль и кровь!"})
        lang_ru = ws.receive_json()
        assert lang_ru == {"type": "language", "ttsLanguage": "ru-RU", "transcriptionLanguage": "ru-RU"}
        msg_ru = ws.receive_json()
        assert msg_ru["type"] == "text"
        assert "стоматолог" in msg_ru["token"].lower()

    state = client.get("/api/state").json()
    assert len(state["appointments"]) == 1
    assert state["appointments"][0]["time_slot"] == "14:00"
    assert len(state["urgent_alerts"]) == 1
    assert state["urgent_alerts"][0]["language"] == "ru"
    assert state["active_language"] == "ru"
    event_types = {e["event_type"] for e in state["call_events"]}
    assert "barge_in_interrupt" in event_types
    assert "language_switched" in event_types
    assert "tool_call" in event_types


def test_simulate_endpoint_reports_language_switch(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "sim.db"))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(app)

    r = client.post("/api/simulate", json={"text": "Can we speak Arabic please?", "language": "en"})
    assert r.status_code == 200
    body = r.json()
    assert body["language"] == "ar"
    assert body["language_changed"] is True
    assert body["state"]["active_language"] == "ar"


def test_time_slot_normalization_handles_french_and_12h(tmp_path):
    db = ClinicDB(str(tmp_path / "slots.db"))
    assert db.book_appointment("Sam", "+15550001111", "cleaning", "2027-01-16", "14h")["time_slot"] == "14:00"
    assert db.book_appointment("Lea", "+15550002222", "checkup", "2027-01-16", "3:30 PM")["time_slot"] == "15:30"
    assert db.book_appointment("Omar", "+15550003333", "filling", "2027-01-16", "9am")["time_slot"] == "09:00"


def test_voice_token_generates_valid_twilio_jwt(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "tok.db"))
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC123")
    monkeypatch.setenv("TWILIO_API_KEY_SID", "SK123")
    monkeypatch.setenv("TWILIO_API_KEY_SECRET", "supersecretkey12345678901234567890")
    monkeypatch.setenv("TWILIO_TWIML_APP_SID", "AP123")
    client = TestClient(app)

    r = client.get("/api/voice-token")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert len(body["token"].split(".")) == 3
    assert body["identity"].startswith("judge_")


def test_twiml_uses_media_streams_when_elevenlabs_key_set(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "stream.db"))
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk_test_key")
    client = TestClient(app)
    r = client.post(
        "/twiml",
        headers={"host": "example.modal.run", "x-forwarded-proto": "https"},
        data={"CallerPhone": "+77085195860"},
    )
    assert r.status_code == 200
    assert '<Stream url="wss://example.modal.run/ws/media-stream">' in r.text
    assert 'name="callerPhone" value="+77085195860"' in r.text


def test_ulaw_vad_and_media_stream_lifecycle(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "ms.db"))
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    # 0xFF is G.711 u-law silence; 0x00 is peak amplitude
    assert frame_rms_ulaw(bytes([0xFF] * 160)) == 0.0
    assert frame_rms_ulaw(bytes([0x00] * 160)) > 10000.0
    wav = pcm16_to_wav_bytes(ulaw_to_pcm16(bytes([0xFF] * 160)))
    assert wav[:4] == b"RIFF" and b"WAVE" in wav[:16]

    client = TestClient(app)
    with client.websocket_connect("/ws/media-stream") as ws:
        ws.send_json(
            {
                "event": "start",
                "start": {
                    "streamSid": "MZ123",
                    "callSid": "CA999",
                    "customParameters": {"callerPhone": "+15550101234"},
                },
            }
        )
        ws.send_json({"event": "stop"})
    state = client.get("/api/state").json()
    ev_types = {e["event_type"] for e in state["call_events"]}
    assert "call_started" in ev_types
    assert "call_ended" in ev_types
