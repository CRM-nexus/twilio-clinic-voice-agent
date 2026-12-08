"""End-to-end tests for TwiML, SQLite clinic booking, and ConversationRelay WebSocket."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.clinic_db import ClinicDB
from app.main import app


def test_twiml_returns_valid_conversation_relay(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "clinic.db"))
    client = TestClient(app)
    r = client.post("/twiml", headers={"host": "example.modal.run", "x-forwarded-proto": "https"})
    assert r.status_code == 200
    assert "application/xml" in r.headers["content-type"]
    assert "<ConversationRelay" in r.text
    assert 'url="wss://example.modal.run/ws/conversation"' in r.text
    assert 'interruptible="true"' in r.text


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


def test_conversation_relay_websocket_booking_and_barge_in(monkeypatch, tmp_path):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "ws.db"))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client = TestClient(app)

    with client.websocket_connect("/ws/conversation") as ws:
        ws.send_json({"type": "setup", "callSid": "CA123", "from": "+15550101234", "to": "+15550109999"})
        ws.send_json({"type": "prompt", "voicePrompt": "What slots are open tomorrow?"})
        msg1 = ws.receive_json()
        assert msg1["type"] == "text"
        assert msg1["last"] is True
        assert "09:00" in msg1["token"]

        # Simulate caller barge-in interruption
        ws.send_json({"type": "interrupt", "utteranceUntilInterrupt": "For tomorrow, we have"})

        # Caller books a slot directly
        ws.send_json({"type": "prompt", "voicePrompt": "Please book a cleaning tomorrow at 14:00"})
        msg2 = ws.receive_json()
        assert msg2["type"] == "text"
        assert "14:00" in msg2["token"]

        # Caller mentions dental emergency
        ws.send_json({"type": "prompt", "voicePrompt": "Actually I also have severe tooth pain and swelling"})
        msg3 = ws.receive_json()
        assert "on-call dentist" in msg3["token"].lower()

    state = client.get("/api/state").json()
    assert len(state["appointments"]) == 1
    assert state["appointments"][0]["time_slot"] == "14:00"
    assert len(state["urgent_alerts"]) == 1
    event_types = {e["event_type"] for e in state["call_events"]}
    assert "barge_in_interrupt" in event_types
    assert "tool_call" in event_types
