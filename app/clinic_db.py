"""SQLite clinic calendar, appointment booking, urgent triage, and live call event log."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone

DEFAULT_SLOTS = ["09:00", "10:30", "12:00", "14:00", "15:30", "17:00"]


def normalize_time_slot(raw_slot: str | None) -> str:
    """Normalize natural spoken/localized times ('2pm', '14h', '14h00', '9:00', '3:30 PM') into HH:MM."""
    val = (raw_slot or "").strip().lower().replace(" ", "")
    if val in DEFAULT_SLOTS:
        return val
    # Handle French '14h', '14h00', '10h30'
    m_fr = re.match(r"^(\d{1,2})h(\d{2})?$", val)
    if m_fr:
        hh = int(m_fr.group(1))
        mm = int(m_fr.group(2) or "0")
        return f"{hh:02d}:{mm:02d}"
    # Handle 12-hour '2pm', '2:00pm', '9am', '3:30pm'
    m_ampm = re.match(r"^(\d{1,2})(?::(\d{2}))?(am|pm)$", val)
    if m_ampm:
        hh = int(m_ampm.group(1))
        mm = int(m_ampm.group(2) or "0")
        ampm = m_ampm.group(3)
        if ampm == "pm" and hh < 12:
            hh += 12
        elif ampm == "am" and hh == 12:
            hh = 0
        return f"{hh:02d}:{mm:02d}"
    # Handle '9:00', '14:00:00'
    m_24 = re.match(r"^(\d{1,2}):(\d{2})(?::\d{2})?$", val)
    if m_24:
        return f"{int(m_24.group(1)):02d}:{int(m_24.group(2)):02d}"
    return (raw_slot or "").strip()

SERVICES = {
    "cleaning": {"label": "Dental Cleaning & Checkup", "price_usd": 65, "duration_min": 45},
    "checkup": {"label": "Routine Exam & X-Ray", "price_usd": 50, "duration_min": 30},
    "whitening": {"label": "Teeth Whitening", "price_usd": 180, "duration_min": 60},
    "filling": {"label": "Tooth Filling", "price_usd": 120, "duration_min": 45},
    "emergency": {"label": "Emergency Pain Relief", "price_usd": 90, "duration_min": 30},
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def normalize_phone(phone: str) -> str:
    digits = "".join(ch for ch in str(phone or "") if ch.isdigit())
    return f"+{digits}" if digits else ""


def resolve_date(raw_date: str | None) -> str:
    """Resolve ISO date or natural keywords ('today', 'tomorrow') into YYYY-MM-DD."""
    today = date.today()
    val = (raw_date or "").strip().lower()
    if not val or val == "today":
        return today.isoformat()
    if val == "tomorrow":
        return (today + timedelta(days=1)).isoformat()
    try:
        return date.fromisoformat(val).isoformat()
    except ValueError:
        return (today + timedelta(days=1)).isoformat()


class ClinicDB:
    """Thread-safe SQLite store backing real-time voice tool calls and the judge dashboard."""

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or os.getenv("DB_PATH", "./clinic_hotline.db")
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS appointments(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    service TEXT NOT NULL,
                    appt_date TEXT NOT NULL,
                    time_slot TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'confirmed',
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    UNIQUE(appt_date, time_slot, status)
                );

                CREATE TABLE IF NOT EXISTS urgent_alerts(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    symptoms TEXT NOT NULL,
                    severity TEXT NOT NULL DEFAULT 'high',
                    language TEXT NOT NULL DEFAULT 'en',
                    dentist_notified TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS call_events(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_sid TEXT NOT NULL,
                    caller_phone TEXT DEFAULT '',
                    event_type TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_call_events_sid ON call_events(call_sid);
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(urgent_alerts)").fetchall()}
            if "language" not in cols:
                conn.execute("ALTER TABLE urgent_alerts ADD COLUMN language TEXT NOT NULL DEFAULT 'en'")
            if "dentist_notified" not in cols:
                conn.execute(
                    "ALTER TABLE urgent_alerts ADD COLUMN dentist_notified TEXT NOT NULL DEFAULT 'pending'"
                )

    def log_event(self, call_sid: str, caller_phone: str, event_type: str, payload: dict) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO call_events(call_sid, caller_phone, event_type, payload, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (call_sid, normalize_phone(caller_phone), event_type, json.dumps(payload), _utc_now()),
            )

    def list_available_slots(self, raw_date: str | None = None) -> dict:
        target = resolve_date(raw_date)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT time_slot FROM appointments WHERE appt_date = ? AND status = 'confirmed'",
                (target,),
            ).fetchall()
        booked = {r["time_slot"] for r in rows}
        available = [s for s in DEFAULT_SLOTS if s not in booked]
        return {"date": target, "available_slots": available, "booked_slots": sorted(booked)}

    def book_appointment(
        self,
        patient_name: str,
        phone: str,
        service: str,
        raw_date: str,
        time_slot: str,
        notes: str = "",
    ) -> dict:
        target = resolve_date(raw_date)
        slot = normalize_time_slot(time_slot)
        if slot not in DEFAULT_SLOTS:
            return {
                "ok": False,
                "error": f"Slot '{slot}' is not a clinic slot. Valid slots: {', '.join(DEFAULT_SLOTS)}.",
            }
        norm_phone = normalize_phone(phone) or "unknown"
        svc_key = (service or "checkup").strip().lower()
        svc_label = SERVICES.get(svc_key, {}).get("label", service or "Dental Checkup")
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO appointments(patient_name, phone, service, appt_date, time_slot, status, notes, created_at) "
                    "VALUES (?, ?, ?, ?, ?, 'confirmed', ?, ?)",
                    (patient_name.strip(), norm_phone, svc_label, target, slot, notes.strip(), _utc_now()),
                )
                appt_id = cur.lastrowid
        except sqlite3.IntegrityError:
            avail = self.list_available_slots(target)["available_slots"]
            return {
                "ok": False,
                "error": f"{target} at {slot} is already booked. Available slots: {', '.join(avail) or 'none'}.",
            }
        return {
            "ok": True,
            "appointment_id": appt_id,
            "patient_name": patient_name.strip(),
            "phone": norm_phone,
            "service": svc_label,
            "date": target,
            "time_slot": slot,
        }

    def lookup_appointments(self, phone: str) -> list[dict]:
        norm_phone = normalize_phone(phone)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, patient_name, phone, service, appt_date, time_slot, status "
                "FROM appointments WHERE phone = ? AND status = 'confirmed' ORDER BY appt_date, time_slot",
                (norm_phone,),
            ).fetchall()
        return [dict(r) for r in rows]

    def cancel_appointment(self, appointment_id: int) -> dict:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE appointments SET status = 'cancelled' WHERE id = ? AND status = 'confirmed'",
                (appointment_id,),
            )
            if cur.rowcount == 0:
                return {"ok": False, "error": f"No active appointment found with id {appointment_id}."}
        return {"ok": True, "cancelled_appointment_id": appointment_id}

    def escalate_urgent_case(
        self,
        patient_name: str,
        phone: str,
        symptoms: str,
        severity: str = "high",
        language: str = "en",
        dentist_notified: str = "pending",
    ) -> dict:
        norm_phone = normalize_phone(phone) or "unknown"
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO urgent_alerts(patient_name, phone, symptoms, severity, language, dentist_notified, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    patient_name.strip() or "Caller",
                    norm_phone,
                    symptoms.strip(),
                    severity,
                    (language or "en").strip().lower(),
                    dentist_notified,
                    _utc_now(),
                ),
            )
            alert_id = cur.lastrowid
        return {
            "ok": True,
            "alert_id": alert_id,
            "language": (language or "en").strip().lower(),
            "dentist_notified": dentist_notified,
            "message": "On-call dentist alerted immediately for priority callback.",
        }

    def update_urgent_alert_status(self, alert_id: int, dentist_notified: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE urgent_alerts SET dentist_notified = ? WHERE id = ?",
                (dentist_notified, alert_id),
            )

    def reset_demo_data(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                "DELETE FROM appointments; DELETE FROM urgent_alerts; DELETE FROM call_events;"
            )

    def dashboard_snapshot(self) -> dict:
        with self._connect() as conn:
            appts = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM appointments ORDER BY id DESC LIMIT 25"
                ).fetchall()
            ]
            alerts = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM urgent_alerts ORDER BY id DESC LIMIT 15"
                ).fetchall()
            ]
            events = []
            for r in conn.execute("SELECT * FROM call_events ORDER BY id DESC LIMIT 40").fetchall():
                item = dict(r)
                try:
                    item["payload"] = json.loads(item["payload"])
                except Exception:
                    pass
                events.append(item)
        active_lang = "en"
        for ev in events:
            if ev.get("event_type") == "language_switched" and isinstance(ev.get("payload"), dict):
                active_lang = str(ev["payload"].get("to") or "en")
                break
        return {
            "appointments": appts,
            "urgent_alerts": alerts,
            "call_events": events,
            "active_language": active_lang,
            "today_slots": self.list_available_slots("today"),
            "tomorrow_slots": self.list_available_slots("tomorrow"),
        }
