"""Tool-calling Voice AI Receptionist agent for Twilio ConversationRelay.

Supports any OpenAI-compatible chat completions endpoint (Groq, OpenAI,
OpenRouter, Cerebras, Gemini) and keeps spoken responses concise (1-2 sentences)
for low-latency telephone turn-taking. Includes a deterministic fallback when
LLM_API_KEY is unset so automated tests and local demos run cleanly.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date

import httpx

from app.clinic_db import ClinicDB, SERVICES
from app.notifier import send_confirmation_message

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_available_slots",
            "description": "Check open dental appointment time slots for a given date ('today', 'tomorrow', or YYYY-MM-DD).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date": {"type": "string", "description": "Date string: 'today', 'tomorrow', or YYYY-MM-DD"}
                },
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Book a confirmed dental appointment in the clinic calendar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_name": {"type": "string"},
                    "service": {
                        "type": "string",
                        "description": "One of: cleaning, checkup, whitening, filling, emergency",
                    },
                    "date": {"type": "string", "description": "'today', 'tomorrow', or YYYY-MM-DD"},
                    "time_slot": {"type": "string", "description": "One of: 09:00, 10:30, 12:00, 14:00, 15:30, 17:00"},
                    "notes": {"type": "string"},
                },
                "required": ["patient_name", "service", "date", "time_slot"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_appointments",
            "description": "Look up existing confirmed appointments for the caller's phone number.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_appointment",
            "description": "Cancel an existing appointment by its appointment_id.",
            "parameters": {
                "type": "object",
                "properties": {"appointment_id": {"type": "integer"}},
                "required": ["appointment_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_urgent_case",
            "description": "Alert the on-call dentist immediately for dental emergencies (severe pain, swelling, bleeding, broken/knocked-out tooth).",
            "parameters": {
                "type": "object",
                "properties": {
                    "patient_name": {"type": "string"},
                    "symptoms": {"type": "string"},
                    "severity": {"type": "string", "enum": ["high", "critical"]},
                },
                "required": ["patient_name", "symptoms"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_confirmation_message",
            "description": "Send a live SMS/WhatsApp booking confirmation to the caller right now during the call.",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        },
    },
]


def build_system_prompt(caller_phone: str) -> str:
    clinic = os.getenv("CLINIC_NAME", "Smile Dental Clinic")
    city = os.getenv("CLINIC_CITY", "Almaty")
    services_str = ", ".join(f"{v['label']} (${v['price_usd']})" for v in SERVICES.values())
    return (
        f"You are the live telephone AI receptionist for {clinic} in {city}. "
        f"Today's date is {date.today().isoformat()}. The caller's phone number is {caller_phone or 'unknown'}.\n"
        f"Services & prices: {services_str}.\n"
        "VOICE RULES:\n"
        "- Speak naturally in 1 to 2 short sentences. Never use markdown, bullet lists, or asterisks.\n"
        "- Always call tools to check real slots before promising a time, and book the slot immediately once you have the caller's name, service, date, and time.\n"
        "- After booking, call send_confirmation_message with the confirmed date, time, and clinic name.\n"
        "- If the caller mentions severe pain, swelling, bleeding, or a broken tooth, immediately call escalate_urgent_case.\n"
        "- Match the caller's language automatically (English, Russian, Kazakh, Georgian, Armenian)."
    )


async def execute_tool(
    db: ClinicDB, call_sid: str, caller_phone: str, name: str, args: dict
) -> dict:
    if name == "list_available_slots":
        res = db.list_available_slots(args.get("date"))
    elif name == "book_appointment":
        res = db.book_appointment(
            patient_name=args.get("patient_name", "Patient"),
            phone=caller_phone,
            service=args.get("service", "checkup"),
            raw_date=args.get("date", "tomorrow"),
            time_slot=args.get("time_slot", "10:30"),
            notes=args.get("notes", ""),
        )
    elif name == "lookup_appointments":
        res = {"appointments": db.lookup_appointments(caller_phone)}
    elif name == "cancel_appointment":
        res = db.cancel_appointment(int(args.get("appointment_id", 0)))
    elif name == "escalate_urgent_case":
        res = db.escalate_urgent_case(
            patient_name=args.get("patient_name", "Caller"),
            phone=caller_phone,
            symptoms=args.get("symptoms", "Urgent dental pain"),
            severity=args.get("severity", "high"),
        )
    elif name == "send_confirmation_message":
        res = await send_confirmation_message(caller_phone, args.get("message", ""))
    else:
        res = {"ok": False, "error": f"Unknown tool: {name}"}

    db.log_event(call_sid, caller_phone, "tool_call", {"tool": name, "args": args, "result": res})
    return res


async def _fallback_reply(db: ClinicDB, call_sid: str, caller_phone: str, user_text: str) -> str:
    """Deterministic fallback when LLM_API_KEY is not configured (local testing/CI)."""
    low = user_text.lower()
    if any(w in low for w in ("pain", "swollen", "bleeding", "emergency", "broken")):
        await execute_tool(
            db, call_sid, caller_phone, "escalate_urgent_case",
            {"patient_name": "Caller", "symptoms": user_text, "severity": "critical"},
        )
        return "I have alerted our on-call dentist right away about your pain, and they will call you back within five minutes."

    if "book" in low:
        slot_match = re.search(r"\b(09:00|10:30|12:00|14:00|15:30|17:00)\b", low)
        slot = slot_match.group(1) if slot_match else "10:30"
        when = "today" if "today" in low else "tomorrow"
        booked = await execute_tool(
            db, call_sid, caller_phone, "book_appointment",
            {"patient_name": "Demo Caller", "service": "cleaning", "date": when, "time_slot": slot},
        )
        if booked.get("ok"):
            await execute_tool(
                db, call_sid, caller_phone, "send_confirmation_message",
                {"message": f"Confirmed: Dental Cleaning on {booked['date']} at {booked['time_slot']}."},
            )
            return f"You are booked for a dental cleaning on {booked['date']} at {booked['time_slot']}, and I just sent your confirmation message."
        return booked.get("error", "That slot is unavailable — would you like another time?")

    if any(w in low for w in ("slot", "open", "available", "tomorrow", "today", "time")):
        when = "today" if "today" in low else "tomorrow"
        info = await execute_tool(db, call_sid, caller_phone, "list_available_slots", {"date": when})
        slots = ", ".join(info["available_slots"][:4]) or "none"
        return f"For {info['date']}, we have openings at {slots}. Which time works best for you?"

    return "I can check open appointment slots, book a cleaning or checkup, or flag an urgent dental issue. What day works best for you?"


async def generate_voice_reply(
    db: ClinicDB,
    call_sid: str,
    caller_phone: str,
    history: list[dict],
    user_text: str,
) -> str:
    """Run up to 3 tool-calling rounds and return a short spoken reply."""
    history.append({"role": "user", "content": user_text})
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        reply = await _fallback_reply(db, call_sid, caller_phone, user_text)
        history.append({"role": "assistant", "content": reply})
        return reply

    base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    messages = [{"role": "system", "content": build_system_prompt(caller_phone)}] + history[-16:]

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            for _ in range(3):
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": messages,
                        "tools": TOOLS_SCHEMA,
                        "tool_choice": "auto",
                        "temperature": 0.3,
                        "max_tokens": 180,
                    },
                )
                resp.raise_for_status()
                msg = resp.json()["choices"][0]["message"]
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    reply = (msg.get("content") or "Could you repeat that please?").strip()
                    history.append({"role": "assistant", "content": reply})
                    return reply

                messages.append(msg)
                for tc in tool_calls:
                    fn_name = tc["function"]["name"]
                    try:
                        fn_args = json.loads(tc["function"].get("arguments") or "{}")
                    except json.JSONDecodeError:
                        fn_args = {}
                    result = await execute_tool(db, call_sid, caller_phone, fn_name, fn_args)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(result),
                        }
                    )
    except Exception as exc:
        db.log_event(call_sid, caller_phone, "llm_fallback", {"error": f"{type(exc).__name__}: {exc}"})
        reply = await _fallback_reply(db, call_sid, caller_phone, user_text)
        history.append({"role": "assistant", "content": reply})
        return reply

    fallback = "Done — is there anything else I can help you with today?"
    history.append({"role": "assistant", "content": fallback})
    return fallback
