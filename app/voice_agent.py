"""Tool-calling Voice AI Receptionist agent for Twilio ConversationRelay.

Supports any OpenAI-compatible chat completions endpoint (Groq, OpenAI,
OpenRouter, Cerebras, Gemini) and keeps spoken responses concise (1-2 sentences)
for low-latency telephone turn-taking. Includes a deterministic fallback when
LLM_API_KEY is unset so automated tests and local demos run cleanly.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import date

import httpx

from app.clinic_db import ClinicDB, SERVICES
from app.languages import LANGUAGES, detect_language, normalize_language
from app.notifier import notify_on_call_dentist, send_confirmation_message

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
            "description": "Send a live SMS/WhatsApp booking confirmation to the caller right now during the call in the caller's active language.",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "switch_language",
            "description": "Switch the live Twilio ConversationRelay voice and speech recognizer mid-call to English (en), Arabic (ar), French (fr), or Russian (ru).",
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string",
                        "enum": ["en", "ar", "fr", "ru"],
                        "description": "Target language code: en, ar, fr, or ru",
                    }
                },
                "required": ["language"],
            },
        },
    },
]


TOOLS_SCHEMA_AUTO_LANG = [t for t in TOOLS_SCHEMA if t["function"]["name"] != "switch_language"]


def build_system_prompt(caller_phone: str, active_lang: str = "en", auto_lang: bool = False) -> str:
    clinic = os.getenv("CLINIC_NAME", "Smile Dental Clinic")
    city = os.getenv("CLINIC_CITY", "Almaty")
    lang_profile = normalize_language(active_lang)
    services_str = ", ".join(f"{v['label']} (${v['price_usd']})" for v in SERVICES.values())
    lang_rule = (
        "- Reply directly and fluently in the caller's active language (English, Arabic, French, or Russian). Language switching is handled automatically — NEVER waste a turn announcing that you switched languages; just answer their question immediately.\n"
        if auto_lang
        else "- Reply strictly in the caller's active language (English, Arabic, French, or Russian). If the caller asks to switch language (e.g. French, Arabic, Russian, English), call switch_language immediately and reply warmly in that new language.\n"
    )
    return (
        f"You are the live multilingual telephone AI receptionist for {clinic} in {city}. "
        f"Today's date is {date.today().isoformat()}. The caller's phone number is {caller_phone or 'unknown'}. "
        f"Current call voice language: {lang_profile.label} ({lang_profile.bcp47}).\n"
        f"Services & prices: {services_str}.\n"
        "VOICE RULES (CRITICAL — FOLLOW STRICTLY):\n"
        "- Listen carefully to the caller's LATEST message and answer ONLY what they actually just asked.\n"
        "- Speak naturally like a warm, attentive human receptionist in 1 to 2 short sentences. Never use markdown, bullet lists, or asterisks.\n"
        "- SPOKEN NUMBERS RULE (CRITICAL FOR TTS): Never write digital times (like '14:00' or '10:30'), ISO dates ('2026-12-17'), or currency symbols ('$180') in your spoken reply. ALWAYS spell out times, dates, and prices as natural spoken words in the caller's language! Examples: Arabic 'الساعة الثانية مساءً' and 'مئة وثمانون دولاراً'; Russian 'в два часа дня' and 'сто восемьдесят долларов'; French 'quatorze heures' and 'cent quatre-vingts dollars'; English 'two P M' and 'one hundred eighty dollars'.\n"
        f"{lang_rule}"
        "- If the caller says 'Hello?', 'Allô?', or 'Are you there?', simply reply warmly 'Yes, I'm right here! How can I help you?' in their active language — NEVER re-check or re-book an appointment they already booked.\n"
        "- Always call tools to check real slots before promising a time, and book the EXACT time slot the caller asked for once you have their name, service, date, and time. NEVER silently book a different time slot.\n"
        "- After booking, call send_confirmation_message ONCE with the confirmed date, time, and clinic name written in the caller's active language.\n"
        "- Once you have ALREADY booked an appointment or ALREADY escalated an urgent case during this call, do NOT call that tool a second time when the caller says 'okay', 'thanks', or asks a follow-up — just respond naturally.\n"
        "- If the caller mentions severe pain, swelling, bleeding, or a broken/knocked-out tooth, immediately call escalate_urgent_case ONCE (which alerts our on-call dentist via WhatsApp/SMS right away) and give brief calm first-aid reassurance."
    )


async def execute_tool(
    db: ClinicDB,
    call_sid: str,
    caller_phone: str,
    name: str,
    args: dict,
    session_state: dict | None = None,
) -> dict:
    active_lang = (session_state or {}).get("language", "en")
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
        patient_name = args.get("patient_name", "Caller")
        symptoms = args.get("symptoms", "Urgent dental pain")
        severity = args.get("severity", "high")
        already_alerted = bool((session_state or {}).get("urgent_alert_sent"))
        if already_alerted:
            res = {
                "ok": True,
                "already_escalated": True,
                "dentist_notified": "already_sent",
                "message": "On-call dentist was already alerted earlier on this call.",
            }
        else:
            if session_state is not None:
                session_state["urgent_alert_sent"] = True
            res = db.escalate_urgent_case(
                patient_name=patient_name,
                phone=caller_phone,
                symptoms=symptoms,
                severity=severity,
                language=active_lang,
                dentist_notified="dispatched_async",
            )
            alert_id = int(res["alert_id"])

            async def _bg_dentist_alert() -> None:
                try:
                    dentist_alert = await notify_on_call_dentist(
                        patient_name=patient_name,
                        caller_phone=caller_phone,
                        symptoms=symptoms,
                        severity=severity,
                        language=active_lang,
                    )
                    status_label = (
                        "sent_whatsapp"
                        if dentist_alert.get("whatsapp") == "sent"
                        else "sent_sms"
                        if dentist_alert.get("sms") == "sent"
                        else "logged_only"
                    )
                    db.update_urgent_alert_status(alert_id, status_label)
                except Exception:
                    db.update_urgent_alert_status(alert_id, "logged_only")

            asyncio.create_task(_bg_dentist_alert())
            res["dentist_notified"] = "dispatched_async"
    elif name == "send_confirmation_message":
        if (session_state or {}).get("confirmation_sent"):
            res = {"ok": True, "already_sent": True, "sms": "skipped", "whatsapp": "skipped"}
        else:
            if session_state is not None:
                session_state["confirmation_sent"] = True
            msg_text = args.get("message", "")
            asyncio.create_task(send_confirmation_message(caller_phone, msg_text))
            res = {"ok": True, "dispatched_async": True, "phone": caller_phone}
    elif name == "switch_language":
        target = normalize_language(args.get("language"))
        prev = normalize_language(active_lang)
        if session_state is not None:
            session_state["language"] = target.key
            if target.key != prev.key:
                session_state["language_changed"] = True
                session_state["switched_from"] = prev.key
        if target.key != prev.key:
            db.log_event(
                call_sid,
                caller_phone,
                "language_switched",
                {
                    "from": prev.key,
                    "to": target.key,
                    "ttsLanguage": target.bcp47,
                    "transcriptionLanguage": target.bcp47,
                    "voice": target.voice,
                },
            )
        res = {
            "ok": True,
            "language": target.key,
            "ttsLanguage": target.bcp47,
            "transcriptionLanguage": target.bcp47,
            "voice": target.voice,
        }
    else:
        res = {"ok": False, "error": f"Unknown tool: {name}"}

    db.log_event(call_sid, caller_phone, "tool_call", {"tool": name, "args": args, "result": res})
    return res


async def _fallback_reply(
    db: ClinicDB,
    call_sid: str,
    caller_phone: str,
    user_text: str,
    session_state: dict | None = None,
) -> str:
    """Deterministic multilingual fallback when LLM_API_KEY is not configured (local testing/CI)."""
    low = user_text.lower()
    lang = (session_state or {}).get("language", "en")
    clinic = os.getenv("CLINIC_NAME", "Smile Dental Clinic")

    urgent_words = (
        "pain", "swollen", "bleeding", "emergency", "broken",
        "douleur", "urgence", "saigne", "cassé", "gonflé",
        "боль", "опух", "кровь", "экстрен", "сломал",
        "ألم", "نزيف", "طوارئ", "مكسور", "تورم",
    )
    if any(w in low for w in urgent_words):
        await execute_tool(
            db, call_sid, caller_phone, "escalate_urgent_case",
            {"patient_name": "Caller", "symptoms": user_text, "severity": "critical"},
            session_state=session_state,
        )
        replies = {
            "fr": "J'ai alerté notre dentiste de garde immédiatement pour votre urgence, il vous rappellera dans cinq minutes.",
            "ru": "Я немедленно оповестил дежурного стоматолога о вашей боли, вам перезвонят в течение пяти минут.",
            "ar": "لقد أبلغت طبيب الأسنان المناوب فوراً بحالتك الطارئة، وسيتصل بك خلال خمس دقائق.",
            "en": "I have alerted our on-call dentist right away about your pain, and they will call you back within five minutes.",
        }
        return replies.get(lang, replies["en"])

    book_words = ("book ", "réserver", "reserver", "записать", "запишите", "запиши", "احجز")
    if any(w in low for w in book_words):
        slot_match = re.search(r"\b(09:00|10:30|12:00|14:00|15:30|17:00)\b", low)
        slot = slot_match.group(1) if slot_match else "10:30"
        when = "today" if any(w in low for w in ("today", "aujourd", "сегодня", "اليوم")) else "tomorrow"
        booked = await execute_tool(
            db, call_sid, caller_phone, "book_appointment",
            {"patient_name": "Demo Caller", "service": "cleaning", "date": when, "time_slot": slot},
            session_state=session_state,
        )
        if booked.get("ok"):
            confirm_msgs = {
                "fr": f"Confirmé : Nettoyage dentaire chez {clinic} le {booked['date']} à {booked['time_slot']}.",
                "ru": f"Подтверждено: чистка зубов в {clinic} {booked['date']} в {booked['time_slot']}.",
                "ar": f"تم التأكيد: موعد تنظيف الأسنان في {clinic} بتاريخ {booked['date']} الساعة {booked['time_slot']}.",
                "en": f"Confirmed: Dental Cleaning at {clinic} on {booked['date']} at {booked['time_slot']}.",
            }
            await execute_tool(
                db, call_sid, caller_phone, "send_confirmation_message",
                {"message": confirm_msgs.get(lang, confirm_msgs["en"])},
                session_state=session_state,
            )
            spoken = {
                "fr": f"Votre rendez-vous de nettoyage est confirmé le {booked['date']} à {booked['time_slot']}, et je viens de vous envoyer la confirmation.",
                "ru": f"Вы записаны на чистку зубов на {booked['date']} в {booked['time_slot']}, подтверждение уже отправлено.",
                "ar": f"تم حجز موعد تنظيف الأسنان لك بتاريخ {booked['date']} الساعة {booked['time_slot']}، وأرسلت لك رسالة التأكيد الآن.",
                "en": f"You are booked for a dental cleaning on {booked['date']} at {booked['time_slot']}, and I just sent your confirmation message.",
            }
            return spoken.get(lang, spoken["en"])
        return booked.get("error", "That slot is unavailable — would you like another time?")

    slot_words = ("slot", "open", "available", "tomorrow", "today", "time", "demain", "disponible", "завтра", "свобод", "غدا", "متاح")
    if any(w in low for w in slot_words):
        when = "today" if any(w in low for w in ("today", "aujourd", "сегодня", "اليوم")) else "tomorrow"
        info = await execute_tool(
            db, call_sid, caller_phone, "list_available_slots", {"date": when}, session_state=session_state
        )
        slots = ", ".join(info["available_slots"][:4]) or "none"
        spoken = {
            "fr": f"Pour le {info['date']}, nous avons des créneaux à {slots}. Quelle heure vous convient le mieux ?",
            "ru": f"На {info['date']} свободны слоты: {slots}. Какое время вам удобно?",
            "ar": f"لدينا مواعيد متاحة بتاريخ {info['date']} في الأوقات التالية: {slots}. أي وقت يناسبك؟",
            "en": f"For {info['date']}, we have openings at {slots}. Which time works best for you?",
        }
        return spoken.get(lang, spoken["en"])

    greetings = {
        "fr": "Bien sûr, nous continuons en français. Souhaitez-vous vérifier nos disponibilités ou réserver un rendez-vous ?",
        "ru": "Конечно, продолжаем на русском. Подсказать свободные слоты или записать вас на приём?",
        "ar": "بكل سرور، سنتحدث بالعربية الآن. هل ترغب في معرفة المواعيد المتاحة أو حجز موعد؟",
        "en": "I can check open appointment slots, book a cleaning or checkup, or flag an urgent dental issue. What day works best for you?",
    }
    return greetings.get(lang, greetings["en"])


def _build_llm_candidates() -> list[tuple[str, str, str, dict]]:
    """Return ordered list of (base_url, api_key, model, extra_params) with automatic failover."""
    candidates: list[tuple[str, str, str, dict]] = []
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        gem_base = "https://generativelanguage.googleapis.com/v1beta/openai"
        gem_model = os.getenv("GEMINI_VOICE_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"
        candidates.append((gem_base, gemini_key, gem_model, {"reasoning_effort": "none"}))

    groq_key = os.getenv("LLM_API_KEY", "").strip()
    if groq_key:
        groq_base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        primary = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
        for m in (primary, "openai/gpt-oss-20b", "llama-3.1-8b-instant"):
            if not any(c[2] == m and c[0] == groq_base for c in candidates):
                extra = {"reasoning_effort": "low"} if "gpt-oss" in m else {}
                candidates.append((groq_base, groq_key, m, extra))
    return candidates


async def _run_llm_turn(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    extra: dict,
    messages: list[dict],
    db: ClinicDB,
    call_sid: str,
    caller_phone: str,
    state: dict,
    tools_schema: list[dict],
) -> str | None:
    local_msgs = list(messages)
    for _ in range(5):
        payload: dict = {
            "model": model,
            "messages": local_msgs,
            "tools": tools_schema,
            "tool_choice": "auto",
            "temperature": 0.2,
            "max_tokens": 1024,
        }
        payload.update(extra)
        resp = await client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=5.5,
        )
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            content = (msg.get("content") or "").strip()
            return content or None

        local_msgs.append(msg)
        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            try:
                fn_args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                fn_args = {}
            result = await execute_tool(
                db, call_sid, caller_phone, fn_name, fn_args, session_state=state
            )
            local_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(result),
                }
            )
    return None


_SHARED_LLM_CLIENT: httpx.AsyncClient | None = None


def _get_llm_client() -> httpx.AsyncClient:
    global _SHARED_LLM_CLIENT
    if _SHARED_LLM_CLIENT is None or _SHARED_LLM_CLIENT.is_closed:
        _SHARED_LLM_CLIENT = httpx.AsyncClient(timeout=18.0)
    return _SHARED_LLM_CLIENT


async def generate_voice_reply(
    db: ClinicDB,
    call_sid: str,
    caller_phone: str,
    history: list[dict],
    user_text: str,
    session_state: dict | None = None,
) -> str:
    """Run tool-calling voice turn with automatic multi-provider LLM failover (Gemini -> Groq)."""
    state = session_state if session_state is not None else {"language": "en"}
    state["language_changed"] = False

    prev_lang = normalize_language(state.get("language", "en"))
    detected = detect_language(user_text, prev_lang.key)
    if detected.key != prev_lang.key:
        state["language"] = detected.key
        state["language_changed"] = True
        state["switched_from"] = prev_lang.key
        db.log_event(
            call_sid,
            caller_phone,
            "language_switched",
            {
                "from": prev_lang.key,
                "to": detected.key,
                "ttsLanguage": detected.bcp47,
                "transcriptionLanguage": detected.bcp47,
                "voice": detected.voice,
            },
        )

    # Merge consecutive user messages (can happen if a previous turn was cancelled mid-barge-in)
    if history and history[-1].get("role") == "user":
        history[-1]["content"] = f"{history[-1]['content']} {user_text}".strip()
    else:
        history.append({"role": "user", "content": user_text})

    candidates = _build_llm_candidates()
    if not candidates:
        reply = await _fallback_reply(db, call_sid, caller_phone, user_text, session_state=state)
        history.append({"role": "assistant", "content": reply})
        return reply

    auto_lang = bool(state.get("auto_lang"))
    tools_schema = TOOLS_SCHEMA_AUTO_LANG if auto_lang else TOOLS_SCHEMA
    messages = [
        {"role": "system", "content": build_system_prompt(caller_phone, state.get("language", "en"), auto_lang=auto_lang)}
    ] + history[-10:]
    last_error = ""

    client = _get_llm_client()
    for base_url, api_key, model, extra in candidates:
        try:
            content = await _run_llm_turn(
                client, base_url, api_key, model, extra, messages, db, call_sid, caller_phone, state, tools_schema
            )
            if content:
                history.append({"role": "assistant", "content": content})
                return content
        except Exception as exc:
            last_error = f"{model}: {type(exc).__name__}: {exc}"
            db.log_event(call_sid, caller_phone, "llm_failover", {"model": model, "error": last_error[:240]})
            continue

    db.log_event(call_sid, caller_phone, "llm_fallback", {"error": last_error[:240] or "empty_response"})
    reply = await _fallback_reply(db, call_sid, caller_phone, user_text, session_state=state)
    history.append({"role": "assistant", "content": reply})
    return reply
