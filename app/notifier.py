"""Mid-call SMS (Twilio REST) and optional WhatsApp (WAHA) confirmation sender."""

from __future__ import annotations

import os
import httpx


async def send_confirmation_message(phone: str, text: str) -> dict:
    """Send a live booking confirmation via Twilio SMS and/or self-hosted WAHA WhatsApp."""
    results: dict[str, object] = {"phone": phone, "sms": "skipped", "whatsapp": "skipped"}

    sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
    token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    from_num = os.getenv("TWILIO_PHONE_NUMBER", "").strip()
    if sid and token and from_num and phone and phone.startswith("+"):
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.post(
                    f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                    auth=(sid, token),
                    data={"From": from_num, "To": phone, "Body": text},
                )
            results["sms"] = "sent" if r.status_code in (200, 201) else f"error_{r.status_code}"
        except Exception as exc:
            results["sms"] = f"error:{type(exc).__name__}"

    waha_url = os.getenv("WAHA_LOCAL_URL", "").strip().rstrip("/")
    waha_key = os.getenv("WAHA_API_KEY", "").strip()
    waha_session = os.getenv("WAHA_SESSION", "default").strip()
    digits = "".join(ch for ch in (phone or "") if ch.isdigit())
    if waha_url and len(digits) >= 9:
        headers = {"Content-Type": "application/json"}
        if waha_key:
            headers["X-Api-Key"] = waha_key
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                r = await client.post(
                    f"{waha_url}/api/sendText",
                    headers=headers,
                    json={"session": waha_session, "chatId": f"{digits}@c.us", "text": text},
                )
            results["whatsapp"] = "sent" if r.status_code in (200, 201) else f"error_{r.status_code}"
        except Exception as exc:
            results["whatsapp"] = f"error:{type(exc).__name__}"

    results["ok"] = True
    return results
