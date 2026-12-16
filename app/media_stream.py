"""Real-time Twilio Media Streams voice engine with automatic 4-language Whisper STT + ElevenLabs streaming TTS.

Pipeline per caller utterance:
  Twilio 8kHz u-law WebSocket -> Pure-Python G.711 VAD & instant barge-in (`clear`)
  -> Groq `whisper-large-v3-turbo` (automatic EN/FR/AR/RU detection on every turn)
  -> Groq tool-calling agent (SQLite booking + WhatsApp/SMS + urgent dentist alert)
  -> ElevenLabs `eleven_flash_v2_5` streaming native `ulaw_8000` -> Twilio WebSocket
"""

from __future__ import annotations

import asyncio
import base64
import io
import math
import os
import struct
import wave
from collections import deque
from contextlib import suppress

import httpx
from fastapi import WebSocket, WebSocketDisconnect

from app.clinic_db import ClinicDB
from app.languages import detect_language, normalize_language, voice_id_for_language
from app.voice_agent import generate_voice_reply

_SHARED_AUDIO_CLIENT: httpx.AsyncClient | None = None


def _get_audio_client() -> httpx.AsyncClient:
    global _SHARED_AUDIO_CLIENT
    if _SHARED_AUDIO_CLIENT is None or _SHARED_AUDIO_CLIENT.is_closed:
        _SHARED_AUDIO_CLIENT = httpx.AsyncClient(timeout=22.0)
    return _SHARED_AUDIO_CLIENT

# Standard ITU-T G.711 u-law -> 16-bit linear PCM lookup table (zero native deps)
def _build_ulaw_table() -> list[int]:
    table: list[int] = []
    for byte in range(256):
        val = ~byte & 0xFF
        sign = val & 0x80
        exponent = (val >> 4) & 0x07
        mantissa = val & 0x0F
        sample = ((mantissa << 3) + 0x84) << exponent
        sample -= 0x84
        table.append(-sample if sign else sample)
    return table


_ULAW_TO_PCM = _build_ulaw_table()
_GREETING_CACHE: dict[str, bytes] = {}

_WHISPER_LANG_MAP: dict[str, str] = {
    "english": "en",
    "en": "en",
    "french": "fr",
    "fr": "fr",
    "arabic": "ar",
    "ar": "ar",
    "russian": "ru",
    "ru": "ru",
}

_HALLUCINATIONS = {
    "thank you.",
    "thank you",
    "thanks for watching.",
    "thanks for watching!",
    "you",
    "bye.",
    "...",
    ".",
    "sous-titres réalisés para la communauté d'amara.org",
    "merci d'avoir regardé",
    "merci.",
    "продолжение следует...",
    "субтитры сделал dimatorzok",
    "спасибо за просмотр!",
    "اشتركوا في القناة",
}


def ulaw_to_pcm16(ulaw_bytes: bytes) -> bytes:
    """Decode 8kHz G.711 u-law bytes into 16-bit signed little-endian PCM."""
    samples = [_ULAW_TO_PCM[b] for b in ulaw_bytes]
    return struct.pack(f"<{len(samples)}h", *samples)


def frame_rms_ulaw(ulaw_bytes: bytes) -> float:
    """Compute RMS amplitude (0..32768) of a u-law audio frame."""
    if not ulaw_bytes:
        return 0.0
    total = 0.0
    for b in ulaw_bytes:
        s = _ULAW_TO_PCM[b]
        total += s * s
    return math.sqrt(total / len(ulaw_bytes))


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


async def transcribe_groq_whisper(ulaw_chunks: list[bytes]) -> tuple[str, str]:
    """Transcribe 8kHz u-law audio with Groq whisper-large-v3-turbo using automatic language detection."""
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key or not ulaw_chunks:
        return "", ""

    pcm = ulaw_to_pcm16(b"".join(ulaw_chunks))
    wav_data = pcm16_to_wav_bytes(pcm, sample_rate=8000)
    base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")

    client = _get_audio_client()
    resp = await client.post(
        f"{base_url}/audio/transcriptions",
        headers={"Authorization": f"Bearer {api_key}"},
        data={
            "model": "whisper-large-v3-turbo",
            "response_format": "verbose_json",
            "temperature": "0",
        },
        files={"file": ("caller.wav", wav_data, "audio/wav")},
    )
    resp.raise_for_status()
    data = resp.json()

    text = (data.get("text") or "").strip()
    if not text or text.lower() in _HALLUCINATIONS:
        return "", ""

    segments = data.get("segments") or []
    if segments:
        avg_no_speech = sum(float(s.get("no_speech_prob", 0.0)) for s in segments) / len(segments)
        if avg_no_speech > 0.72:
            return "", ""

    whisper_lang_raw = str(data.get("language") or "").strip().lower()
    mapped = _WHISPER_LANG_MAP.get(whisper_lang_raw, "")
    return text, mapped


async def synthesize_elevenlabs_ulaw(text: str, language: str = "en") -> bytes:
    """Fetch complete 8kHz u-law bytes from ElevenLabs flash_v2_5 using a native voice + language_code."""
    api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    lang_code = (language or "en").strip().lower()[:2]
    voice_id = voice_id_for_language(lang_code)
    model_id = os.getenv("ELEVENLABS_STREAM_MODEL", "eleven_flash_v2_5").strip() or "eleven_flash_v2_5"
    if not api_key or not text.strip():
        return b""

    client = _get_audio_client()
    r = await client.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream?output_format=ulaw_8000&optimize_streaming_latency=4",
        headers={"xi-api-key": api_key, "Content-Type": "application/json"},
        json={
            "text": text,
            "model_id": model_id,
            "language_code": lang_code,
            "voice_settings": {"stability": 0.55, "similarity_boost": 0.78},
        },
    )
    r.raise_for_status()
    return r.content


async def stream_ulaw_to_twilio(
    ws: WebSocket,
    stream_sid: str,
    ulaw_bytes: bytes,
    mark_name: str,
) -> None:
    """Send raw 8kHz u-law bytes in clean 160-byte (20ms) Twilio Media Streams frames."""
    chunk_size = 640  # 80ms bursts keep WebSocket framing fast while Twilio buffers smoothly
    for offset in range(0, len(ulaw_bytes), chunk_size):
        chunk = ulaw_bytes[offset : offset + chunk_size]
        payload = base64.b64encode(chunk).decode("ascii")
        await ws.send_json(
            {"event": "media", "streamSid": stream_sid, "media": {"payload": payload}}
        )
    await ws.send_json(
        {"event": "mark", "streamSid": stream_sid, "mark": {"name": mark_name}}
    )


async def stream_elevenlabs_to_twilio(
    ws: WebSocket,
    stream_sid: str,
    text: str,
    mark_name: str,
    language: str = "en",
) -> None:
    """Stream native-voice ElevenLabs flash_v2_5 ulaw_8000 bytes directly to Twilio as they arrive."""
    api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    lang_code = (language or "en").strip().lower()[:2]
    voice_id = voice_id_for_language(lang_code)
    model_id = os.getenv("ELEVENLABS_STREAM_MODEL", "eleven_flash_v2_5").strip() or "eleven_flash_v2_5"
    if not api_key or not text.strip():
        return

    url = (
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream"
        "?output_format=ulaw_8000&optimize_streaming_latency=4"
    )
    client = _get_audio_client()
    async with client.stream(
        "POST",
        url,
        headers={"xi-api-key": api_key, "Content-Type": "application/json"},
        json={
            "text": text,
            "model_id": model_id,
            "language_code": lang_code,
            "voice_settings": {"stability": 0.55, "similarity_boost": 0.78},
        },
    ) as resp:
        resp.raise_for_status()
        buf = bytearray()
        async for raw in resp.aiter_bytes():
            if not raw:
                continue
            buf.extend(raw)
            while len(buf) >= 320:
                chunk = bytes(buf[:320])
                del buf[:320]
                await ws.send_json(
                    {
                        "event": "media",
                        "streamSid": stream_sid,
                        "media": {"payload": base64.b64encode(chunk).decode("ascii")},
                    }
                )
        if buf:
            await ws.send_json(
                {
                    "event": "media",
                    "streamSid": stream_sid,
                    "media": {"payload": base64.b64encode(bytes(buf)).decode("ascii")},
                }
            )
    await ws.send_json(
        {"event": "mark", "streamSid": stream_sid, "mark": {"name": mark_name}}
    )


async def handle_media_stream_ws(ws: WebSocket, db: ClinicDB) -> None:
    """Full-duplex Twilio Media Streams handler with automatic 4-language detection & instant barge-in."""
    await ws.accept()
    stream_sid = ""
    call_sid = "unknown"
    caller_phone = ""
    history: list[dict] = []
    session_state: dict = {"language": "en", "auto_lang": True}

    # Audio / VAD state (20ms per inbound Twilio media packet)
    preroll: deque[bytes] = deque(maxlen=12)  # 240ms pre-roll
    speech_buf: list[bytes] = []
    in_speech = False
    voiced_frames = 0
    silence_frames = 0
    barge_frames = 0
    barge_buf: list[bytes] = []

    is_speaking = False
    pending_mark = ""
    mark_counter = 0
    active_task: asyncio.Task | None = None

    SPEECH_RMS_THRESHOLD = 420.0
    BARGE_RMS_THRESHOLD = 950.0
    BARGE_TRIGGER_FRAMES = 9      # ~180ms sustained human voice to trigger barge-in
    MIN_VOICED_FRAMES = 14        # ~280ms minimum real utterance
    SILENCE_END_FRAMES = 28       # ~560ms silence -> avoids splitting mid-sentence pauses
    MAX_SPEECH_FRAMES = 700       # ~14s safety cap

    async def _speak_text(text: str, language: str = "en", use_cache: bool = False) -> None:
        nonlocal is_speaking, pending_mark, mark_counter
        if not stream_sid or not text.strip():
            return
        mark_counter += 1
        mark_name = f"agent_done_{mark_counter}"
        pending_mark = mark_name
        is_speaking = True
        try:
            if use_cache:
                cache_key = f"{language}:{text}"
                cached = _GREETING_CACHE.get(cache_key)
                if not cached:
                    cached = await synthesize_elevenlabs_ulaw(text, language=language)
                    if cached:
                        _GREETING_CACHE[cache_key] = cached
                if cached:
                    await stream_ulaw_to_twilio(ws, stream_sid, cached, mark_name)
                else:
                    is_speaking = False
            else:
                await stream_elevenlabs_to_twilio(ws, stream_sid, text, mark_name, language=language)
        except asyncio.CancelledError:
            is_speaking = False
            raise
        except Exception as exc:
            is_speaking = False
            db.log_event(call_sid, caller_phone, "tts_error", {"error": f"{type(exc).__name__}: {exc}"})

    async def _process_utterance(chunks: list[bytes]) -> None:
        try:
            text, whisper_lang = await transcribe_groq_whisper(chunks)
            if not text:
                return

            prev_lang = session_state.get("language", "en")
            # Combine Whisper auto-detected language with script/explicit detector
            script_profile = detect_language(text, whisper_lang or prev_lang)
            target_key = script_profile.key
            if target_key != prev_lang:
                target_profile = normalize_language(target_key)
                session_state["language"] = target_key
                db.log_event(
                    call_sid,
                    caller_phone,
                    "language_switched",
                    {
                        "from": prev_lang,
                        "to": target_key,
                        "ttsLanguage": target_profile.bcp47,
                        "transcriptionLanguage": "whisper-auto-99",
                        "voice": target_profile.voice,
                        "source": "whisper_large_v3_turbo",
                    },
                )

            db.log_event(
                call_sid,
                caller_phone,
                "caller_speech",
                {"text": text, "detected_lang": target_key, "whisper_lang": whisper_lang},
            )
            reply = await generate_voice_reply(
                db, call_sid, caller_phone, history, text, session_state=session_state
            )
            active_lang = session_state.get("language", target_key)
            db.log_event(
                call_sid,
                caller_phone,
                "agent_speech",
                {"text": reply, "language": active_lang, "voice_id": voice_id_for_language(active_lang)},
            )
            await _speak_text(reply, language=active_lang, use_cache=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            db.log_event(call_sid, caller_phone, "stt_error", {"error": f"{type(exc).__name__}: {exc}"})

    try:
        while True:
            data = await ws.receive_json()
            ev = data.get("event", "")

            if ev == "start":
                start_info = data.get("start") or {}
                stream_sid = start_info.get("streamSid") or data.get("streamSid") or ""
                call_sid = start_info.get("callSid") or "call_stream"
                custom = start_info.get("customParameters") or {}
                caller_phone = str(custom.get("callerPhone") or "").strip()
                if caller_phone.startswith("client:"):
                    caller_phone = ""
                db.log_event(
                    call_sid,
                    caller_phone,
                    "call_started",
                    {"streamSid": stream_sid, "engine": "media_streams_whisper_v3_turbo", "language": "en"},
                )
                clinic = os.getenv("CLINIC_NAME", "Smile Dental Clinic")
                greeting = (
                    f"Hello! Thanks for calling {clinic}. "
                    "Speak English, French, Arabic, or Russian naturally at any time — how can I help you today?"
                )
                db.log_event(call_sid, caller_phone, "agent_speech", {"text": greeting, "language": "en"})
                active_task = asyncio.create_task(_speak_text(greeting, language="en", use_cache=True))

            elif ev == "mark":
                mark_name = (data.get("mark") or {}).get("name", "")
                if mark_name and mark_name == pending_mark:
                    is_speaking = False
                    pending_mark = ""

            elif ev == "media":
                media = data.get("media") or {}
                if media.get("track") not in (None, "", "inbound"):
                    continue
                payload_b64 = media.get("payload") or ""
                if not payload_b64:
                    continue
                frame = base64.b64decode(payload_b64)
                rms = frame_rms_ulaw(frame)

                if is_speaking:
                    if rms >= BARGE_RMS_THRESHOLD:
                        barge_frames += 1
                        barge_buf.append(frame)
                        if barge_frames >= BARGE_TRIGGER_FRAMES:
                            # Instant hardware barge-in!
                            is_speaking = False
                            pending_mark = ""
                            if active_task and not active_task.done():
                                active_task.cancel()
                                with suppress(asyncio.CancelledError):
                                    await active_task
                            if stream_sid:
                                await ws.send_json({"event": "clear", "streamSid": stream_sid})
                            db.log_event(
                                call_sid,
                                caller_phone,
                                "barge_in_interrupt",
                                {"rms": round(rms, 1), "frames": barge_frames},
                            )
                            speech_buf = list(preroll) + barge_buf
                            in_speech = True
                            voiced_frames = barge_frames
                            silence_frames = 0
                            barge_frames = 0
                            barge_buf = []
                    else:
                        barge_frames = 0
                        barge_buf = []
                        preroll.append(frame)
                    continue

                if not in_speech:
                    preroll.append(frame)
                    if rms >= SPEECH_RMS_THRESHOLD:
                        in_speech = True
                        speech_buf = list(preroll)
                        voiced_frames = 1
                        silence_frames = 0
                else:
                    speech_buf.append(frame)
                    if rms >= SPEECH_RMS_THRESHOLD:
                        voiced_frames += 1
                        silence_frames = 0
                    else:
                        silence_frames += 1

                    if silence_frames >= SILENCE_END_FRAMES or len(speech_buf) >= MAX_SPEECH_FRAMES:
                        captured = speech_buf
                        enough_voice = voiced_frames >= MIN_VOICED_FRAMES
                        in_speech = False
                        speech_buf = []
                        voiced_frames = 0
                        silence_frames = 0
                        if enough_voice:
                            if active_task and not active_task.done():
                                active_task.cancel()
                                with suppress(asyncio.CancelledError):
                                    await active_task
                            active_task = asyncio.create_task(_process_utterance(captured))

            elif ev == "stop":
                break

    except WebSocketDisconnect:
        pass
    finally:
        if active_task and not active_task.done():
            active_task.cancel()
            with suppress(asyncio.CancelledError):
                await active_task
        db.log_event(
            call_sid,
            caller_phone,
            "call_ended",
            {"turns": len(history), "final_language": session_state.get("language", "en")},
        )
