"""Multilingual voice & transcription profiles for Twilio ConversationRelay (EN, AR, FR, RU)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

# Alex's exact ElevenLabs v4 Turbo multilingual voice from Nexora AI (natural EN/FR/AR/RU in one voice)
DEFAULT_ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "iP95p4xoKVk53GoZ742B").strip() or "iP95p4xoKVk53GoZ742B"
DEFAULT_ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "v4").strip() or "v4"
ELEVENLABS_VOICE_SPEC = f"{DEFAULT_ELEVENLABS_VOICE_ID}-{DEFAULT_ELEVENLABS_MODEL}"

# Use ONE consistent multilingual receptionist voice across EN/FR/AR/RU (with native language_code per turn)
# so callers always hear the exact same person switching languages seamlessly.
NATIVE_ELEVENLABS_VOICES: dict[str, str] = {
    "en": os.getenv("ELEVENLABS_VOICE_EN", DEFAULT_ELEVENLABS_VOICE_ID).strip() or DEFAULT_ELEVENLABS_VOICE_ID,
    "fr": os.getenv("ELEVENLABS_VOICE_FR", DEFAULT_ELEVENLABS_VOICE_ID).strip() or DEFAULT_ELEVENLABS_VOICE_ID,
    "ar": os.getenv("ELEVENLABS_VOICE_AR", DEFAULT_ELEVENLABS_VOICE_ID).strip() or DEFAULT_ELEVENLABS_VOICE_ID,
    "ru": os.getenv("ELEVENLABS_VOICE_RU", DEFAULT_ELEVENLABS_VOICE_ID).strip() or DEFAULT_ELEVENLABS_VOICE_ID,
}


def voice_id_for_language(lang_key: str) -> str:
    return NATIVE_ELEVENLABS_VOICES.get((lang_key or "en").strip().lower(), NATIVE_ELEVENLABS_VOICES["en"])


@dataclass(frozen=True)
class LanguageProfile:
    key: str
    bcp47: str
    label: str
    native_name: str
    tts_provider: str
    voice: str
    transcription_provider: str
    speech_model: str | None = None


LANGUAGES: dict[str, LanguageProfile] = {
    "en": LanguageProfile(
        key="en",
        bcp47="en-US",
        label="English",
        native_name="English",
        tts_provider="ElevenLabs",
        voice=ELEVENLABS_VOICE_SPEC,
        transcription_provider="Google",
        speech_model="long",
    ),
    "fr": LanguageProfile(
        key="fr",
        bcp47="fr-FR",
        label="French",
        native_name="Français",
        tts_provider="ElevenLabs",
        voice=ELEVENLABS_VOICE_SPEC,
        transcription_provider="Google",
        speech_model="long",
    ),
    "ru": LanguageProfile(
        key="ru",
        bcp47="ru-RU",
        label="Russian",
        native_name="Русский",
        tts_provider="ElevenLabs",
        voice=ELEVENLABS_VOICE_SPEC,
        transcription_provider="Google",
        speech_model="long",
    ),
    "ar": LanguageProfile(
        key="ar",
        bcp47="ar-SA",
        label="Arabic",
        native_name="العربية",
        tts_provider="ElevenLabs",
        voice=ELEVENLABS_VOICE_SPEC,
        transcription_provider="Google",
        speech_model="long",
    ),
}

_ALIASES: dict[str, str] = {
    "en": "en",
    "en-us": "en",
    "english": "en",
    "anglais": "en",
    "английский": "en",
    "fr": "fr",
    "fr-fr": "fr",
    "french": "fr",
    "français": "fr",
    "francais": "fr",
    "французский": "fr",
    "ru": "ru",
    "ru-ru": "ru",
    "russian": "ru",
    "русский": "ru",
    "russe": "ru",
    "ar": "ar",
    "ar-sa": "ar",
    "ar-xa": "ar",
    "arabic": "ar",
    "arabe": "ar",
    "арабский": "ar",
    "العربية": "ar",
    "عربي": "ar",
}

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
_FRENCH_HINTS = (
    "bonjour",
    "bonsoir",
    "merci",
    "rendez-vous",
    "rendez vous",
    "français",
    "francais",
    "parler français",
    "parlez français",
    "je voudrais",
    "j'ai mal",
    "dentiste",
    "demain",
    "nettoyage",
    "urgence",
    "douleur",
    "saigne",
)
_EXPLICIT_SWITCH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ar", re.compile(r"\b(arabic|arabe|in arabic|speak arabic|parlons arabe|арабск|بالعربية|عربي|عربية)\b", re.I)),
    ("fr", re.compile(r"\b(french|français|francais|en français|speak french|parlons français|французск|فرنسي|الفرنسية)\b", re.I)),
    ("ru", re.compile(r"\b(russian|russe|in russian|speak russian|по-русски|на русском|русский|روسي|الروسية)\b", re.I)),
    ("en", re.compile(r"\b(speak english|in english|switch to english|en anglais|по-английски|إنجليزي|انجليزي|الإنجليزية)\b", re.I)),
]


def normalize_language(raw: str | None) -> LanguageProfile:
    key = _ALIASES.get((raw or "").strip().lower(), "en")
    return LANGUAGES[key]


def detect_language(text: str, current: str = "en") -> LanguageProfile:
    """Detect requested or spoken language from caller transcript."""
    cleaned = (text or "").strip()
    if not cleaned:
        return normalize_language(current)

    for code, pat in _EXPLICIT_SWITCH_PATTERNS:
        if pat.search(cleaned):
            return LANGUAGES[code]

    if _ARABIC_RE.search(cleaned):
        return LANGUAGES["ar"]
    if _CYRILLIC_RE.search(cleaned):
        return LANGUAGES["ru"]

    low = cleaned.lower()
    if any(hint in low for hint in _FRENCH_HINTS):
        return LANGUAGES["fr"]

    return normalize_language(current)


def render_twiml_language_tags() -> str:
    """Render nested <Language ... /> elements for Twilio <ConversationRelay>."""
    lines: list[str] = []
    for profile in LANGUAGES.values():
        attrs = [
            f'code="{profile.bcp47}"',
            f'ttsProvider="{profile.tts_provider}"',
            f'voice="{profile.voice}"',
            f'transcriptionProvider="{profile.transcription_provider}"',
        ]
        if profile.speech_model:
            attrs.append(f'speechModel="{profile.speech_model}"')
        lines.append(f"      <Language {' '.join(attrs)} />")
    return "\n".join(lines)
