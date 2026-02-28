from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DISCORD_PLACEHOLDERS = {
    "",
    "DISCORD_TOKEN_PLACEHOLDER",
    "replace-with-discord-bot-token",
    "changeme",
}


@dataclass(frozen=True)
class Settings:
    discord_token: str
    discord_message_content_intent: bool
    voice_response_to_text_channel: bool

    persona_system_prompt: str
    persona_baseline_path: Path

    # PersonaPlex full-duplex voice backbone
    personaplex_endpoint: str
    personaplex_voice_prompt: str

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()

        settings = cls(
            discord_token=os.getenv("DISCORD_TOKEN", "DISCORD_TOKEN_PLACEHOLDER"),
            discord_message_content_intent=_as_bool(os.getenv("DISCORD_MESSAGE_CONTENT_INTENT", "0")),
            voice_response_to_text_channel=_as_bool(os.getenv("VOICE_RESPONSE_TO_TEXT_CHANNEL", "1")),
            persona_system_prompt=os.getenv(
                "PERSONA_SYSTEM_PROMPT",
                "You are concise, helpful, and safety-conscious.",
            ),
            persona_baseline_path=Path(os.getenv("PERSONA_BASELINE_PATH", "/app/persona_baseline.txt")),
            personaplex_endpoint=os.getenv("PERSONAPLEX_ENDPOINT", "ws://personaplex:8998").rstrip("/"),
            personaplex_voice_prompt=os.getenv("PERSONAPLEX_VOICE_PROMPT", "NATM1.pt"),
        )
        settings.validate_strict()
        return settings

    def validate_strict(self) -> None:
        pass  # No strict checks needed for PersonaPlex-only mode.

    def ensure_runtime_discord_token(self) -> None:
        if self.discord_token in DISCORD_PLACEHOLDERS:
            raise ValueError("Invalid DISCORD_TOKEN for runtime. Replace DISCORD_TOKEN_PLACEHOLDER with a real token.")


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}
