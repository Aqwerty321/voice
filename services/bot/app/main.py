from __future__ import annotations

import asyncio
import logging

import discord
import numpy as np

from app.audio.discord_ingest import DiscordVoiceIngress
from app.audio.personaplex_client import PersonaPlexClient
from app.config import Settings

VOICE_RECV_IMPORT_ERROR: Exception | None = None
try:
    from discord.ext import voice_recv  # type: ignore
except Exception as exc:  # noqa: BLE001
    voice_recv = None
    VOICE_RECV_IMPORT_ERROR = exc

LOGGER = logging.getLogger("voicebot")


class DiscordVoiceBot(discord.Client):
    def __init__(self, settings: Settings, ingress: DiscordVoiceIngress) -> None:
        intents = discord.Intents.default()
        intents.message_content = settings.discord_message_content_intent
        intents.voice_states = True
        super().__init__(intents=intents)
        self.settings = settings
        self.ingress = ingress
        self.voice_client_ref: discord.VoiceClient | None = None
        self.audio_task: asyncio.Task[None] | None = None
        self.command_channel: discord.abc.Messageable | None = None
        # PersonaPlex full-duplex voice (set once WS handshake succeeds)
        self._personaplex: PersonaPlexClient | None = None
        self._personaplex_task: asyncio.Task[None] | None = None

    async def setup_hook(self) -> None:
        self.ingress.bind_loop(asyncio.get_running_loop())
        self.audio_task = asyncio.create_task(self._audio_loop(), name="audio-loop")

    async def on_ready(self) -> None:
        LOGGER.info("Discord bot ready as %s", self.user)
        # Only clear voice state for guilds where the bot itself is currently
        # in a voice channel (guards against stale ghost sessions after crashes).
        # Do NOT send channel=None for guilds where the bot is not in a channel —
        # that would lock Discord's routing to a specific (potentially broken)
        # voice media server on the next join attempt.
        for guild in self.guilds:
            me = guild.me
            if me and me.voice and me.voice.channel:
                try:
                    await guild.change_voice_state(channel=None)
                    LOGGER.info("Cleared stale voice session in guild %s (%s)", guild.name, guild.id)
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("Could not clear voice state in guild %s: %s", guild.id, exc)

    async def on_message(self, message: discord.Message) -> None:
        if self.user and message.author.id == self.user.id:
            return

        content = message.content.strip()

        if content.startswith("!ping"):
            await message.channel.send("pong")
            return

        if content.startswith("!ask "):
            await message.channel.send("PersonaPlex-only mode — vLLM is not running.")
            return

        if content == "!join":
            self.command_channel = message.channel
            await self._join_voice(message)
            return

        if content == "!leave":
            await self._leave_voice(message)
            return

    async def close(self) -> None:
        if self.audio_task:
            self.audio_task.cancel()
        if self._personaplex_task:
            self._personaplex_task.cancel()
        if self._personaplex:
            await self._personaplex.close()
        await super().close()

    async def _join_voice(self, message: discord.Message) -> None:
        member = message.author if isinstance(message.author, discord.Member) else None
        if member is None or member.voice is None or member.voice.channel is None:
            await message.channel.send("Join a voice channel first.")
            return

        if self.voice_client_ref and self.voice_client_ref.is_connected():
            await message.channel.send("Already connected.")
            return

        cls = voice_recv.VoiceRecvClient if voice_recv is not None else discord.VoiceClient

        try:
            channel = member.voice.channel
            # Mumbai (bom) servers consistently return 4006 for every session
            # this bot creates.  Force a non-Mumbai region before connecting and
            # leave it set — restoring to None re-fires VOICE_SERVER_UPDATE which
            # triggers another reconnect cascade and breaks the session again.
            ROUTE_REGIONS = ["singapore", "us-east", "us-south", "us-central"]
            original_region = getattr(channel, "rtc_region", None)
            LOGGER.info("Connecting (current rtc_region=%s)", original_region)

            vc: discord.VoiceClient | None = None
            last_exc: Exception | None = None
            for region in ROUTE_REGIONS:
                try:
                    if hasattr(channel, "edit"):
                        await channel.edit(rtc_region=region)
                        LOGGER.info("Trying rtc_region=%s", region)
                    vc = await channel.connect(cls=cls, timeout=30.0, reconnect=False)
                    if vc.is_connected():
                        LOGGER.info("Connected via rtc_region=%s", region)
                        break
                    await vc.disconnect(force=True)
                    vc = None
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("rtc_region=%s failed: %s", region, exc)
                    last_exc = exc
                    vc = None
                    await asyncio.sleep(1)

            if vc is None or not vc.is_connected():
                # Restore original region before giving up
                try:
                    if hasattr(channel, "edit"):
                        await channel.edit(rtc_region=original_region)
                except Exception:  # noqa: BLE001
                    pass
                await message.channel.send(
                    f"Voice connection failed on all regions ({last_exc}) — try `!join` again."
                )
                return
            self.voice_client_ref = vc
            if voice_recv is not None and isinstance(vc, voice_recv.VoiceRecvClient):
                sink = self.ingress.create_sink()
                self.voice_client_ref.listen(sink)
            await message.channel.send(
                f"Connected to **{channel.name}**. Starting PersonaPlex voice AI ..."
            )
            # Connect PersonaPlex in the background (warmup can take 1-2 min)
            if self._personaplex_task:
                self._personaplex_task.cancel()
            self._personaplex_task = asyncio.create_task(
                self._personaplex_connect(), name="personaplex-connect"
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Voice join failed: %s", exc)
            await message.channel.send(f"Voice join failed: {exc}")

    async def _leave_voice(self, message: discord.Message) -> None:
        if not self.voice_client_ref:
            await message.channel.send("Not connected.")
            return

        if self._personaplex_task:
            self._personaplex_task.cancel()
            self._personaplex_task = None
        if self._personaplex:
            await self._personaplex.close()
            self._personaplex = None

        try:
            if self.voice_client_ref.is_playing():
                self.voice_client_ref.stop()
            await self.voice_client_ref.disconnect(force=True)
            await message.channel.send("Disconnected.")
        finally:
            self.voice_client_ref = None

    async def _personaplex_connect(self) -> None:
        """Background task: connect to the PersonaPlex WS server and start
        Discord playback.  Falls back gracefully if the server is unreachable.
        """
        try:
            pp = PersonaPlexClient(
                endpoint=self.settings.personaplex_endpoint,
                text_prompt=self.settings.persona_system_prompt,
                voice_prompt=self.settings.personaplex_voice_prompt,
            )
            await pp.connect()
            self._personaplex = pp

            # Start continuous audio playback through the voice channel
            vc = self.voice_client_ref
            if vc and vc.is_connected():
                if vc.is_playing():
                    vc.stop()
                vc.play(
                    pp.audio_source,
                    after=lambda exc: LOGGER.warning("PersonaPlex playback ended: %s", exc) if exc else None,
                )

            LOGGER.info("PersonaPlex voice bridge active.")
            if self.command_channel:
                await self.command_channel.send(
                    "PersonaPlex voice AI ready — speak naturally in the voice channel."
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "PersonaPlex connect failed (%s) — falling back to STT+text mode.", exc
            )
            if self.command_channel:
                await self.command_channel.send(
                    f"PersonaPlex unavailable ({exc}). Voice path will use STT + text fallback."
                )

    async def _audio_loop(self) -> None:
        while True:
            # ── PersonaPlex full-duplex mode ──────────────────────────────────
            if self._personaplex is not None and self._personaplex.connected:
                try:
                    frame = await asyncio.wait_for(self.ingress.get_frame(), timeout=0.02)
                    pcm = frame.pcm16
                except asyncio.TimeoutError:
                    # No Discord packet this 20ms → send silence to keep
                    # PersonaPlex's full-duplex stream alive
                    pcm = np.zeros(0, dtype=np.int16)
                except Exception as exc:  # noqa: BLE001
                    LOGGER.exception("audio_loop (PP mode) ingest failure: %s", exc)
                    await asyncio.sleep(0.02)
                    continue
                try:
                    self._personaplex.feed_discord_pcm(pcm)
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("PersonaPlex feed error: %s", exc)
                continue

            # PersonaPlex is not yet connected — drain the ingress queue so it
            # doesn't grow stale and silently wait.
            try:
                await asyncio.wait_for(self.ingress.get_frame(), timeout=0.05)
            except (asyncio.TimeoutError, Exception):
                pass

async def async_main() -> None:
    # Root handler at DEBUG so voice-specific debug messages can pass through
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    # Silence chatty loggers we don't care about
    for _noisy in ("discord.http", "discord.webhook", "httpx", "httpcore",
                   "asyncio", "urllib3", "hf_transfer"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)
    # Keep app + discord voice at DEBUG for handshake diagnosis
    logging.getLogger("discord.voice_client").setLevel(logging.DEBUG)
    logging.getLogger("discord.gateway").setLevel(logging.DEBUG)
    logging.getLogger("voicebot").setLevel(logging.DEBUG)

    settings = Settings.from_env()
    settings.ensure_runtime_discord_token()
    if not settings.discord_message_content_intent:
        LOGGER.warning(
            "DISCORD_MESSAGE_CONTENT_INTENT is disabled; message-based commands (!ask/!join/!leave) will not work."
        )
    if voice_recv is None:
        LOGGER.warning("discord-ext-voice-recv import failed: %s", VOICE_RECV_IMPORT_ERROR)

    ingress = DiscordVoiceIngress()
    bot = DiscordVoiceBot(settings=settings, ingress=ingress)
    try:
        await bot.start(settings.discord_token)
    except discord.LoginFailure as exc:
        raise RuntimeError("Invalid DISCORD_TOKEN for runtime.") from exc


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
