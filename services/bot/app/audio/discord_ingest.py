from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

VOICE_RECV_IMPORT_ERROR: Exception | None = None
try:
    from discord.ext import voice_recv  # type: ignore
except Exception as exc:  # noqa: BLE001
    voice_recv = None
    VOICE_RECV_IMPORT_ERROR = exc


@dataclass(frozen=True)
class RawAudioFrame:
    user_id: int | None
    pcm16: np.ndarray
    opus: bytes | None
    sample_rate: int
    received_at: float
    transcript: str = ""


class DiscordVoiceIngress:
    """Queue-backed ingress for raw voice packets from discord-ext-voice-recv."""

    def __init__(self, queue_size: int = 256, sample_rate: int = 48_000) -> None:
        self._queue: asyncio.Queue[RawAudioFrame] = asyncio.Queue(maxsize=queue_size)
        self._loop: asyncio.AbstractEventLoop | None = None
        self.sample_rate = sample_rate
        self._frames_total = 0
        self._frames_with_pcm = 0
        self._last_stats_log_at = time.monotonic()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def get_frame(self) -> RawAudioFrame:
        return await self._queue.get()

    def feed_pcm(self, pcm16: np.ndarray, user_id: int | None = None, transcript: str = "") -> None:
        frame = RawAudioFrame(
            user_id=user_id,
            pcm16=pcm16.astype(np.int16, copy=False),
            opus=None,
            sample_rate=self.sample_rate,
            received_at=time.time(),
            transcript=transcript,
        )
        self._push_frame(frame)

    def create_sink(self) -> Any:
        if voice_recv is None:
            reason = f": {VOICE_RECV_IMPORT_ERROR}" if VOICE_RECV_IMPORT_ERROR else ""
            raise RuntimeError(f"discord-ext-voice-recv is not importable in this environment{reason}")

        ingress = self

        class RawPacketSink(voice_recv.AudioSink):  # type: ignore[misc]
            def wants_opus(self) -> bool:
                # STT requires decoded PCM from voice-recv.
                return False

            def write(self, user: Any, data: Any) -> None:
                ingress._handle_packet(user, data)

            def cleanup(self) -> None:
                return None

        return RawPacketSink()

    def _handle_packet(self, user: Any, data: Any) -> None:
        opus = _extract_bytes(data, ("opus", "packet", "data"))
        pcm_bytes = _extract_bytes(data, ("pcm", "decoded_data", "pcm_data"))

        pcm16 = np.frombuffer(pcm_bytes, dtype=np.int16).copy() if pcm_bytes else np.zeros(0, dtype=np.int16)
        user_id = getattr(user, "id", None)

        self._frames_total += 1
        if pcm16.size > 0:
            self._frames_with_pcm += 1

        now = time.monotonic()
        if now - self._last_stats_log_at >= 10.0:
            self._last_stats_log_at = now
            LOGGER.info(
                "voice_ingest_stats frames=%s with_pcm=%s queue_depth=%s",
                self._frames_total,
                self._frames_with_pcm,
                self._queue.qsize(),
            )

        frame = RawAudioFrame(
            user_id=user_id,
            pcm16=pcm16,
            opus=opus,
            sample_rate=self.sample_rate,
            received_at=time.time(),
        )
        self._push_frame(frame)

    def _push_frame(self, frame: RawAudioFrame) -> None:
        loop = self._loop
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None

        if loop is None:
            return

        def _enqueue() -> None:
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            self._queue.put_nowait(frame)

        loop.call_soon_threadsafe(_enqueue)


def _extract_bytes(data: Any, keys: tuple[str, ...]) -> bytes | None:
    for key in keys:
        value = getattr(data, key, None)
        if isinstance(value, (bytes, bytearray)):
            return bytes(value)
    return None
