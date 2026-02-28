"""PersonaPlex full-duplex voice bridge.

Connects to the PersonaPlex/Moshi WebSocket server and provides:
  - feed_discord_pcm()  – push Discord 48kHz stereo int16 PCM inward
  - PersonaPlexAudioSource – discord.AudioSource that streams 48kHz stereo
    PCM outward for discord.VoiceClient.play()

Protocol (NVIDIA/personaplex server.py):
  URL:  ws://<host>/api/chat?text_prompt=<prompt>&voice_prompt=<name>
  After HTTP upgrade, server sends b"\\x00" as a ready handshake.
  Inbound (client→server): b"\\x01" + <opus_bytes>   (24 kHz mono Opus)
  Outbound (server→client): b"\\x01" + <opus_bytes>   (24 kHz mono Opus)
                             b"\\x02" + <utf8_text>    (text tokens)
"""
from __future__ import annotations

import asyncio
import logging
import queue as stdlib_queue
import random
import struct
from urllib.parse import quote as urlquote

import aiohttp
import discord
import numpy as np

LOGGER = logging.getLogger(__name__)

# ── Opus availability ──────────────────────────────────────────────────────────
_opuslib: object | None = None
_OPUS_OK = False
try:
    import opuslib  # type: ignore[import-untyped]
    _opuslib = opuslib
    _OPUS_OK = True
except Exception as _opus_err:  # noqa: BLE001
    LOGGER.warning("opuslib not importable (%s). PersonaPlex voice will be unavailable.", _opus_err)


# ── Ogg Opus streaming helpers ─────────────────────────────────────────────────

def _ogg_crc(data: bytes) -> int:
    """Ogg CRC-32 (generator polynomial 0x04c11db7, initial value 0)."""
    crc = 0
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            if crc & 0x80000000:
                crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF
            else:
                crc = (crc << 1) & 0xFFFFFFFF
    return crc


def _ogg_page(
    data: bytes,
    serial: int,
    seq: int,
    granule: int = -1,
    bos: bool = False,
    eos: bool = False,
) -> bytes:
    """Build one Ogg page containing a single packet."""
    lacing: list[int] = []
    rem = len(data)
    while True:
        if rem >= 255:
            lacing.append(255)
            rem -= 255
        else:
            lacing.append(rem)
            break

    flags = (0x02 if bos else 0) | (0x04 if eos else 0)
    raw = (
        b"OggS"
        + struct.pack("<BB", 0, flags)
        + struct.pack("<q", granule)
        + struct.pack("<II", serial, seq)
        + struct.pack("<I", 0)          # checksum placeholder
        + struct.pack("<B", len(lacing))
        + bytes(lacing)
        + data
    )
    crc = _ogg_crc(raw)
    return raw[:22] + struct.pack("<I", crc) + raw[26:]


def _opus_id_header(sample_rate: int, channels: int) -> bytes:
    """OpusHead BOS page payload (RFC 7845 §5.1)."""
    return (
        b"OpusHead"
        + struct.pack("<BBHIhB",
            1,           # version
            channels,    # channel count
            3840,        # pre-skip (80 ms @ 48 kHz)
            sample_rate, # original sample rate (informational)
            0,           # output gain
            0,           # channel mapping family
        )
    )


def _opus_comment_header() -> bytes:
    """OpusTags page payload (RFC 7845 §5.2), minimal."""
    vendor = b"personaplex-discord-bot"
    return b"OpusTags" + struct.pack("<I", len(vendor)) + vendor + struct.pack("<I", 0)


def _parse_ogg_packets(data: bytes) -> list[bytes]:
    """Extract raw Opus packets from concatenated Ogg pages.

    PersonaPlex's sphn.OpusStreamWriter returns Ogg-containerized Opus.  Each
    WS message may contain multiple Ogg pages batched together.  We walk them
    sequentially and return the inner Opus packets, skipping the mandatory
    OpusHead / OpusTags header pages.
    """
    packets: list[bytes] = []
    offset = 0
    while offset + 27 <= len(data):
        if data[offset : offset + 4] != b"OggS":
            break  # not aligned – stop
        nseg = data[offset + 26]
        header_end = offset + 27 + nseg
        if header_end > len(data):
            break  # truncated lacing table
        lacing = data[offset + 27 : header_end]
        pkt_size = sum(lacing)
        pkt_start = header_end
        if pkt_start + pkt_size > len(data):
            break  # truncated payload
        pkt = data[pkt_start : pkt_start + pkt_size]
        # Skip Ogg Opus stream-header pages (not audio data)
        if pkt[:8] not in (b"OpusHead", b"OpusTags"):
            packets.append(pkt)
        offset = pkt_start + pkt_size
    return packets


# ── Audio constants ─────────────────────────────────────────────────────────────

_PP_SR = 24_000          # PersonaPlex sample-rate
_DISCORD_SR = 48_000     # Discord sample-rate
_FRAME_MS = 20           # Opus frame duration
_PP_FRAME = _PP_SR * _FRAME_MS // 1000     # 480 samples @ 24 kHz
_D_FRAME_STEREO = _DISCORD_SR * _FRAME_MS // 1000 * 2  # 1920 stereo samples
_FRAME_BYTES = _D_FRAME_STEREO * 2        # 3840 bytes (48kHz stereo int16 20ms)
_SILENCE = bytes(_FRAME_BYTES)


# ── PersonaPlexAudioSource ──────────────────────────────────────────────────────

class PersonaPlexAudioSource(discord.AudioSource):
    """Continuous discord AudioSource fed by PersonaPlex.

    Returns 3840-byte PCM frames (48kHz stereo int16 20ms) for discord.py's
    audio thread.  Silence is returned when the server hasn't generated audio
    yet; call .stop() to terminate the source cleanly on disconnection.
    """

    def __init__(self, out_queue: stdlib_queue.SimpleQueue) -> None:  # type: ignore[type-arg]
        self._q = out_queue
        self._active = True

    # Called by discord.py audio thread every ~20 ms
    def read(self) -> bytes:
        if not self._active:
            return b""
        try:
            return self._q.get_nowait()
        except stdlib_queue.Empty:
            return _SILENCE

    def is_opus(self) -> bool:
        return False

    def stop(self) -> None:
        self._active = False

    def cleanup(self) -> None:
        self._active = False


# ── PersonaPlexClient ───────────────────────────────────────────────────────────

class PersonaPlexClient:
    """Bidirectional audio bridge to a PersonaPlex/Moshi WebSocket server.

    Usage::

        client = PersonaPlexClient(endpoint, text_prompt, voice_prompt)
        await client.connect()                  # raises if server unreachable
        client.feed_discord_pcm(pcm_int16)      # call for every Discord frame
        source = client.audio_source            # pass to voice_client.play()
        await client.close()
    """

    def __init__(
        self,
        endpoint: str,
        text_prompt: str,
        voice_prompt: str = "NATM1.pt",
    ) -> None:
        self._endpoint = endpoint.rstrip("/")   # e.g. "ws://personaplex:8998"
        self._text_prompt = text_prompt
        self._voice_prompt = voice_prompt

        # Send queue: asyncio coroutine → WebSocket
        self._send_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=256)
        # Receive queue: asyncio recv_loop → discord audio thread (thread-safe)
        self._discord_out: stdlib_queue.SimpleQueue = stdlib_queue.SimpleQueue()  # type: ignore[type-arg]

        self._audio_source = PersonaPlexAudioSource(self._discord_out)

        # Encoder/decoder (opuslib wrappers)
        self._enc: object | None = None
        self._dec: object | None = None

        # PCM accumulation buffer for partial frames
        self._pcm_buf = np.zeros(0, dtype=np.int16)

        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._session: aiohttp.ClientSession | None = None
        self._tasks: list[asyncio.Task] = []  # type: ignore[type-arg]
        self._connected = False

        # Ogg Opus stream state (each session gets a fresh stream)
        self._ogg_serial: int = random.randint(0, 0xFFFF_FFFF)
        self._ogg_seq: int = 0
        self._ogg_granule: int = 0  # cumulative 48kHz PCM sample count

    # ── Public properties ───────────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def audio_source(self) -> PersonaPlexAudioSource:
        return self._audio_source

    # ── Lifecycle ───────────────────────────────────────────────────────────────

    async def connect(self) -> None:
        """Open the WebSocket connection and wait for the ready handshake."""
        if not _OPUS_OK:
            raise RuntimeError(
                "opuslib is not installed. "
                "Add 'opuslib' to requirements-bot.txt and rebuild the bot container."
            )

        assert _opuslib is not None
        self._enc = _opuslib.Encoder(_PP_SR, 1, "voip")  # type: ignore[attr-defined]
        self._dec = _opuslib.Decoder(_PP_SR, 1)            # type: ignore[attr-defined]

        url = (
            f"{self._endpoint}/api/chat"
            f"?text_prompt={urlquote(self._text_prompt)}"
            f"&voice_prompt={urlquote(self._voice_prompt)}"
        )
        LOGGER.info("PersonaPlex: connecting to %s", url)

        self._session = aiohttp.ClientSession()
        try:
            self._ws = await self._session.ws_connect(
                url,
                # heartbeat=None: let the server manage keepalive; we handle
                # PING frames ourselves in the handshake loop below so aiohttp
                # doesn't drop the connection before the \x00 arrives.
                heartbeat=None,
                receive_timeout=None,
            )
        except Exception:
            await self._session.close()
            raise

        # Wait for the ready handshake byte b"\x00".
        # Loop over non-data frames (PING/PONG/CONTINUATION) so we can
        # manually PONG the server's 15-second keepalive ping while waiting.
        deadline = asyncio.get_event_loop().time() + 300.0
        while True:
            remaining = deadline - asyncio.get_event_loop().time()
            if remaining <= 0:
                await self._ws.close()
                await self._session.close()
                raise RuntimeError("PersonaPlex: timed out waiting for handshake")
            msg = await asyncio.wait_for(self._ws.receive(), timeout=remaining)
            if msg.type == aiohttp.WSMsgType.BINARY and msg.data == b"\x00":
                LOGGER.info("PersonaPlex: server ready, audio bridge active (voice=%s).", self._voice_prompt)
                break
            elif msg.type == aiohttp.WSMsgType.PING:
                await self._ws.pong(msg.data)
                LOGGER.debug("PersonaPlex: ponged server ping during handshake")
            elif msg.type in (aiohttp.WSMsgType.PONG, aiohttp.WSMsgType.CONTINUATION):
                pass  # ignore
            else:
                await self._ws.close()
                await self._session.close()
                raise RuntimeError(
                    f"PersonaPlex: unexpected handshake message type={msg.type!r} data={msg.data!r}"
                )

        self._connected = True
        # Send Ogg Opus stream headers before starting audio loops so the
        # server's sphn.OpusStreamReader sees a valid OGG bitstream.
        id_page = _ogg_page(_opus_id_header(_PP_SR, 1), self._ogg_serial, self._ogg_seq, granule=0, bos=True)
        self._ogg_seq += 1
        await self._ws.send_bytes(b"\x01" + id_page)
        comment_page = _ogg_page(_opus_comment_header(), self._ogg_serial, self._ogg_seq, granule=0)
        self._ogg_seq += 1
        await self._ws.send_bytes(b"\x01" + comment_page)

        self._tasks = [
            asyncio.create_task(self._recv_loop(), name="pp-recv"),
            asyncio.create_task(self._send_loop(), name="pp-send"),
        ]

    async def close(self) -> None:
        """Shut down the WebSocket connection and background tasks cleanly."""
        self._connected = False
        self._audio_source.stop()

        for task in self._tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()
        self._pcm_buf = np.zeros(0, dtype=np.int16)

        # Reset Ogg stream state so the next connect() starts a fresh bitstream
        self._ogg_serial = random.randint(0, 0xFFFF_FFFF)
        self._ogg_seq = 0
        self._ogg_granule = 0

        if self._ws and not self._ws.closed:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass
        if self._session and not self._session.closed:
            try:
                await self._session.close()
            except Exception:  # noqa: BLE001
                pass

    # ── Audio input (Discord → PersonaPlex) ────────────────────────────────────

    def feed_discord_pcm(self, pcm48k_stereo: np.ndarray) -> None:
        """Accept 48 kHz stereo int16 PCM from Discord and Opus-encode it for
        PersonaPlex in 20 ms frames.  Can be called with an empty array to push
        a silence frame (keeps the full-duplex stream alive).
        """
        if not self._connected:
            return

        if pcm48k_stereo.size == 0:
            # 20ms silence at 24kHz mono
            pcm24 = np.zeros(_PP_FRAME, dtype=np.int16)
        else:
            pcm24 = _to_24k_mono(pcm48k_stereo)

        self._pcm_buf = np.concatenate([self._pcm_buf, pcm24])

        while self._pcm_buf.size >= _PP_FRAME:
            frame = self._pcm_buf[:_PP_FRAME]
            self._pcm_buf = self._pcm_buf[_PP_FRAME:]
            self._encode_and_queue(frame)

    # ── Internal helpers ────────────────────────────────────────────────────────

    def _encode_and_queue(self, pcm24_mono: np.ndarray) -> None:
        try:
            assert self._enc is not None
            raw = pcm24_mono.astype(np.int16, copy=False).tobytes()
            opus_frame = self._enc.encode(raw, _PP_FRAME)  # type: ignore[attr-defined]
            # Wrap raw Opus frame in an Ogg page so sphn.OpusStreamReader can
            # parse it on the server side (it expects OGG container, not raw Opus).
            # Each 20 ms frame = 480 samples @ 24 kHz = 960 @ 48 kHz.
            self._ogg_granule += 960
            page = _ogg_page(opus_frame, self._ogg_serial, self._ogg_seq, granule=self._ogg_granule)
            self._ogg_seq += 1
            payload = b"\x01" + page
            if not self._send_q.full():
                self._send_q.put_nowait(payload)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("PersonaPlex encode error: %s", exc)

    def _decode_to_discord(self, ogg_bytes: bytes) -> None:
        """Decode Ogg-wrapped Opus from PersonaPlex into Discord 48 kHz PCM."""
        assert self._dec is not None
        frames = 0
        for opus_frame in _parse_ogg_packets(ogg_bytes):
            try:
                # Use max Opus frame size (5760 @ 48kHz / 2880 @ 24kHz) so the
                # output buffer is always large enough regardless of what frame
                # duration sphn.OpusStreamWriter chose internally.
                pcm_bytes = self._dec.decode(opus_frame, 5760)  # type: ignore[attr-defined]
                pcm24 = np.frombuffer(pcm_bytes, dtype=np.int16).copy()
                pcm48_bytes = _to_48k_stereo(pcm24).tobytes()
                # discord.py expects exactly _FRAME_BYTES (3840) per read() call.
                # Chop the decoded output into 20ms chunks; pad the last one with
                # silence if it falls short.
                if not pcm48_bytes:
                    continue
                for off in range(0, len(pcm48_bytes), _FRAME_BYTES):
                    chunk = pcm48_bytes[off : off + _FRAME_BYTES]
                    if len(chunk) < _FRAME_BYTES:
                        chunk = chunk + _SILENCE[len(chunk):]
                    self._discord_out.put(chunk)
                    frames += 1
            except Exception as exc:  # noqa: BLE001
                LOGGER.debug("PersonaPlex decode error: %s", exc)
        if frames:
            LOGGER.debug("PersonaPlex decoded → %d discord frame(s) queued (qsize=%d)", frames, self._discord_out.qsize())

    # ── Background tasks ────────────────────────────────────────────────────────

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.ERROR:
                    LOGGER.warning("PersonaPlex WS error: %s", self._ws.exception())
                    break
                if msg.type not in (aiohttp.WSMsgType.BINARY,):
                    continue
                data: bytes = msg.data
                if len(data) < 1:
                    continue
                kind = data[0]
                payload = data[1:]
                if kind == 1:
                    self._decode_to_discord(payload)
                elif kind == 2:
                    text = payload.decode("utf-8", errors="replace").replace("\u2581", " ")
                    if text.strip():
                        LOGGER.debug("personaplex_token=%r", text)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("PersonaPlex recv_loop exited: %s", exc)
        finally:
            self._connected = False

    async def _send_loop(self) -> None:
        assert self._ws is not None
        try:
            while self._connected:
                try:
                    payload = await asyncio.wait_for(self._send_q.get(), timeout=0.5)
                    if not self._ws.closed:
                        await self._ws.send_bytes(payload)
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("PersonaPlex send_loop exited: %s", exc)


# ── PCM format helpers ──────────────────────────────────────────────────────────

def _to_24k_mono(pcm48k_stereo: np.ndarray) -> np.ndarray:
    """Downmix 48 kHz stereo int16 to 24 kHz mono int16 for PersonaPlex."""
    arr = pcm48k_stereo.astype(np.int16, copy=False)
    # Stereo interleaved → average channels
    if arr.size >= 2 and arr.size % 2 == 0:
        s = arr.reshape(-1, 2).astype(np.int32)
        mono = ((s[:, 0] + s[:, 1]) >> 1).astype(np.int16)
    else:
        mono = arr
    # Downsample 2:1 (48 kHz → 24 kHz) — decimation is sufficient for voice
    return mono[::2].astype(np.int16)


def _to_48k_stereo(pcm24k_mono: np.ndarray) -> np.ndarray:
    """Upsample 24 kHz mono int16 to 48 kHz stereo int16 for Discord."""
    # Upsample 1:2 by nearest-neighbour (zero-latency, fine for voice playback)
    up = np.repeat(pcm24k_mono.astype(np.int16), 2)
    # Duplicate mono to both L/R channels
    stereo = np.empty(up.size * 2, dtype=np.int16)
    stereo[0::2] = up   # L
    stereo[1::2] = up   # R
    return stereo
