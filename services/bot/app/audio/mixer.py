from __future__ import annotations

import numpy as np


class AudioMixer:
    """Real-time PCM mixer using vectorized NumPy operations."""

    @staticmethod
    def mix(primary_pcm: np.ndarray, filler_pcm: np.ndarray, gain_db: float = -18.0) -> np.ndarray:
        if primary_pcm.ndim != 1 or filler_pcm.ndim != 1:
            raise ValueError("AudioMixer expects 1D PCM arrays.")

        primary = AudioMixer._to_int16(primary_pcm)
        filler = AudioMixer._to_int16(filler_pcm)

        if filler.size == 0:
            return primary.copy()

        if filler.size < primary.size:
            repeats = int(np.ceil(primary.size / filler.size))
            filler = np.tile(filler, repeats)

        filler = filler[: primary.size]
        gain = float(10 ** (gain_db / 20.0))

        mixed = primary.astype(np.float32) + filler.astype(np.float32) * gain
        clipped = np.clip(mixed, -32768, 32767)
        return clipped.astype(np.int16)

    @staticmethod
    def _to_int16(pcm: np.ndarray) -> np.ndarray:
        if pcm.dtype == np.int16:
            return pcm

        if np.issubdtype(pcm.dtype, np.floating):
            scaled = np.clip(pcm, -1.0, 1.0) * 32767.0
            return scaled.astype(np.int16)

        return pcm.astype(np.int16)
