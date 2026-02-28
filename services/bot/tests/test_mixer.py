import numpy as np

from app.audio.mixer import AudioMixer


def test_mix_preserves_length_and_dtype() -> None:
    primary = np.array([1000, -1000, 500, -500], dtype=np.int16)
    filler = np.array([200, -200], dtype=np.int16)
    mixed = AudioMixer.mix(primary, filler, gain_db=-6.0)

    assert mixed.shape == primary.shape
    assert mixed.dtype == np.int16


def test_mix_clips_safely() -> None:
    primary = np.array([32760, 32760], dtype=np.int16)
    filler = np.array([32760, 32760], dtype=np.int16)
    mixed = AudioMixer.mix(primary, filler, gain_db=0.0)

    assert int(mixed.max()) <= 32767
    assert int(mixed.min()) >= -32768
