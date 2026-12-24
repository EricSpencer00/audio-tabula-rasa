"""Renderer tests: pitch accuracy, envelopes, arrangement, WAV output."""
import wave

import numpy as np
import pytest

from src.render.song import Song, arrange_bass_track, arrange_chord_track
from src.render.synth import (
    SAMPLE_RATE, _envelope, _vibrato_phase, render_fm_tone,
    render_harmonic_tone, render_melodic_rhythm, render_rhythm, write_wav,
)


def _peak_hz(audio, near):
    """Strongest spectral peak within ±3 semitones of `near`."""
    spec = np.abs(np.fft.rfft(audio * np.hanning(len(audio)), n=2 ** 18))
    freqs = np.fft.rfftfreq(2 ** 18, 1 / SAMPLE_RATE)
    band = (freqs > near * 2 ** (-3 / 12)) & (freqs < near * 2 ** (3 / 12))
    return freqs[band][spec[band].argmax()]


def test_vibrato_depth_does_not_grow_with_time():
    n = 3 * SAMPLE_RATE
    inst_hz = np.diff(_vibrato_phase(440.0, n, SAMPLE_RATE)) \
        * SAMPLE_RATE / (2 * np.pi)
    assert np.abs(inst_hz / 440.0 - 1.0).max() < 0.0031


@pytest.mark.parametrize("render", [render_harmonic_tone, render_fm_tone])
@pytest.mark.parametrize("freq", [220.0, 660.0])
def test_long_tone_ends_on_pitch(render, freq):
    tail = render(freq, 2.0)[-SAMPLE_RATE // 2:]
    cents = 1200 * np.log2(_peak_hz(tail, freq) / freq)
    assert abs(cents) < 15


@pytest.mark.parametrize("n", [0, 1, 2, 50, 220, 600, 4100, 44100])
def test_envelope_handles_any_length(n):
    env = _envelope(n)
    assert len(env) == n
    if n:
        assert env[0] == 0.0 and env[-1] == 0.0
        assert env.min() >= 0.0 and env.max() <= 1.0


def test_onsets_land_where_requested():
    audio = render_rhythm([0.5, 1.25], duration=2.0)
    active = np.flatnonzero(np.abs(audio) > 1e-6) / SAMPLE_RATE
    assert abs(active[0] - 0.5) < 0.001
    assert not ((active > 0.6) & (active < 1.249)).any()
    assert len(render_melodic_rhythm([440.0], [1.9], duration=2.0)) \
        == 2 * SAMPLE_RATE


def test_bass_always_plays_the_current_chords_lowest_note():
    chords = np.arange(1, 25, dtype=float).reshape(2, 4, 3) * 100.0
    song = Song(tempo_bpm=120.0, n_bars=16, beats_per_bar=4)
    arrange_chord_track(song, chords, bars_per_chord=1)
    arrange_bass_track(song, chords, bars_per_chord=1)
    pad, bass = song.tracks
    for note in bass.notes:
        bar = int(note.start // 4)
        chord = [p.pitch for p in pad.notes if int(p.start // 4) == bar]
        assert note.pitch == pytest.approx(min(chord) / 2)


def test_write_wav_round_trip(tmp_path):
    path = tmp_path / "sub" / "x.wav"
    write_wav(path, 10.0 * render_harmonic_tone(440.0, 0.25))
    with wave.open(str(path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) \
            == (1, 2, SAMPLE_RATE)
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    assert len(pcm) == SAMPLE_RATE // 4
    assert np.abs(pcm).max() / 32767 == pytest.approx(10 ** (-3 / 20), abs=1e-3)
