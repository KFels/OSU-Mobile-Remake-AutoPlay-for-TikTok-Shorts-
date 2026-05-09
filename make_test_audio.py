"""Generate a short test audio track with a clearly-detectable beat AND a
dynamic structure (quiet intro -> loud chorus -> quiet outro). This is only
for testing the autoplay_osu pipeline. Produces ~16 seconds at 130 BPM.
"""
import numpy as np
import soundfile as sf

sr = 44100
duration = 16.0
bpm = 130.0
beat_period = 60.0 / bpm

t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
audio = np.zeros_like(t)
beats = np.arange(0, duration, beat_period)


def kick(times, length=0.18, gain=1.0):
    out = np.zeros_like(t)
    n = int(sr * length)
    env = np.exp(-np.linspace(0, 8, n))
    freq_env = 200 * np.exp(-np.linspace(0, 5, n)) + 50
    phase = np.cumsum(2 * np.pi * freq_env / sr)
    sample = np.sin(phase) * env * gain
    for ts in times:
        i = int(ts * sr)
        e = i + n
        if e >= len(out):
            sample = sample[: len(out) - i]
            e = len(out)
        out[i:e] += sample
    return out


def snare(times, length=0.12, gain=1.0):
    out = np.zeros_like(t)
    n = int(sr * length)
    env = np.exp(-np.linspace(0, 10, n))
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, n)
    sample = noise * env * 0.6 * gain
    for ts in times:
        i = int(ts * sr)
        e = i + n
        if e >= len(out):
            sample = sample[: len(out) - i]
            e = len(out)
        out[i:e] += sample
    return out


def hat(times, length=0.06, gain=1.0):
    out = np.zeros_like(t)
    n = int(sr * length)
    env = np.exp(-np.linspace(0, 14, n))
    rng = np.random.default_rng(1)
    sample = rng.normal(0, 1, n) * env * 0.35 * gain
    for ts in times:
        i = int(ts * sr)
        e = i + n
        if e >= len(out):
            sample = sample[: len(out) - i]
            e = len(out)
        out[i:e] += sample
    return out


# Section boundaries (in beats):
# Intro: beats 0..7 (quiet, kick only)
# Chorus: beats 8..23 (loud, kick + snare + hats + melody)
# Outro: beats 24..end (quiet, kick + soft snare)
intro_beats = beats[(beats >= 0) & (beats < 8 * beat_period)]
chorus_beats = beats[(beats >= 8 * beat_period) & (beats < 24 * beat_period)]
outro_beats = beats[beats >= 24 * beat_period]

# Drums.
audio += kick(intro_beats, gain=0.55)
audio += kick(chorus_beats, gain=1.0)
audio += kick(outro_beats, gain=0.55)

audio += snare(chorus_beats[1::2], gain=1.0)
audio += snare(outro_beats[1::2], gain=0.4)

# 1/8 hats during the chorus only.
hat_times = []
for cb in chorus_beats:
    for k in range(2):
        hat_times.append(cb + k * beat_period / 2.0)
audio += hat(np.array(hat_times), gain=1.0)

# Melody: louder during chorus.
melody_freqs = [261.63, 329.63, 392.0, 523.25, 392.0, 329.63]
note_dur = beat_period
for i, ts in enumerate(beats):
    f = melody_freqs[i % len(melody_freqs)]
    n = int(sr * note_dur)
    env = np.exp(-np.linspace(0, 3, n))
    if 8 * beat_period <= ts < 24 * beat_period:
        amp = 0.32
    else:
        amp = 0.08
    s = np.sin(2 * np.pi * f * np.arange(n) / sr) * env * amp
    start = int(ts * sr)
    end = min(start + n, len(audio))
    audio[start:end] += s[: end - start]

audio = audio / np.max(np.abs(audio)) * 0.9
sf.write("/home/ubuntu/autoplay_osu/test_beat.wav", audio.astype(np.float32), sr)
print("Wrote test_beat.wav, duration", duration, "s, bpm", bpm)
