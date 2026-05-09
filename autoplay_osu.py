#!/usr/bin/env python3
"""Auto-play OSU-like rhythm game video generator.

Drop this script into a folder, put one or more music files (mp3/wav/ogg/m4a/flac)
next to it, and run it. For every audio file in the script's directory it produces
a vertical 9:16 mp4 where an OSU-style rhythm game plays itself in perfect sync
with the music's beat. The track title appears at the top and the final video has
the original audio muxed in. Designed for TikTok / Shorts / Reels.

Usage (Windows-friendly: just double-click or run without args):
    python autoplay_osu.py
        -> processes every audio file lying next to the script.

    python autoplay_osu.py path/to/song.mp3
        -> processes only that file.

    python autoplay_osu.py --fps 60 --size 1080x1920
        -> all audio in script folder, 1080x1920 @ 60fps.

Dependencies:
    pip install librosa pygame numpy mutagen soundfile
    ffmpeg must be on PATH (or place ffmpeg.exe / ffmpeg next to this script).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# Run pygame headless so it works without a display.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402


AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".m4a", ".flac", ".aac", ".opus", ".wma"}


def script_dir() -> Path:
    """Return the directory the script is located in (works for double-click on Windows)."""
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path(sys.argv[0]).resolve().parent if sys.argv and sys.argv[0] else Path.cwd()


def find_ffmpeg() -> Optional[str]:
    """Locate the ffmpeg binary: PATH first, then alongside the script."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    candidates = ["ffmpeg.exe", "ffmpeg"]
    here = script_dir()
    for name in candidates:
        p = here / name
        if p.is_file():
            return str(p)
        # Common layout: <script_dir>/ffmpeg/bin/ffmpeg.exe
        p2 = here / "ffmpeg" / "bin" / name
        if p2.is_file():
            return str(p2)
    return None


def find_audio_files_in(directory: Path) -> List[Path]:
    """Return all audio files directly inside `directory`, sorted by name."""
    if not directory.is_dir():
        return []
    out: List[Path] = []
    for p in directory.iterdir():
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS:
            out.append(p)
    out.sort(key=lambda p: p.name.lower())
    return out


# ---------------------------------------------------------------------------
# Visual constants
# ---------------------------------------------------------------------------

PALETTE = [
    (255, 99, 164),
    (99, 200, 255),
    (255, 220, 99),
    (160, 255, 130),
    (200, 130, 255),
    (255, 150, 80),
    (120, 255, 220),
]

# Brighter palette used in kiai (high-energy) sections.
KIAI_PALETTE = [
    (255, 80, 200),
    (80, 220, 255),
    (255, 230, 100),
    (160, 255, 110),
    (220, 120, 255),
    (255, 140, 90),
    (120, 255, 200),
]

# Time before a hit at which the approach circle starts (seconds).
APPROACH_TIME = 0.75
# Time over which the hit explosion fades after the hit moment (seconds).
FADE_OUT_TIME = 0.35
# Time over which the hit-circle fades in (seconds).
FADE_IN_TIME = 0.25


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class HitObject:
    time: float
    pos: Tuple[float, float]
    index: int
    color: Tuple[int, int, int]
    kiai: bool = False    # True if this hit lies in a high-energy section.
    arc: float = 0.0      # Per-segment arc magnitude in [-1, 1] used by cursor.


@dataclass
class BeatTrack:
    """Decomposition of a track into beats + (sub-)beat hit times with kiai info."""
    beats: List[float]            # Pure beat times (used for screen-wide pulse / rings).
    hits: List[float]             # All hit times (beats + sub-beats during kiai).
    hit_is_kiai: List[bool]       # Per-hit kiai flag (parallel to `hits`).
    beat_is_kiai: List[bool]      # Per-beat kiai flag (parallel to `beats`).


@dataclass
class RenderConfig:
    width: int
    height: int
    fps: int
    circle_radius: int
    playfield: pygame.Rect


# ---------------------------------------------------------------------------
# Track metadata
# ---------------------------------------------------------------------------


def get_track_info(path: str) -> Tuple[str, str]:
    """Return (artist, title). Falls back to filename for title."""
    artist = ""
    title = Path(path).stem.replace("_", " ").replace("-", " ").strip()

    try:
        from mutagen import File as MutagenFile  # type: ignore
    except Exception:
        return artist, title

    try:
        f = MutagenFile(path)
    except Exception:
        return artist, title
    if f is None or f.tags is None:
        return artist, title

    def _first(value) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)) and value:
            return str(value[0])
        return str(value)

    tags = f.tags

    # ID3 (mp3)
    title_v = tags.get("TIT2")
    artist_v = tags.get("TPE1")

    # MP4 / m4a tags
    if title_v is None:
        title_v = tags.get("\xa9nam")
    if artist_v is None:
        artist_v = tags.get("\xa9ART")

    # Vorbis / FLAC / OGG
    if title_v is None:
        title_v = tags.get("title")
    if artist_v is None:
        artist_v = tags.get("artist")

    title_s = _first(title_v).strip()
    artist_s = _first(artist_v).strip()

    if title_s:
        title = title_s
    if artist_s:
        artist = artist_s
    return artist, title


# ---------------------------------------------------------------------------
# Beat / onset analysis
# ---------------------------------------------------------------------------


def get_audio_duration(audio_path: str) -> float:
    """Best-effort total duration of the audio file in seconds (no decode)."""
    try:
        from mutagen import File as MutagenFile  # type: ignore

        mf = MutagenFile(audio_path)
        if mf is not None and getattr(mf, "info", None) is not None:
            length = float(getattr(mf.info, "length", 0.0) or 0.0)
            if length > 0.0:
                return length
    except Exception:
        pass
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(audio_path)
        return float(info.duration)
    except Exception:
        pass
    return 0.0


def analyze_audio(
    audio_path: str, start: float = 0.0, end: Optional[float] = None
) -> Tuple[List[float], float, float, np.ndarray, int]:
    """Return (beat_times, tempo, duration, audio_samples, sample_rate).

    All times in the returned data are relative to ``start`` (so the slice
    starts at t=0). If ``end`` is None, decoding goes to the end of the file.
    """
    import librosa  # type: ignore

    print("[*] Loading audio...", flush=True)
    load_kwargs = {"sr": 22050, "mono": True, "offset": float(max(0.0, start))}
    if end is not None:
        load_kwargs["duration"] = float(max(0.0, end - start))
    y, sr = librosa.load(audio_path, **load_kwargs)
    duration = float(len(y) / sr)
    if start > 0.0 or end is not None:
        print(
            f"[*] Audio slice: start={start:.2f}s"
            + (f", end={end:.2f}s" if end is not None else "")
            + f" → length: {duration:.2f}s",
            flush=True,
        )
    else:
        print(f"[*] Audio length: {duration:.2f}s", flush=True)

    print("[*] Detecting tempo and beats...", flush=True)
    tempo, beat_times = librosa.beat.beat_track(y=y, sr=sr, units="time")
    if isinstance(tempo, np.ndarray):
        tempo = float(tempo.item())
    else:
        tempo = float(tempo)

    beat_times = np.asarray(beat_times, dtype=float).tolist()
    print(f"[*] Tempo: {tempo:.2f} BPM, {len(beat_times)} beats", flush=True)

    return beat_times, tempo, duration, y, sr


def build_beat_track(
    beat_times: List[float], y: np.ndarray, sr: int
) -> BeatTrack:
    """Augment beat times with sub-beats during energetic (kiai) sections.

    For each beat we sample the local RMS energy. The top ~45% of beats are
    flagged as `kiai`. Between two consecutive kiai beats we insert a half-beat
    hit, doubling the hit rate during energetic sections so the cursor flies
    twice as fast through the chorus.
    """
    import librosa  # type: ignore

    if not beat_times:
        return BeatTrack(beats=[], hits=[], hit_is_kiai=[], beat_is_kiai=[])

    hop = 512
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms_times = librosa.frames_to_time(
        np.arange(len(rms)), sr=sr, hop_length=hop
    )

    beat_arr = np.asarray(beat_times, dtype=float)
    beat_energy = np.interp(beat_arr, rms_times, rms)

    # Smooth across 5 beats (1–2 bars) so single-beat dips/spikes don't toggle
    # kiai on/off and sub-beats appear in clearly-energetic regions.
    if len(beat_energy) >= 3:
        kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=float)
        kernel /= kernel.sum()
        smoothed = np.convolve(beat_energy, kernel, mode="same")
    else:
        smoothed = beat_energy.copy()

    threshold = float(np.percentile(smoothed, 55))
    rng = float(smoothed.max() - smoothed.min())
    # Avoid declaring kiai everywhere on flat tracks (require a real lift over
    # the noise floor of ≥ 8% of the dynamic range).
    threshold = max(threshold, float(smoothed.min()) + rng * 0.08)

    beat_is_kiai = [bool(e > threshold) for e in smoothed]

    hits: List[float] = []
    hit_is_kiai: List[bool] = []
    n = len(beat_times)
    for i, t in enumerate(beat_times):
        hits.append(float(t))
        hit_is_kiai.append(beat_is_kiai[i])
        # Insert a half-beat whenever EITHER current or next beat is kiai —
        # this makes streams kick in on the very first kiai beat.
        if i + 1 < n and (beat_is_kiai[i] or beat_is_kiai[i + 1]):
            mid = float((t + beat_times[i + 1]) / 2.0)
            hits.append(mid)
            hit_is_kiai.append(True)

    n_kiai = sum(1 for k in beat_is_kiai if k)
    print(
        f"[*] Kiai beats: {n_kiai}/{n} ({100.0 * n_kiai / n:.0f}%); "
        f"total hit objects: {len(hits)} (+{len(hits) - n} sub-beats).",
        flush=True,
    )

    return BeatTrack(
        beats=list(map(float, beat_times)),
        hits=hits,
        hit_is_kiai=hit_is_kiai,
        beat_is_kiai=beat_is_kiai,
    )


def precompute_energy(y: np.ndarray, sr: int, fps: int, total_frames: int) -> np.ndarray:
    """Return per-video-frame normalised RMS energy in [0, 1]."""
    import librosa  # type: ignore

    hop_length = max(1, sr // fps)
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    if rms.size == 0:
        return np.zeros(total_frames, dtype=np.float32)
    rms = rms / (rms.max() + 1e-8)
    if rms.size < total_frames:
        rms = np.pad(rms, (0, total_frames - rms.size))
    return rms[:total_frames].astype(np.float32)


def precompute_spectrum(
    y: np.ndarray, sr: int, fps: int, total_frames: int, n_bands: int = 24
) -> np.ndarray:
    """Per-frame mel-spectrum bands in [0, 1], shape (frames, n_bands)."""
    import librosa  # type: ignore

    hop_length = max(1, sr // fps)
    n_fft = max(1024, hop_length * 2)
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_bands
    )
    # Compress dynamic range with a fixed 80 dB floor so quiet frames still
    # produce visible bars (rather than collapsing to zero).
    S_db = librosa.power_to_db(S, ref=np.max, top_db=80.0)
    S_db = (S_db + 80.0) / 80.0  # 0 (silent) -> 1 (loudest)
    S_db = np.clip(S_db, 0.0, 1.0)
    # Boost mid-low values for nicer visuals.
    S_db = np.power(S_db, 0.7)
    S_db = S_db.T  # (frames, bands)
    if S_db.shape[0] < total_frames:
        pad = np.zeros((total_frames - S_db.shape[0], n_bands), dtype=S_db.dtype)
        S_db = np.vstack([S_db, pad])
    return S_db[:total_frames].astype(np.float32)


CLICK_PEAK = 0.05  # tweak this single number to make clicks louder/quieter


def make_click_sample(sr: int = 44100) -> np.ndarray:
    """Synthesise a short, soft 'tap' click sample (~40 ms).

    Designed to be barely-there: a low-frequency tonal pluck with a tiny
    band-limited noise burst on top. Peak amplitude is controlled by
    ``CLICK_PEAK`` so that the music remains clearly dominant.
    """
    duration = 0.04
    n = int(sr * duration)
    rng = np.random.default_rng(42)

    # Soft, band-limited noise: subtract a wide moving-average to attenuate
    # very low frequencies, then smooth aggressively to kill the high-end
    # 'hiss' that makes ticks feel piercing.
    raw = rng.standard_normal(n).astype(np.float32)
    hp_win = max(1, int(sr * 0.002))  # ~2 ms HPF window
    if hp_win < n:
        ker = np.ones(hp_win, dtype=np.float32) / hp_win
        raw = raw - np.convolve(raw, ker, mode="same")
    lp_win = max(1, int(sr * 0.001))  # ~1 ms LPF window kills hiss
    if lp_win < n:
        ker = np.ones(lp_win, dtype=np.float32) / lp_win
        raw = np.convolve(raw, ker, mode="same")

    noise_env = np.exp(-np.linspace(0.0, 36.0, n, dtype=np.float32))
    # Soft tonal tap around 700 Hz \u2014 sounds like a finger tap, not a UI tick.
    tone_env = np.exp(-np.linspace(0.0, 22.0, n, dtype=np.float32))
    tone = (
        np.sin(2 * math.pi * 700 * np.arange(n) / sr)
        .astype(np.float32) * 0.6
    )

    click = raw * noise_env * 0.35 + tone * tone_env
    peak = float(np.max(np.abs(click)))
    if peak > 1e-6:
        click = click / peak * CLICK_PEAK
    return click.astype(np.float32)


def synthesize_clicks_track(
    hit_times: List[float], total_duration: float, sr: int = 44100
) -> np.ndarray:
    """Render a mono float32 track containing one tick at each hit time."""
    n = int((total_duration + 0.5) * sr) + 1
    out = np.zeros(n, dtype=np.float32)
    sample = make_click_sample(sr)
    s_n = sample.size
    for t in hit_times:
        i0 = int(t * sr)
        if i0 < 0:
            continue
        i1 = min(i0 + s_n, n)
        if i1 <= i0:
            continue
        out[i0:i1] += sample[: i1 - i0]
    np.clip(out, -0.95, 0.95, out=out)
    return out


def precompute_beat_pulse(
    beats: List[float], fps: int, total_frames: int, decay: float = 12.0
) -> np.ndarray:
    """Per-frame beat-pulse intensity in [0, 1].

    On each beat the pulse spikes to 1.0, then decays exponentially with the
    given rate. Used to drive bg brightness, cursor scale, ring opacity, etc.
    """
    pulse = np.zeros(total_frames, dtype=np.float32)
    if not beats:
        return pulse
    bi = -1
    n = len(beats)
    for f in range(total_frames):
        t = f / fps
        # Advance bi to the latest beat <= t.
        while bi + 1 < n and beats[bi + 1] <= t:
            bi += 1
        if bi < 0:
            continue
        dt = t - beats[bi]
        pulse[f] = math.exp(-dt * decay)
    return pulse


# ---------------------------------------------------------------------------
# Hit-object generation
# ---------------------------------------------------------------------------


def generate_hit_objects(
    bt: BeatTrack, cfg: RenderConfig, seed: int = 42
) -> List[HitObject]:
    """Lay out hit circles across the playfield following a smooth flow.

    Adjacent circles are placed at varying angles/distances so the cursor traces
    an OSU-like flow path; positions are clamped to the playfield rectangle.
    Sub-beats during kiai sections are placed closer to the previous circle so
    the cursor scribbles like an OSU stream rather than teleporting.
    """
    rnd = random.Random(seed)
    pf = cfg.playfield
    radius = cfg.circle_radius
    min_x, max_x = pf.left + radius, pf.right - radius
    min_y, max_y = pf.top + radius, pf.bottom - radius

    pos = np.array([pf.centerx, pf.centery], dtype=float)
    angle = rnd.uniform(0.0, 2 * math.pi)

    objects: List[HitObject] = []
    hits = bt.hits
    is_kiai = bt.hit_is_kiai

    for i, t in enumerate(hits):
        # Larger jumps occasionally; mostly smooth flow.
        if i % 8 == 0 and i > 0:
            angle += rnd.uniform(-math.pi, math.pi)
        else:
            angle += rnd.uniform(-1.1, 1.1)
        if is_kiai[i]:
            # Tighter, faster streams during kiai.
            dist = rnd.uniform(110.0, 200.0)
        else:
            dist = rnd.uniform(140.0, 240.0)

        for _ in range(6):
            new_pos = pos + np.array([math.cos(angle), math.sin(angle)]) * dist
            ox = float(new_pos[0])
            oy = float(new_pos[1])
            if min_x <= ox <= max_x and min_y <= oy <= max_y:
                pos = np.array([ox, oy])
                break
            # bounce off walls
            if ox < min_x or ox > max_x:
                angle = math.pi - angle
            if oy < min_y or oy > max_y:
                angle = -angle
        else:
            new_pos[0] = float(np.clip(new_pos[0], min_x, max_x))
            new_pos[1] = float(np.clip(new_pos[1], min_y, max_y))
            pos = new_pos

        palette = KIAI_PALETTE if is_kiai[i] else PALETTE
        color = palette[(i // 4) % len(palette)]
        # Each segment ARRIVING at this hit takes a small perpendicular arc.
        arc_val = rnd.uniform(-1.0, 1.0)
        if rnd.random() < 0.2:
            arc_val *= 0.2  # occasional near-straight segments for variety
        objects.append(
            HitObject(
                time=float(t),
                pos=(float(pos[0]), float(pos[1])),
                index=i,
                color=color,
                kiai=is_kiai[i],
                arc=arc_val,
            )
        )

    return objects


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------


def find_font(size: int) -> pygame.font.Font:
    """Locate a Unicode-capable bold font."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:\\Windows\\Fonts\\arialbd.ttf",
    ]
    for path in candidates:
        try:
            if os.path.exists(path):
                return pygame.font.Font(path, size)
        except Exception:
            continue
    return pygame.font.Font(None, size)


# ---------------------------------------------------------------------------
# Particle system
# ---------------------------------------------------------------------------


class ParticleSystem:
    """Tiny particle system — each hit fires a colourful burst."""

    __slots__ = ("pool", "_rng")

    def __init__(self, seed: int = 1234) -> None:
        # Each particle is a flat tuple stored in an internal list. We use a
        # simple list-of-dicts here for clarity (counts stay small enough that
        # per-frame overhead is negligible).
        self.pool: List[dict] = []
        self._rng = random.Random(seed)

    def burst(
        self,
        x: float,
        y: float,
        color: Tuple[int, int, int],
        count: int = 22,
        speed_min: float = 200.0,
        speed_max: float = 520.0,
        life: float = 0.7,
    ) -> None:
        rng = self._rng
        for _ in range(count):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            spd = rng.uniform(speed_min, speed_max)
            self.pool.append(
                {
                    "x": float(x),
                    "y": float(y),
                    "vx": math.cos(ang) * spd,
                    "vy": math.sin(ang) * spd,
                    "life": life,
                    "max_life": life,
                    "color": color,
                    "size": rng.uniform(3.0, 7.0),
                }
            )

    def update(self, dt: float) -> None:
        # Air drag, framerate-stable.
        drag = math.pow(0.86, max(dt, 0.0) * 60.0)
        keep: List[dict] = []
        for p in self.pool:
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            p["vy"] += 220.0 * dt  # mild gravity
            p["vx"] *= drag
            p["vy"] *= drag
            p["life"] -= dt
            if p["life"] > 0:
                keep.append(p)
        self.pool = keep

    def draw(self, surf: pygame.Surface) -> None:
        if not self.pool:
            return
        psurf = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        for p in self.pool:
            f = max(0.0, p["life"] / p["max_life"])
            a = max(0, min(255, int(255 * f)))
            r = max(1, int(p["size"] * (0.5 + 0.5 * f)))
            pygame.draw.circle(
                psurf, (*p["color"], a), (int(p["x"]), int(p["y"])), r
            )
        surf.blit(psurf, (0, 0))


# ---------------------------------------------------------------------------
# Beat rings (expanding ring from playfield centre on every beat)
# ---------------------------------------------------------------------------


def draw_beat_rings(
    surf: pygame.Surface,
    beats: List[float],
    beat_is_kiai: List[bool],
    t: float,
    cfg: RenderConfig,
    life: float = 0.6,
) -> None:
    """Draw expanding rings emitted from the playfield centre on each beat.

    Rings live for `life` seconds, expanding from radius 30 to 1.6 * field width
    while fading out. Kiai beats use a slightly hotter colour and faster expansion.
    """
    if not beats:
        return
    cx = cfg.playfield.centerx
    cy = cfg.playfield.centery
    max_radius = max(cfg.playfield.width, cfg.playfield.height) * 0.95

    # Search a small window of beats around `t`.
    bi = max(0, _bisect_left(beats, t - life))
    bj = min(len(beats), _bisect_right(beats, t + 0.05))

    if bj <= bi:
        return

    rings_surf = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
    for k in range(bi, bj):
        bt_time = beats[k]
        age = t - bt_time
        if age < 0 or age > life:
            continue
        f = age / life  # 0..1
        radius = int(30 + (max_radius - 30) * f)
        alpha = int(180 * (1.0 - f) ** 1.6)
        if alpha <= 1:
            continue
        col = (255, 200, 235) if beat_is_kiai[k] else (200, 220, 255)
        thickness = max(2, int(8 * (1.0 - f)))
        pygame.draw.circle(rings_surf, (*col, alpha), (cx, cy), radius, thickness)
    surf.blit(rings_surf, (0, 0))


def _bisect_left(arr: List[float], x: float) -> int:
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def _bisect_right(arr: List[float], x: float) -> int:
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def draw_background(
    surf: pygame.Surface,
    t: float,
    energy: float,
    beat_pulse: float,
    cfg: RenderConfig,
) -> None:
    """Animated vertical gradient that punches on every beat."""
    width, height = cfg.width, cfg.height
    arr = pygame.surfarray.pixels3d(surf)

    # Vertical gradient with a subtle hue shift over time.
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    base_r = 12 + 18 * np.sin(t * 0.22 + ys * 3.0)
    base_g = 8 + 14 * np.sin(t * 0.17 + ys * 2.4)
    base_b = 30 + 28 * np.sin(t * 0.13 + ys * 2.0)

    # Energy provides a slow pulse; beat_pulse gives a hard punch on each beat.
    pulse = 1.0 + energy * 0.45 + beat_pulse * 1.0
    flash = 28.0 * beat_pulse  # additive white flash on each beat.
    base_r = np.clip(base_r * pulse + flash, 0, 255).astype(np.uint8)
    base_g = np.clip(base_g * pulse + flash, 0, 255).astype(np.uint8)
    base_b = np.clip(base_b * pulse + flash, 0, 255).astype(np.uint8)

    # arr is (width, height, 3) due to pygame's column-major layout.
    column = np.stack([base_r, base_g, base_b], axis=1)  # (height, 3)
    arr[:] = np.broadcast_to(column[None, :, :], (width, height, 3))

    del arr  # release the lock


def draw_spectrum(
    surf: pygame.Surface,
    bands: np.ndarray,
    cfg: RenderConfig,
    beat_pulse: float = 0.0,
) -> None:
    """Mirror-mounted spectrum bars at the bottom of the screen, beat-boosted."""
    n = bands.shape[0]
    bar_area_y = cfg.height - 100
    bar_area_h = 85
    pad = 16
    bar_w = (cfg.width - pad * 2) / n
    boost = 1.0 + 0.45 * beat_pulse

    for i in range(n):
        v = float(bands[i]) * boost
        v = min(1.0, v)
        h = max(4, int((0.18 + 0.82 * v) * bar_area_h))
        x = int(pad + i * bar_w)
        bw = max(3, int(bar_w * 0.72))
        # Color shifts across the spectrum.
        hue = i / max(1, n - 1)
        col = (
            int(120 + 135 * (1 - hue)),
            int(120 + 135 * (0.5 + 0.5 * math.sin(hue * math.pi))),
            int(120 + 135 * hue),
        )
        rect = pygame.Rect(x, bar_area_y + (bar_area_h - h), bw, h)
        pygame.draw.rect(surf, col, rect, border_radius=3)


def draw_title_bar(
    surf: pygame.Surface,
    artist: str,
    title: str,
    tempo: float,
    cfg: RenderConfig,
    fonts: dict,
    t: float,
    duration: float,
    beat_pulse: float = 0.0,
) -> None:
    """Title pill at the top with artist - title and a progress bar underneath."""
    width = cfg.width
    pad = 20
    bar_h = 130

    # Translucent panel — its border lights up on every beat.
    panel = pygame.Surface((width - pad * 2, bar_h), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 130))
    border_alpha = int(30 + 200 * beat_pulse)
    border_thick = 2 + int(2 * beat_pulse)
    pygame.draw.rect(
        panel,
        (255, 255, 255, border_alpha),
        panel.get_rect(),
        border_thick,
        border_radius=18,
    )
    surf.blit(panel, (pad, pad))

    # Title text.
    display_title = title if not artist else f"{artist} — {title}"
    rendered = fonts["title"].render(display_title, True, (255, 255, 255))
    if rendered.get_width() > width - pad * 4:
        # Scale down a bit if too wide.
        scale = (width - pad * 4) / rendered.get_width()
        new_w = int(rendered.get_width() * scale)
        new_h = int(rendered.get_height() * scale)
        rendered = pygame.transform.smoothscale(rendered, (new_w, new_h))
    surf.blit(rendered, (pad + 20, pad + 18))

    # Subtitle (BPM).
    sub = fonts["small"].render(
        f"{tempo:.0f} BPM   ·   PLAY", True, (200, 200, 220)
    )
    surf.blit(sub, (pad + 20, pad + 60))

    # Progress bar.
    pb_x = pad + 20
    pb_y = pad + bar_h - 22
    pb_w = width - pad * 2 - 40
    pb_h = 6
    pygame.draw.rect(surf, (255, 255, 255, 60), (pb_x, pb_y, pb_w, pb_h), border_radius=3)
    if duration > 0:
        prog = max(0.0, min(1.0, t / duration))
    else:
        prog = 0.0
    pygame.draw.rect(
        surf,
        (255, 255, 255),
        (pb_x, pb_y, int(pb_w * prog), pb_h),
        border_radius=3,
    )


def draw_hit_object(
    surf: pygame.Surface,
    obj: HitObject,
    t: float,
    cfg: RenderConfig,
    font_combo: pygame.font.Font,
) -> None:
    radius = cfg.circle_radius
    if obj.kiai:
        radius = int(radius * 1.06)
    x, y = obj.pos
    color = obj.color
    dt = obj.time - t  # seconds until hit

    if dt > APPROACH_TIME or dt < -FADE_OUT_TIME:
        return

    if dt > 0:
        # Approach phase.
        approach_progress = 1.0 - (dt / APPROACH_TIME)  # 0 -> 1 at hit moment
        approach_radius = radius + radius * 1.8 * (1.0 - approach_progress)

        # Fade-in alpha.
        if dt > APPROACH_TIME - FADE_IN_TIME:
            fade_t = (APPROACH_TIME - dt) / FADE_IN_TIME
            alpha = int(255 * max(0.0, min(1.0, fade_t)))
        else:
            alpha = 255

        size = int(approach_radius * 2 + 20)
        ring_surf = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(
            ring_surf,
            (*color, alpha),
            (size // 2, size // 2),
            int(approach_radius),
            4,
        )
        surf.blit(ring_surf, (x - size // 2, y - size // 2))

        # Main circle with glow.
        size2 = int(radius * 2 + 50)
        circle_surf = pygame.Surface((size2, size2), pygame.SRCALPHA)
        cx, cy = size2 // 2, size2 // 2
        for r_off in range(24, 0, -3):
            a = int(60 * (24 - r_off) / 24)
            pygame.draw.circle(
                circle_surf, (*color, a // 2), (cx, cy), radius + r_off
            )
        pygame.draw.circle(circle_surf, (*color, alpha), (cx, cy), radius)
        pygame.draw.circle(
            circle_surf, (255, 255, 255, alpha), (cx, cy), radius - 6, 4
        )
        # Number inside.
        text = font_combo.render(str((obj.index % 9) + 1), True, (255, 255, 255))
        text.set_alpha(alpha)
        circle_surf.blit(
            text,
            (cx - text.get_width() // 2, cy - text.get_height() // 2),
        )
        surf.blit(circle_surf, (x - size2 // 2, y - size2 // 2))
    else:
        # Hit explosion phase.
        prog = (-dt) / FADE_OUT_TIME  # 0 -> 1
        prog = max(0.0, min(1.0, prog))
        alpha = int(255 * (1.0 - prog))
        burst_radius = int(radius * (1.0 + prog * 1.6))
        size = burst_radius * 2 + 20
        burst = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(
            burst,
            (*color, alpha),
            (size // 2, size // 2),
            burst_radius,
            max(2, int(6 * (1.0 - prog))),
        )
        # Inner soft fill.
        pygame.draw.circle(
            burst,
            (255, 255, 255, alpha // 3),
            (size // 2, size // 2),
            int(burst_radius * 0.6),
        )
        surf.blit(burst, (x - size // 2, y - size // 2))


# Click-hold: time the cursor sits still on the just-clicked circle before
# starting to move toward the next one (in seconds; capped per segment).
CLICK_HOLD_MAX = 0.07
CLICK_HOLD_FRAC = 0.25


def _min_jerk(s: float) -> float:
    """5th-order minimum-jerk easing on s in [0, 1].

    Closer to natural arm motion than symmetric cosine — still smooth at both
    ends but with a slightly sharper deceleration into the target.
    """
    if s <= 0.0:
        return 0.0
    if s >= 1.0:
        return 1.0
    return s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)


def _cursor_tremor(t: float, scale: float) -> Tuple[float, float]:
    """Faint multi-sine 2D jitter for the cursor (deterministic, ~2 px scale)."""
    dx = (
        1.6 * math.sin(t * 11.0 + 0.7)
        + 0.7 * math.sin(t * 23.0 + 1.3)
        + 0.4 * math.sin(t * 37.0 + 2.4)
    )
    dy = (
        1.6 * math.sin(t * 13.0 + 2.1)
        + 0.7 * math.sin(t * 19.0 + 0.5)
        + 0.4 * math.sin(t * 31.0 + 1.9)
    )
    return dx * scale, dy * scale


def cursor_position(
    t: float,
    objects: List[HitObject],
    next_idx: int,
    cfg: RenderConfig,
) -> Tuple[float, float]:
    """Return a human-like auto-play cursor position at time t.

    Behaviour:
      * After each click the cursor *holds* on the circle for a short dwell
        (click_hold_max, capped at 25% of the segment), as if the player has
        just pressed.
      * Travel uses a 5th-order minimum-jerk profile — smoother than cosine
        and biased like real arm motion (fast start, soft landing).
      * The path arcs slightly perpendicular to the direct line, with a
        per-segment random magnitude (HitObject.arc), so movement looks like
        a wrist gesture rather than a ruler-straight line.
      * A subtle multi-sine tremor (~2 px scaled with playfield width) is
        layered on top to imitate hand jitter.
    """
    pf_center = (float(cfg.playfield.centerx), float(cfg.playfield.centery))
    if not objects:
        return pf_center
    if next_idx >= len(objects):
        # After the last hit — sit on it with tremor.
        last = objects[-1].pos
        sc = cfg.playfield.width * 0.003
        dx, dy = _cursor_tremor(t, sc)
        return (last[0] + dx, last[1] + dy)

    nxt = objects[next_idx]
    if next_idx == 0:
        return nxt.pos

    prev = objects[next_idx - 1]
    span = nxt.time - prev.time
    if span <= 1e-6:
        return nxt.pos

    tremor_scale = cfg.playfield.width * 0.003
    hold = min(CLICK_HOLD_MAX, span * CLICK_HOLD_FRAC)
    travel_t0 = prev.time + hold

    if t < travel_t0:
        # Click-dwell on the just-pressed circle.
        dx, dy = _cursor_tremor(t, tremor_scale)
        return (prev.pos[0] + dx, prev.pos[1] + dy)

    travel_span = nxt.time - travel_t0
    if travel_span <= 1e-6:
        return nxt.pos
    f = (t - travel_t0) / travel_span
    f_eased = _min_jerk(f)

    px, py = prev.pos
    nx, ny = nxt.pos
    bx = px + (nx - px) * f_eased
    by = py + (ny - py) * f_eased

    # Perpendicular arc — the line bows out by up to ~10% of segment length.
    ddx = nx - px
    ddy = ny - py
    length = math.hypot(ddx, ddy)
    if length > 1.0:
        perp_x = -ddy / length
        perp_y = ddx / length
        arc_amp = nxt.arc * length * 0.10
        arc_offset = arc_amp * math.sin(math.pi * f_eased)
        bx += perp_x * arc_offset
        by += perp_y * arc_offset

    tdx, tdy = _cursor_tremor(t, tremor_scale)
    return (bx + tdx, by + tdy)


def draw_cursor(
    surf: pygame.Surface,
    pos: Tuple[float, float],
    trail: List[Tuple[float, float, float]],
    t: float,
    beat_pulse: float = 0.0,
    hit_pulse: float = 0.0,
) -> None:
    """Draw the auto-play cursor + a fading trail of recent positions.

    `beat_pulse` softly grows the cursor on every beat, `hit_pulse` punches it
    out hard right after a hit.
    """
    # Trail
    if trail:
        trail_surf = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        for tx, ty, ttime in trail:
            age = t - ttime
            if age < 0 or age > 0.45:
                continue
            a = max(0, int(180 * (1.0 - age / 0.45)))
            r = max(3, int(14 * (1.0 - age / 0.45)))
            pygame.draw.circle(trail_surf, (255, 255, 255, a), (int(tx), int(ty)), r)
        surf.blit(trail_surf, (0, 0))

    # Cursor
    x, y = int(pos[0]), int(pos[1])
    scale = 1.0 + 0.18 * beat_pulse + 0.45 * hit_pulse
    cur_size = max(8, int(36 * scale))
    cur = pygame.Surface((cur_size * 2, cur_size * 2), pygame.SRCALPHA)
    pygame.draw.circle(cur, (255, 255, 255, 90), (cur_size, cur_size), cur_size)
    pygame.draw.circle(
        cur, (255, 255, 255, 200), (cur_size, cur_size), max(2, cur_size - 12)
    )
    pygame.draw.circle(
        cur, (255, 255, 255, 255), (cur_size, cur_size), max(1, cur_size - 22)
    )
    surf.blit(cur, (x - cur_size, y - cur_size))


def draw_hud(
    surf: pygame.Surface,
    score: int,
    combo: int,
    accuracy: float,
    cfg: RenderConfig,
    fonts: dict,
    energy: float,
) -> None:
    """Combo + score + accuracy at the bottom."""
    width, height = cfg.width, cfg.height

    # Combo (large, center-bottom area)
    combo_size = int(64 + energy * 30)
    combo_font = find_font(combo_size)
    combo_text = combo_font.render(f"{combo}x", True, (255, 255, 255))
    surf.blit(
        combo_text,
        (
            width // 2 - combo_text.get_width() // 2,
            height - 200 - combo_text.get_height() // 2,
        ),
    )

    # Score and accuracy: top-right of the playfield area.
    score_text = fonts["score"].render(f"{score:,}".replace(",", " "), True, (255, 255, 255))
    surf.blit(score_text, (width - score_text.get_width() - 24, 170))

    acc_text = fonts["small"].render(f"{accuracy * 100:5.2f}%", True, (220, 220, 230))
    surf.blit(acc_text, (width - acc_text.get_width() - 24, 170 + score_text.get_height() + 4))


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------


def render_video(
    audio_path: str,
    output_path: str,
    width: int,
    height: int,
    fps: int,
    start: float = 0.0,
    end: Optional[float] = None,
) -> None:
    if find_ffmpeg() is None:
        raise RuntimeError(
            "ffmpeg not found. Install it and add to PATH, or place ffmpeg(.exe) next to the script."
        )

    pygame.init()
    pygame.font.init()

    artist, title = get_track_info(audio_path)
    label = f"{artist} — {title}" if artist else title
    print(f"[*] Track: {label}")

    beat_times, tempo, duration, y_audio, sr = analyze_audio(
        audio_path, start=start, end=end
    )
    if not beat_times:
        raise RuntimeError("No beats detected in the audio.")

    bt = build_beat_track(beat_times, y_audio, sr)

    # Define render config + playfield (margin around all sides; title bar at top, HUD at bottom).
    circle_radius = max(40, int(width * 0.085))
    playfield = pygame.Rect(
        int(width * 0.07),
        int(height * 0.18),
        int(width * 0.86),
        int(height * 0.62),
    )
    cfg = RenderConfig(
        width=width, height=height, fps=fps,
        circle_radius=circle_radius, playfield=playfield,
    )

    objects = generate_hit_objects(bt, cfg)

    # Add a 1.5-second tail so the last hit explosion finishes nicely.
    total_seconds = duration + 1.5
    total_frames = int(math.ceil(total_seconds * fps))

    print("[*] Pre-computing audio energy + spectrum + beat-pulse...", flush=True)
    energy = precompute_energy(y_audio, sr, fps, total_frames)
    spectrum = precompute_spectrum(y_audio, sr, fps, total_frames, n_bands=24)
    beat_pulse = precompute_beat_pulse(bt.beats, fps, total_frames, decay=12.0)
    del y_audio  # free memory

    fonts = {
        "title": find_font(40),
        "small": find_font(22),
        "score": find_font(48),
    }
    font_combo = find_font(48)

    # ffmpeg pipe: write raw RGB frames to stdin, encode to a silent mp4.
    out_path = Path(output_path)
    silent_video = out_path.with_suffix(".silent.mp4")

    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        raise RuntimeError(
            "ffmpeg not found. Install it and add to PATH, or place ffmpeg(.exe) next to the script."
        )

    cmd_video = [
        ffmpeg_bin, "-y", "-loglevel", "error",
        "-f", "rawvideo",
        "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}",
        "-framerate", str(fps),
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-crf", "20",
        "-movflags", "+faststart",
        str(silent_video),
    ]
    proc = subprocess.Popen(cmd_video, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    surf = pygame.Surface((width, height))

    # Auto-play state.
    score = 0
    combo = 0
    hits = 0
    next_idx = 0  # index of next un-hit object
    trail: List[Tuple[float, float, float]] = []  # (x, y, time)
    last_trail_time = -1.0
    last_hit_time = -1e9
    particles = ParticleSystem()

    dt_frame = 1.0 / fps

    print(f"[*] Rendering {total_frames} frames at {fps}fps -> {silent_video.name}")
    progress_step = max(1, total_frames // 50)

    try:
        for frame in range(total_frames):
            t = frame / fps
            e = float(energy[frame]) if frame < len(energy) else 0.0
            spec = spectrum[frame] if frame < len(spectrum) else spectrum[-1]
            bp = float(beat_pulse[frame]) if frame < len(beat_pulse) else 0.0

            # Auto-hit any objects whose time has passed; spawn particles.
            while next_idx < len(objects) and objects[next_idx].time <= t:
                obj = objects[next_idx]
                combo += 1
                hits += 1
                score += 300 + combo * 8
                particles.burst(
                    obj.pos[0],
                    obj.pos[1],
                    obj.color,
                    count=28 if obj.kiai else 22,
                    speed_min=240.0 if obj.kiai else 200.0,
                    speed_max=620.0 if obj.kiai else 520.0,
                    life=0.75 if obj.kiai else 0.65,
                )
                last_hit_time = t
                next_idx += 1

            # 0.18s decaying "hit pulse" right after the latest auto-hit.
            since_hit = t - last_hit_time
            hit_pulse = math.exp(-since_hit * 9.0) if since_hit >= 0 else 0.0
            if hit_pulse < 0.02:
                hit_pulse = 0.0

            accuracy = 1.0 if hits == 0 else 1.0  # Auto-play is perfect.

            # ----- Draw -----
            draw_background(surf, t, e, bp, cfg)
            draw_beat_rings(surf, bt.beats, bt.beat_is_kiai, t, cfg)
            draw_spectrum(surf, spec, cfg, beat_pulse=bp)

            # Update + draw particles below circles so circles stay readable.
            particles.update(dt_frame)
            particles.draw(surf)

            # Draw hit objects (back-to-front: explosions then approach).
            window_lo = t - FADE_OUT_TIME
            window_hi = t + APPROACH_TIME
            # We rely on order: pending (dt > 0) drawn last so they're on top.
            # Draw explosions
            for k in range(max(0, next_idx - 8), next_idx):
                if objects[k].time >= window_lo:
                    draw_hit_object(surf, objects[k], t, cfg, font_combo)
            # Draw approaching, far-to-near so the closest one sits on top.
            j = next_idx
            while j < len(objects) and objects[j].time <= window_hi:
                j += 1
            for k in range(j - 1, next_idx - 1, -1):
                if 0 <= k < len(objects):
                    draw_hit_object(surf, objects[k], t, cfg, font_combo)

            # Cursor
            cur_pos = cursor_position(t, objects, next_idx, cfg)
            # Maintain trail at ~120Hz independent of fps
            if t - last_trail_time > 1 / 120:
                trail.append((cur_pos[0], cur_pos[1], t))
                last_trail_time = t
                # Trim
                trail = [pt for pt in trail if t - pt[2] < 0.5]
            draw_cursor(surf, cur_pos, trail, t, beat_pulse=bp, hit_pulse=hit_pulse)

            draw_title_bar(
                surf, artist, title, tempo, cfg, fonts, t, duration, beat_pulse=bp
            )
            draw_hud(surf, score, combo, accuracy, cfg, fonts, e)

            # Send frame.
            frame_bytes = pygame.image.tobytes(surf, "RGB")
            proc.stdin.write(frame_bytes)

            if frame % progress_step == 0 or frame == total_frames - 1:
                pct = 100.0 * (frame + 1) / total_frames
                print(f"  frame {frame + 1}/{total_frames} ({pct:5.1f}%)", flush=True)
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError("ffmpeg (video encode) failed.")

    # ----- Click track for the auto-play hits -----
    print("[*] Synthesising click track...", flush=True)
    clicks_path = out_path.with_suffix(".clicks.wav")
    try:
        import soundfile as sf  # type: ignore

        click_sr = 44100
        click_track = synthesize_clicks_track(
            [obj.time for obj in objects], total_seconds, sr=click_sr
        )
        sf.write(str(clicks_path), click_track, click_sr)
        clicks_ok = True
    except Exception as exc:  # noqa: BLE001
        print(f"[!] Click synthesis failed ({exc}); muxing without clicks.")
        clicks_ok = False

    print("[*] Muxing audio into final video...", flush=True)
    # ``-ss`` placed BEFORE ``-i`` audio_path makes ffmpeg seek the music to
    # ``start`` before muxing, so [1:a] starts at our t=0. ``-t duration``
    # caps it to the slice length when ``end`` is set.
    audio_in_args: List[str] = []
    if start > 0.0:
        audio_in_args += ["-ss", f"{start:.6f}"]
    if end is not None:
        audio_in_args += ["-t", f"{end - start:.6f}"]
    audio_in_args += ["-i", audio_path]

    if clicks_ok:
        cmd_mux = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-i", str(silent_video),
            *audio_in_args,
            "-i", str(clicks_path),
            "-filter_complex",
            "[1:a][2:a]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[aout]",
            "-map", "0:v",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(out_path),
        ]
        rc = subprocess.run(cmd_mux).returncode
        if rc != 0:
            print("[!] amix mux failed; retrying without clicks.", flush=True)
            clicks_ok = False

    if not clicks_ok:
        cmd_mux_plain = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-i", str(silent_video),
            *audio_in_args,
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(out_path),
        ]
        rc = subprocess.run(cmd_mux_plain).returncode
        if rc != 0:
            raise RuntimeError("ffmpeg (audio mux) failed.")

    try:
        silent_video.unlink()
    except Exception:
        pass
    if clicks_path.exists():
        try:
            clicks_path.unlink()
        except Exception:
            pass

    print(f"[*] Done: {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_size(s: str) -> Tuple[int, int]:
    parts = s.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Size must be WIDTHxHEIGHT, e.g. 720x1280")
    return int(parts[0]), int(parts[1])


def parse_time(s: str) -> float:
    """Parse 'SS', 'MM:SS' or 'HH:MM:SS' (with optional fractional seconds)."""
    if s is None:
        raise argparse.ArgumentTypeError("empty time")
    s = s.strip()
    if not s:
        raise argparse.ArgumentTypeError("empty time")
    parts = s.split(":")
    try:
        if len(parts) == 1:
            v = float(parts[0])
        elif len(parts) == 2:
            v = float(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            v = (
                float(parts[0]) * 3600.0
                + float(parts[1]) * 60.0
                + float(parts[2])
            )
        else:
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid time {s!r}: use SS, MM:SS or HH:MM:SS"
        ) from exc
    if v < 0:
        raise argparse.ArgumentTypeError("time must be non-negative")
    return v


def format_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


def _is_interactive_tty() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except Exception:
        return False


def _prompt_trim(
    audio_path: Path, audio_duration: float
) -> Tuple[float, Optional[float]]:
    """Ask the user for a start (and optional end) trim for a single track."""
    print(
        f"\n  Trim '{audio_path.name}' (duration: {format_time(audio_duration)}).\n"
        "  Examples: 30 = skip 30s; 1:20 = skip 1 min 20 s; empty = no skip."
    )
    while True:
        try:
            raw = input("  Skip until [SS / MM:SS / HH:MM:SS, blank=0]: ")
        except EOFError:
            return 0.0, None
        raw = raw.strip()
        if not raw:
            start = 0.0
            break
        try:
            start = parse_time(raw)
        except argparse.ArgumentTypeError as exc:
            print(f"    ! {exc}")
            continue
        if start >= audio_duration:
            print(
                f"    ! start ({format_time(start)}) is past the end "
                f"({format_time(audio_duration)})"
            )
            continue
        break

    while True:
        try:
            raw_end = input("  Stop at  [SS / MM:SS / HH:MM:SS, blank=full]: ")
        except EOFError:
            return start, None
        raw_end = raw_end.strip()
        if not raw_end:
            end: Optional[float] = None
            break
        try:
            end = parse_time(raw_end)
        except argparse.ArgumentTypeError as exc:
            print(f"    ! {exc}")
            continue
        if end <= start:
            print(
                f"    ! end ({format_time(end)}) must be after start "
                f"({format_time(start)})"
            )
            continue
        break
    return start, end


def _pause_if_interactive() -> None:
    """Wait for Enter on Windows so a double-clicked window doesn't disappear."""
    if os.name != "nt":
        return
    try:
        if sys.stdin and sys.stdin.isatty():
            input("\nDone. Press Enter to exit...")
    except Exception:
        pass


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Auto-play OSU-like rhythm game video generator. "
            "With no positional argument, every audio file lying next to the "
            "script is processed."
        ),
    )
    parser.add_argument(
        "audio", nargs="?", default=None,
        help=(
            "Optional path to a single audio file (mp3/wav/ogg/m4a/flac). "
            "If omitted, all audio files next to the script are processed."
        ),
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help=(
            "Output video path. Only valid when a single audio file is given. "
            "Default: <audio>_autoplay.mp4 next to the input."
        ),
    )
    parser.add_argument(
        "--fps", type=int, default=30,
        help="Output framerate (default: 30; try 60 for ultra smooth).",
    )
    parser.add_argument(
        "--size", type=parse_size, default=(720, 1280),
        help="Output resolution as WIDTHxHEIGHT (default: 720x1280, i.e. 9:16).",
    )
    parser.add_argument(
        "--start", type=parse_time, default=None,
        help=(
            "Skip the first N seconds of the audio. Accepts SS, MM:SS or "
            "HH:MM:SS (e.g. 30, 1:23). Video starts from this point."
        ),
    )
    parser.add_argument(
        "--end", type=parse_time, default=None,
        help=(
            "Stop the video at this absolute time in the original audio "
            "(SS / MM:SS / HH:MM:SS, e.g. 2:30)."
        ),
    )
    parser.add_argument(
        "--no-prompt", action="store_true",
        help=(
            "Skip the interactive 'trim audio?' prompt. Use --start / --end "
            "if you still want trimming."
        ),
    )
    parser.add_argument(
        "--no-pause", action="store_true",
        help="Do not 'Press Enter to exit' when run interactively on Windows.",
    )
    args = parser.parse_args(argv)

    if (
        args.start is not None
        and args.end is not None
        and args.end <= args.start
    ):
        print("error: --end must be > --start", file=sys.stderr)
        return 2

    width, height = args.size
    if width <= 0 or height <= 0:
        print("error: invalid size", file=sys.stderr)
        return 2

    here = script_dir()

    # ---- Decide which audio files to process ----
    if args.audio:
        cand = Path(args.audio)
        if not cand.is_absolute():
            # Try the user-supplied path as-is, then relative to the script dir.
            if not cand.exists():
                alt = here / cand
                if alt.exists():
                    cand = alt
        if not cand.is_file():
            print(f"error: audio file not found: {cand}", file=sys.stderr)
            if not args.no_pause:
                _pause_if_interactive()
            return 2
        audio_files = [cand.resolve()]
    else:
        audio_files = find_audio_files_in(here)
        if not audio_files:
            print(
                f"error: no audio files (.mp3/.wav/.ogg/.m4a/.flac/...) found next to the script in:\n  {here}\n"
                "Drop a music file into this folder and re-run.",
                file=sys.stderr,
            )
            if not args.no_pause:
                _pause_if_interactive()
            return 1

    if args.output and len(audio_files) > 1:
        print(
            "error: -o/--output cannot be used with multiple input files.",
            file=sys.stderr,
        )
        if not args.no_pause:
            _pause_if_interactive()
        return 2

    if find_ffmpeg() is None:
        print(
            "error: ffmpeg not found.\n"
            "  - Install ffmpeg and add it to PATH, OR\n"
            "  - Place ffmpeg.exe next to this script (or in <script_dir>/ffmpeg/bin/ffmpeg.exe).",
            file=sys.stderr,
        )
        if not args.no_pause:
            _pause_if_interactive()
        return 3

    print(f"[*] Script directory: {here}")
    print(f"[*] Found {len(audio_files)} audio file(s) to process:")
    for p in audio_files:
        print(f"      - {p.name}")

    failures: List[Tuple[Path, str]] = []
    for idx, audio_path in enumerate(audio_files, start=1):
        if args.output:
            out_path = Path(args.output)
            if not out_path.is_absolute():
                out_path = here / out_path
        else:
            out_path = audio_path.with_name(audio_path.stem + "_autoplay.mp4")

        print(
            f"\n=== [{idx}/{len(audio_files)}] {audio_path.name} -> {out_path.name} ==="
        )

        # Per-file trim selection.
        cli_start = args.start
        cli_end = args.end
        if cli_start is None and cli_end is None and not args.no_prompt and _is_interactive_tty():
            audio_duration = get_audio_duration(str(audio_path))
            if audio_duration > 0.0:
                try:
                    chosen_start, chosen_end = _prompt_trim(audio_path, audio_duration)
                except (KeyboardInterrupt, EOFError):
                    print("\n[!] Interrupted by user.", file=sys.stderr)
                    if not args.no_pause:
                        _pause_if_interactive()
                    return 130
            else:
                chosen_start, chosen_end = 0.0, None
        else:
            chosen_start = cli_start if cli_start is not None else 0.0
            chosen_end = cli_end

        try:
            render_video(
                str(audio_path), str(out_path), width, height, args.fps,
                start=chosen_start, end=chosen_end,
            )
        except KeyboardInterrupt:
            print("\n[!] Interrupted by user.", file=sys.stderr)
            if not args.no_pause:
                _pause_if_interactive()
            return 130
        except Exception as exc:  # noqa: BLE001
            print(f"[!] Failed on {audio_path.name}: {exc}", file=sys.stderr)
            failures.append((audio_path, str(exc)))

    if failures:
        print("\nSome files failed:")
        for p, reason in failures:
            print(f"  - {p.name}: {reason}")
        if not args.no_pause:
            _pause_if_interactive()
        return 1

    print("\nAll done.")
    if not args.no_pause:
        _pause_if_interactive()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
