"""Audio: tracks from the timeline, mixed by ffmpeg into one file for the encoder.

A track is a sound file placed on the timeline: `start` (timeline seconds), `offset` (seconds into the file),
`duration` (default: to the end of the file, or of the timeline when looping), `volume` (a gain, constant or
keyframed in seconds from the track's start), `fade_in` / `fade_out`, `loop`, `voice` (narration or dialogue)
and `duck` (lower this track while any voice track sounds: true or {threshold, ratio, attack, release}).
Tracks come from the timeline's `audio` (a file or a list), from each shot's `audio` list (start relative to the
shot), and from video layers with `audio` set (the clip's own sound, in sync with its picture).
ffmpeg decodes each track; the mixing itself (gains, fades, ducking, sum) is done here in blocks, so the result
is the same on every run (ffmpeg's own sidechaincompress + amix graph dropped the ducked track at random).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

RATE = 48000
DUCK = {"threshold": 0.03, "ratio": 8.0, "attack": 20.0, "release": 400.0}


@dataclass
class AudioTrack:
    src: str
    start: float = 0.0
    offset: float = 0.0
    duration: float | None = None
    volume: object = 1.0               # number or [[t, gain], ...] (t: seconds from the track's start)
    fade_in: float = 0.0
    fade_out: float = 0.0
    loop: bool = False
    voice: bool = False
    duck: dict | None = None
    name: str = ""

    @classmethod
    def parse(cls, d, base: str, start0: float = 0.0, where: str = "audio") -> "AudioTrack":
        if isinstance(d, str):
            d = {"src": d}
        if not isinstance(d, dict) or "src" not in d:
            raise ValueError(f"{where}: an audio track needs `src`")
        known = {"src", "start", "offset", "duration", "volume", "fade", "fade_in", "fade_out", "loop", "voice", "duck",
                 "name"}
        extra = set(d) - known
        if extra:
            raise ValueError(f"{where}: unknown audio key(s) {', '.join(sorted(extra))}")
        vol = d.get("volume", 1.0)
        if isinstance(vol, dict):
            vol = vol.get("keys")
        if isinstance(vol, list):
            vol = sorted((float(t), float(v)) for t, v in vol)
            if not vol:
                raise ValueError(f"{where}: volume keys are empty")
        else:
            vol = float(vol)
        duck = d.get("duck")
        if duck is True:
            duck = dict(DUCK)
        elif isinstance(duck, dict):
            bad = set(duck) - set(DUCK)
            if bad:
                raise ValueError(f"{where}: unknown duck key(s) {', '.join(sorted(bad))}")
            duck = {**DUCK, **{k: float(v) for k, v in duck.items()}}
        elif duck:
            raise ValueError(f"{where}: duck must be true or a dict")
        else:
            duck = None
        fade = float(d.get("fade", 0.0))
        t = cls(src=os.path.join(base, d["src"]), start=start0 + float(d.get("start", 0.0)),
                offset=float(d.get("offset", 0.0)),
                duration=float(d["duration"]) if d.get("duration") is not None else None, volume=vol,
                fade_in=float(d.get("fade_in", fade)), fade_out=float(d.get("fade_out", fade)),
                loop=bool(d.get("loop", False)), voice=bool(d.get("voice", False)), duck=duck,
                name=str(d.get("name", "")))
        if t.start < 0 or t.offset < 0 or (t.duration is not None and t.duration <= 0):
            raise ValueError(f"{where}: start and offset must be >= 0 and duration > 0")
        if t.voice and t.duck:
            raise ValueError(f"{where}: a track can't be both a voice and ducked")
        return t

    @property
    def plain(self):
        """Just the file from the timeline's start: no mixing needed."""
        return (self.start == 0 and self.offset == 0 and self.duration is None and self.volume == 1.0
                and not (self.fade_in or self.fade_out or self.loop or self.duck))


def file_duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise FileNotFoundError(f"cannot read audio {path!r}: {out.stderr.strip()}")
    dur = json.loads(out.stdout).get("format", {}).get("duration")
    if dur is None:
        raise ValueError(f"cannot tell the length of {path!r}")
    return float(dur)


def _decode(t: AudioTrack, dur: float):
    """An ffmpeg process streaming the track's samples (from its offset, looped if asked) as float32 stereo."""
    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin"]
    if t.loop:
        cmd += ["-stream_loop", "-1"]
    if t.offset:
        cmd += ["-ss", f"{t.offset:.6f}"]
    cmd += ["-i", t.src, "-t", f"{dur:.6f}", "-vn", "-f", "f32le", "-ac", "2", "-ar", str(RATE), "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _gain(t: AudioTrack, x: np.ndarray, dur: float) -> np.ndarray:
    """Volume (constant or keyed) times the fades, at track times x (seconds from the track's start)."""
    g = np.interp(x, *zip(*t.volume)) if isinstance(t.volume, list) else np.full(len(x), t.volume, np.float64)
    if t.fade_in:
        g = g * np.clip(x / min(t.fade_in, dur), 0.0, 1.0)
    if t.fade_out:
        fo = min(t.fade_out, dur)
        g = g * np.clip((dur - x) / fo, 0.0, 1.0)
    return g


class _Ducker:
    """A sidechain compressor on 10 ms windows: the key's RMS above `threshold` lowers the gain by
    (1 - 1/ratio) of the excess in dB, reached with the attack time and let go with the release time."""
    WIN = RATE // 100

    def __init__(self, threshold, ratio, attack, release):
        self.thr, self.slope = threshold, 1.0 - 1.0 / max(ratio, 1.0)
        self.a = 1.0 - np.exp(-10.0 / max(attack, 1e-3))      # per 10 ms window (attack/release in ms)
        self.r = 1.0 - np.exp(-10.0 / max(release, 1e-3))
        self.env_db = 0.0

    def gains(self, key: np.ndarray) -> np.ndarray:
        n = len(key)
        w = self.WIN
        m = -(-n // w)
        pad = np.zeros(m * w, np.float32)
        pad[:n] = np.abs(key).max(axis=1) if key.ndim == 2 else np.abs(key)
        rms = np.sqrt(np.mean(pad.reshape(m, w).astype(np.float64) ** 2, axis=1))
        target = np.where(rms > self.thr, -self.slope * 20.0 * np.log10(np.maximum(rms, 1e-12) / self.thr), 0.0)
        out = np.empty(m)
        env = self.env_db
        for k in range(m):                                   # one step per 10 ms: cheap
            env += (target[k] - env) * (self.a if target[k] < env else self.r)
            out[k] = env
        self.env_db = env
        g = 10.0 ** (np.repeat(out, w)[:n] / 20.0)
        return g


def mix(tracks: list[AudioTrack], total: float, out: str, block: float = 1.0):
    """Mix the tracks over [0, total) seconds into `out` (24-bit WAV), a block at a time: ffmpeg only decodes
    each track; trims, delays, volumes, fades, ducking and the sum are done here (deterministic)."""
    n_total = int(round(total * RATE))
    spans = []
    for t in tracks:
        dur = t.duration
        if dur is None:
            dur = (total - t.start) if t.loop else max(file_duration(t.src) - t.offset, 0.0)
        dur = min(dur, max(total - t.start, 0.0))
        a = int(round(t.start * RATE))
        b = min(a + int(round(dur * RATE)), n_total)
        if b > a:
            spans.append([t, a, b, dur, None, 0])            # track, first/last sample, seconds, decoder, samples read
    voices = [sp for sp in spans if sp[0].voice]
    duckers = {id(sp): _Ducker(**{k: sp[0].duck[k] for k in ("threshold", "ratio", "attack", "release")})
               for sp in spans if sp[0].duck and voices}
    writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ac", "2", "-ar", str(RATE),
                               "-i", "-", "-c:a", "pcm_s24le", out], stdin=subprocess.PIPE)
    step = int(RATE * block)
    try:
        for b0 in range(0, n_total, step):
            b1 = min(b0 + step, n_total)
            parts = {}
            for sp in spans:
                t, a, b, dur, proc, done = sp
                lo, hi = max(a, b0), min(b, b1)
                if lo >= hi:
                    continue
                if proc is None:
                    sp[4] = proc = _decode(t, dur)
                need = hi - lo
                raw = proc.stdout.read(need * 8)
                x = np.zeros((need, 2), np.float32)
                got = np.frombuffer(raw, np.float32).reshape(-1, 2)
                x[:len(got)] = got
                tt = (np.arange(lo, hi) - a) / RATE
                x *= _gain(t, tt, dur)[:, None].astype(np.float32)
                sp[5] = done + need
                parts[id(sp)] = (lo - b0, x)
            buf = np.zeros((b1 - b0, 2), np.float32)
            key = np.zeros((b1 - b0, 2), np.float32)
            for sp in voices:
                if id(sp) in parts:
                    o, x = parts[id(sp)]
                    key[o:o + len(x)] += x
            dk = {k: d.gains(key) for k, d in duckers.items()}
            for sp in spans:
                if id(sp) in parts:
                    o, x = parts[id(sp)]
                    if id(sp) in dk:
                        x = x * dk[id(sp)][o:o + len(x), None].astype(np.float32)
                    buf[o:o + len(x)] += x
            writer.stdin.write(buf.tobytes())
    finally:
        writer.stdin.close()
        rc = writer.wait()
        for sp in spans:
            if sp[4] is not None:
                sp[4].kill()
                sp[4].wait()
    if rc != 0:
        raise RuntimeError("writing the audio mix failed")


def cut(src: str, ranges: list[tuple[float, float]], out: str):
    """The given time ranges of one audio file, joined, into `out`."""
    if len(ranges) == 1:
        a, b = ranges[0]
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af",
               f"atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS", "-c:a", "pcm_s24le", out]
    else:
        g = f"[0:a]asplit={len(ranges)}" + "".join(f"[m{k}]" for k in range(len(ranges))) + ";"
        g += ";".join(f"[m{k}]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[r{k}]" for k, (a, b) in enumerate(ranges))
        g += ";" + "".join(f"[r{k}]" for k in range(len(ranges))) + f"concat=n={len(ranges)}:v=0:a=1[out]"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-filter_complex", g, "-map", "[out]",
               "-c:a", "pcm_s24le", out]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cutting the audio failed: {p.stderr.strip()[-1000:]}")


def prepare(tl, frame_ranges, workdir: str):
    """(audio file, offset in seconds) for the encoder, or (None, 0): a plain single track is used as it is,
    anything else is mixed into workdir/mix.wav first (and cut to the rendered ranges)."""
    tracks = tl.audio_tracks
    if not tracks:
        return None, 0.0
    if not shutil.which("ffmpeg"):
        raise RuntimeError("audio needs ffmpeg on the PATH")
    if len(tracks) == 1 and tracks[0].plain and len(frame_ranges) == 1:
        return tracks[0].src, frame_ranges[0][0] / tl.fps
    total = tl.frame_count / tl.fps
    full = os.path.join(workdir, "mix_full.wav")
    mix(tracks, total, full)
    ranges = [(a / tl.fps, b / tl.fps) for a, b in frame_ranges]
    if ranges == [(0.0, total)]:
        return full, 0.0
    out = os.path.join(workdir, "mix.wav")
    cut(full, ranges, out)
    return out, 0.0


__all__ = ["AudioTrack", "prepare", "mix", "cut", "file_duration"]
