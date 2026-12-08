"""Audio: tracks from the timeline, mixed by ffmpeg into one file for the encoder.

A track is a sound file placed on the timeline: `start` (timeline seconds), `offset` (seconds into the file),
`duration` (default: to the end of the file, or of the timeline when looping), `volume` (a gain, constant or
keyframed in seconds from the track's start), `fade_in` / `fade_out`, `loop`, `voice` (narration or dialogue)
and `duck` (lower this track while any voice track sounds: true or {threshold, ratio, attack, release}).
Tracks come from the timeline's `audio` (a file or a list), from each shot's `audio` list (start relative to the
shot), and from video layers with `audio` set (the clip's own sound, in sync with its picture).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass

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


def _volume_expr(keys) -> str:
    """Piecewise-linear gain over t (seconds from the track's start), for ffmpeg's volume filter."""
    (t0, v0) = keys[0]
    e = f"{keys[-1][1]:.6g}"
    for (ta, va), (tb, vb) in reversed(list(zip(keys, keys[1:]))):
        if tb > ta:
            e = f"if(lt(t\\,{tb:.6g})\\,{va:.6g}+({vb - va:.6g})*(t-{ta:.6g})/{tb - ta:.6g}\\,{e})"
    return f"if(lt(t\\,{t0:.6g})\\,{v0:.6g}\\,{e})"


def mix_command(tracks: list[AudioTrack], total: float, ranges: list[tuple[float, float]], out: str) -> list[str]:
    """The ffmpeg command that mixes `tracks` over [0, total) seconds and writes the given time ranges, joined,
    to `out` (WAV)."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    chains, labels = [], []
    for i, t in enumerate(tracks):
        if t.loop:
            cmd += ["-stream_loop", "-1"]
        cmd += ["-i", t.src]
        dur = t.duration
        if dur is None:
            dur = (total - t.start) if t.loop else max(file_duration(t.src) - t.offset, 0.0)
        dur = min(dur, max(total - t.start, 0.0))
        if dur <= 0:
            continue
        f = [f"aformat=sample_rates={RATE}:channel_layouts=stereo",
             f"atrim=start={t.offset:.6f}:duration={dur:.6f}", "asetpts=PTS-STARTPTS"]
        if isinstance(t.volume, list):
            f.append(f"volume='{_volume_expr(t.volume)}':eval=frame")
        elif t.volume != 1.0:
            f.append(f"volume={t.volume:.6g}")
        if t.fade_in:
            f.append(f"afade=t=in:d={min(t.fade_in, dur):.6f}")
        if t.fade_out:
            fo = min(t.fade_out, dur)
            f.append(f"afade=t=out:st={dur - fo:.6f}:d={fo:.6f}")
        if t.start:
            f += [f"adelay=delays={round(t.start * 1000)}:all=1", "asetpts=N/SR/TB"]   # timestamps from samples
        f.append(f"apad=whole_dur={total:.6f}")   # every input spans the whole mix: no filter sees an early end
        chains.append(f"[{i}:a]" + ",".join(f) + f"[t{i}]")
        labels.append((f"t{i}", t))
    if not labels:                                       # nothing audible: silence
        cmd += ["-f", "lavfi", "-i", f"anullsrc=r={RATE}:cl=stereo"]
        chains.append(f"[{len(tracks)}:a]anull[t0]")
        labels = [("t0", AudioTrack(src=""))]
    voices = [lb for lb, t in labels if t.voice]
    ducked = [(lb, t) for lb, t in labels if t.duck]
    if ducked and voices:
        final = [lb for lb, t in labels if not t.duck and not t.voice]
        if len(voices) > 1:
            chains.append("".join(f"[{v}]" for v in voices) + f"amix=inputs={len(voices)}:normalize=0[vmix]")
            src = "vmix"
        else:
            src = voices[0]
        n = len(ducked)                                  # the voice goes into the mix and keys each ducked track
        chains.append(f"[{src}]asplit={n + 1}[voice]" + "".join(f"[sc{k}]" for k in range(n)))
        final.append("voice")
        for k, (lb, t) in enumerate(ducked):
            d = t.duck
            chains.append(f"[{lb}][sc{k}]sidechaincompress=threshold={d['threshold']:.6g}:ratio={d['ratio']:.6g}"
                          f":attack={d['attack']:.6g}:release={d['release']:.6g}[d{k}]")
            final.append(f"d{k}")
    else:
        final = [lb for lb, _ in labels]
    mix = "".join(f"[{lb}]" for lb in final)
    mix += f"amix=inputs={len(final)}:normalize=0:duration=longest" if len(final) > 1 else "anull"
    mix += f",apad=whole_dur={total:.6f},atrim=end={total:.6f}"
    if len(ranges) == 1 and ranges[0] == (0.0, total):
        chains.append(mix + "[out]")
    else:
        chains.append(mix + f",asplit={len(ranges)}" + "".join(f"[m{k}]" for k in range(len(ranges))))
        for k, (a, b) in enumerate(ranges):
            chains.append(f"[m{k}]atrim=start={a:.6f}:end={b:.6f},asetpts=PTS-STARTPTS[r{k}]")
        chains.append("".join(f"[r{k}]" for k in range(len(ranges))) + f"concat=n={len(ranges)}:v=0:a=1[out]")
    length = sum(b - a for a, b in ranges)              # hard stop, whatever the graph does
    return cmd + ["-filter_complex", ";".join(chains), "-map", "[out]", "-t", f"{length:.6f}", "-c:a", "pcm_s24le", out]


def prepare(tl, frame_ranges, workdir: str):
    """(audio file, offset in seconds) for the encoder, or (None, 0): a plain single track is used as it is,
    anything else is mixed into workdir/mix.wav first."""
    tracks = tl.audio_tracks
    if not tracks:
        return None, 0.0
    if not shutil.which("ffmpeg"):
        raise RuntimeError("audio needs ffmpeg on the PATH")
    if len(tracks) == 1 and tracks[0].plain and len(frame_ranges) == 1:
        return tracks[0].src, frame_ranges[0][0] / tl.fps
    out = os.path.join(workdir, "mix.wav")
    ranges = [(a / tl.fps, b / tl.fps) for a, b in frame_ranges]
    p = subprocess.run(mix_command(tracks, tl.frame_count / tl.fps, ranges, out), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"mixing the audio failed: {p.stderr.strip()[-2000:]}")
    return out, 0.0


__all__ = ["AudioTrack", "prepare", "mix_command", "file_duration"]
