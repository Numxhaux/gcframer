"""Video files as image sources: ffmpeg decodes in a background process and a reader thread keeps a few frames
ready ahead of the renderer, so decoding overlaps with compositing.

Frames are addressed by index (frame i starts at i / fps). Reading forward is a stream; a jump backwards or far
ahead restarts ffmpeg with an accurate seek. Past the last frame, the last frame is held.
"""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
from fractions import Fraction

import numpy as np

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mxf")
_SKIP = 48           # read ahead (and drop) up to this many frames instead of seeking


def is_video(path: str) -> bool:
    return path.lower().endswith(VIDEO_EXT)


def probe(path: str) -> dict:
    """Width, height, frame rate, frame count (None if the container doesn't say) and alpha of the first video stream."""
    if not shutil.which("ffprobe"):
        raise RuntimeError("video layers need ffprobe (part of ffmpeg) on the PATH")
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,pix_fmt:stream_tags=alpha_mode:format=duration",
                          "-of", "json", path], capture_output=True, text=True)
    if out.returncode != 0:
        raise FileNotFoundError(f"cannot read video {path!r}: {out.stderr.strip()}")
    d = json.loads(out.stdout)
    if not d.get("streams"):
        raise ValueError(f"{path!r} has no video stream")
    s = d["streams"][0]
    rate = s.get("avg_frame_rate") or "0/1"
    if Fraction(rate) == 0:
        rate = s.get("r_frame_rate") or "0/1"
    fps = float(Fraction(rate))
    if fps <= 0:
        raise ValueError(f"cannot tell the frame rate of {path!r}")
    n = s.get("nb_frames")
    if n and str(n).isdigit() and int(n) > 0:
        n = int(n)
    else:
        dur = d.get("format", {}).get("duration")
        n = int(round(float(dur) * fps)) if dur else None
    pf = s.get("pix_fmt", "")
    alpha = pf.startswith(("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya")) or pf in ("pal8",)
    decoder = None
    codec = s.get("codec_name")
    if codec in ("vp8", "vp9") and str(s.get("tags", {}).get("alpha_mode", "")) == "1":
        alpha, decoder = True, "libvpx-vp9" if codec == "vp9" else "libvpx"   # WebM alpha needs the libvpx decoder
    return dict(width=int(s["width"]), height=int(s["height"]), fps=fps, frames=n, alpha=alpha, decoder=decoder)


class VideoReader:
    """Sequential-friendly random access to the frames of one video file, as (H, W, 3 or 4) uint8 RGB(A)."""

    def __init__(self, path: str, hwaccel: str | None = None, prefetch: int = 6):
        self.path, self.hwaccel, self.prefetch = path, hwaccel, prefetch
        info = probe(path)
        self.w, self.h, self.fps, self.count, self.alpha = info["width"], info["height"], info["fps"], info["frames"], info["alpha"]
        self.decoder = info["decoder"]
        self.channels = 4 if self.alpha else 3
        self._proc = self._thread = self._q = None
        self._next = None             # index of the next frame the stream will deliver
        self._last = (None, None)     # (index, frame) most recently returned
        self._stop = threading.Event()

    @property
    def shape(self):
        return (self.h, self.w, self.channels)

    def frame(self, i: int) -> np.ndarray:
        i = max(0, int(i))
        if self.count is not None:
            i = min(i, self.count - 1)
        if self._last[0] == i:
            return self._last[1]
        if self._q is None or self._next is None or not (self._next <= i <= self._next + _SKIP):
            self._start(i)
        while True:
            item = self._q.get()
            if item is None:                          # end of stream before i: the file is shorter than it said
                if self._last[1] is None:
                    raise RuntimeError(f"no frames decoded from {self.path!r} at frame {i}")
                self.count = self._next
                self._close()
                return self._last[1]
            idx, arr = item
            self._next = idx + 1
            self._last = (idx, arr)
            if idx >= i:
                return arr

    def _start(self, i: int):
        self._close()
        t = max(0.0, (i - 0.5) / self.fps)        # the first frame with pts >= t is frame i
        cmd = ["ffmpeg", "-v", "error", "-nostdin"]
        if self.decoder:
            cmd += ["-c:v", self.decoder]
        elif self.hwaccel:
            cmd += ["-hwaccel", self.hwaccel]
        cmd += ["-ss", f"{t:.6f}", "-i", self.path, "-map", "0:v:0", "-an", "-sn", "-fps_mode", "passthrough",
                "-f", "rawvideo", "-pix_fmt", "rgba" if self.alpha else "rgb24", "pipe:1"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self._q = queue.Queue(maxsize=self.prefetch)
        self._stop = threading.Event()
        self._next = i
        self._thread = threading.Thread(target=self._pump, args=(self._proc, self._q, self._stop, i), daemon=True)
        self._thread.start()

    def _pump(self, proc, q, stop, i):
        size = self.w * self.h * self.channels
        out = proc.stdout
        while not stop.is_set():
            buf = bytearray(size)
            view, got = memoryview(buf), 0
            while got < size:
                n = out.readinto(view[got:])
                if not n:
                    break
                got += n
            if got < size:
                break
            arr = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, self.channels)
            while not stop.is_set():
                try:
                    q.put((i, arr), timeout=0.1)
                    break
                except queue.Full:
                    continue
            i += 1
        while not stop.is_set():
            try:
                q.put(None, timeout=0.1)
                break
            except queue.Full:
                continue

    def _close(self):
        if self._proc is None:
            return
        self._stop.set()
        try:
            self._proc.kill()
        except OSError:
            pass
        self._proc.wait()
        if self._proc.stdout:
            self._proc.stdout.close()
        self._thread.join(timeout=2)
        self._proc = self._thread = self._q = None

    def close(self):
        self._close()

    def __del__(self):
        try:
            self._close()
        except Exception:
            pass
