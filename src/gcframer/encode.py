"""ffmpeg output: raw RGB frames in, H.264 out. NVENC (GPU) when available, libx264 otherwise.
A writer thread feeds ffmpeg so encoding overlaps with compositing."""
from __future__ import annotations

import functools
import queue
import shutil
import subprocess
import threading


@functools.lru_cache(maxsize=None)
def has_encoder(name: str) -> bool:
    if not shutil.which("ffmpeg"):
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if f" {name} " not in out:
        return False
    # listed is not enough (no NVIDIA driver -> fails at open): try one tiny frame
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.04",
                        "-frames:v", "1", "-c:v", name, "-f", "null", "-"], capture_output=True)
    return r.returncode == 0


def codec_args(codec: str, quality: int | None):
    if codec == "auto":
        codec = "nvenc" if has_encoder("h264_nvenc") else "x264"
    if codec == "nvenc":
        q = 18 if quality is None else quality
        return codec, ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(q), "-b:v", "0",
                       "-spatial-aq", "1", "-bf", "3"]
    if codec == "x264":
        q = 16 if quality is None else quality
        return codec, ["-c:v", "libx264", "-preset", "medium", "-crf", str(q)]
    raise ValueError(f"unknown codec {codec!r} (auto, nvenc, x264)")


class Encoder:
    def __init__(self, path: str, width: int, height: int, fps: int, codec: str = "auto", quality: int | None = None,
                 audio: str | None = None, audio_offset: float = 0.0, queue_size: int = 8):
        self.codec, cargs = codec_args(codec, quality)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "-"]
        if audio:
            if audio_offset:
                cmd += ["-ss", f"{audio_offset:.6f}"]
            cmd += ["-i", audio]
        cmd += cargs + ["-pix_fmt", "yuv420p"]
        if audio:
            cmd += ["-c:a", "aac", "-b:a", "320k", "-shortest"]
        cmd += ["-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.q: queue.Queue = queue.Queue(queue_size)
        self.err: BaseException | None = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            while (f := self.q.get()) is not None:
                self.proc.stdin.write(memoryview(f))
        except BaseException as e:      # broken pipe: ffmpeg died; reported in close()
            self.err = e
            while self.q.get() is not None:
                pass

    def write(self, frame):
        if self.err:
            raise RuntimeError(f"ffmpeg stopped: {self.err}")
        self.q.put(frame)

    def close(self):
        self.q.put(None)
        self.t.join()
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        rc = self.proc.wait()
        if rc != 0 or self.err:
            raise RuntimeError(f"ffmpeg failed (exit {rc}): {self.err or ''}")
