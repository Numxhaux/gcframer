"""Make the README animation: the fire shot built up layer by layer, then a live CPU-vs-GPU race on it.

    python examples/make_demo_assets.py && python examples/paintings/fetch.py
    python examples/paintings/showcase.py -o showcase.mp4 [--webp docs/demo.webp]

The race replays real timings: both backends render every frame of the shot here, and each panel shows the
frame that backend had finished at that moment. Needs a CUDA GPU (CuPy) and ffmpeg.
"""
from __future__ import annotations

import argparse
import copy
import os
import platform
import subprocess
import time

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from gcframer import Renderer, Timeline, get_backend

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1920, 1080, 24
INK, DIM, CPU_C, GPU_C = (245, 238, 226), (150, 144, 134), (232, 120, 70), (118, 205, 120)
STEPS = ["A still painting", "+ camera move", "+ firelight: lift and flicker", "+ animated fire with glow",
         "+ rising embers", "+ caption, grade and film grain"]
STEP_S, RACE_S, CARD_S = 1.0, 9.0, 3.5
SHOT_S = 6.0                                     # the fire shot's length in the paintings timeline


def font(px):
    return ImageFont.load_default(px)


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip().replace("(R)", "").replace("(TM)", "").replace("12th Gen ", "")
    except OSError:
        pass
    return platform.processor() or "CPU"


def gpu_name():
    import cupy as cp
    n = cp.cuda.runtime.getDeviceProperties(0)["name"]
    return (n.decode() if isinstance(n, bytes) else n).replace("NVIDIA GeForce ", "")


def fire_shot():
    """The paintings timeline's fire shot as a dict, plus the base path for its assets."""
    d = yaml.safe_load(open(os.path.join(HERE, "timeline.yaml")))
    shot = next(s for s in d["shots"] if s["id"] == "farrier")
    return d, shot


def fire_timeline(layers=None, duration=SHOT_S, move=None, graded=True):
    """The fire shot on its own (no crossfades with its neighbours), optionally with other layers or move."""
    d, shot = fire_shot()
    s = copy.deepcopy(shot)
    s.pop("transition", None)
    s["duration"] = duration
    if layers is not None:
        s["layers"] = copy.deepcopy(layers)
    if move is not None:
        s["move"] = move
    return Timeline({**d, "shots": [s], "grade": d["grade"] if graded else {"saturation": 1.0, "grain": 0}}, HERE)


def build_up_frames():
    """STEPS, each STEP_S long, continuing one camera move: the same shot with more layers each step."""
    d, shot = fire_shot()
    n = len(STEPS)
    dur = n * STEP_S
    plate, sprite, parts, text = shot["layers"]
    still = {k: v for k, v in plate.items() if k not in ("lift", "flicker")}
    variants = [[still], [still], [plate], [plate, sprite], [plate, sprite, parts], [plate, sprite, parts, text]]
    frames = []
    for k, layers in enumerate(variants):
        move = None
        if k == 0:                                     # hold the camera where step 2's move starts
            z0, z1 = shot["move"]["zoom"]
            p0, p1 = shot["move"]["pan"]
            u = STEP_S / dur
            move = {"zoom": z0 + (z1 - z0) * u, "pan": [[p0[i] + (p1[i] - p0[i]) * u for i in (0, 1)]] * 2}
        r = Renderer(fire_timeline(layers, dur, move, graded=k == n - 1), get_backend("gpu"))
        for g in range(round(k * STEP_S * FPS), round((k + 1) * STEP_S * FPS)):
            frames.append(label_step(r.frame(g), k))
    return frames


def label_step(rgb, k):
    im = Image.fromarray(rgb)
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle((40, 40, 900, 200), 18, fill=(10, 8, 6, 170))
    d.text((70, 62), f"Layer {k + 1} of {len(STEPS)}", font=font(34), fill=DIM)
    d.text((70, 108), STEPS[k], font=font(56), fill=INK)
    return np.asarray(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))


def race(frames, times, names):
    """Real-time replay: at video time t each panel shows the last frame its backend had finished."""
    n = len(frames)
    pw, ph = 900, 506
    small = [cv2.resize(f, (pw, ph), interpolation=cv2.INTER_AREA) for f in frames]
    out = []
    for i in range(round(RACE_S * FPS)):
        t = i / FPS
        im = Image.new("RGB", (W, H), (14, 12, 11))
        d = ImageDraw.Draw(im)
        d.text((W // 2, 62), f"The fire shot, {n} frames at 1920x1080, rendered live", font=font(50), fill=INK, anchor="mm")
        d.text((W // 2, 118), "Same timeline, same code, same output. Real timings, replayed in real time.",
               font=font(32), fill=DIM, anchor="mm")
        for j, (key, col, x) in enumerate((("cpu", CPU_C, 40), ("gpu", GPU_C, W - 40 - pw))):
            ts = times[key]
            k = int(np.searchsorted(ts, t, side="right"))
            y = 190
            d.text((x, y), ("CPU  " if key == "cpu" else "GPU  ") + names[key], font=font(38), fill=col)
            d.text((x, y + 50), names[key + "_how"], font=font(28), fill=DIM)
            im.paste(Image.fromarray(small[k - 1]) if k else Image.new("RGB", (pw, ph), (0, 0, 0)), (x, y + 95))
            by = y + 95 + ph + 28
            d.rounded_rectangle((x, by, x + pw, by + 18), 9, fill=(48, 44, 40))
            if k:
                d.rounded_rectangle((x, by, x + max(18, int(pw * k / n)), by + 18), 9, fill=col)
            done = k == n
            el = ts[-1] if done else t
            d.text((x, by + 44), f"frame {k:3d} / {n}", font=font(44), fill=INK)
            d.text((x + pw, by + 44), f"{el:5.1f} s", font=font(44), fill=INK, anchor="ra")
            fps = k / el if k and el > 0 else 0.0
            d.text((x, by + 104), f"{fps:5.1f} frames/s   {(el / k * 1000 if k else 0):6.1f} ms/frame", font=font(34), fill=DIM)
            if done:
                d.text((x + pw, by + 104), "done", font=font(34), fill=col, anchor="ra")
        out.append(np.asarray(im))
    return out


def end_card(times, names, n):
    c, g = times["cpu"][-1], times["gpu"][-1]
    im = Image.new("RGB", (W, H), (14, 12, 11))
    d = ImageDraw.Draw(im)
    d.text((W // 2, 250), f"{c / g:.1f}x faster on the GPU", font=font(110), fill=INK, anchor="mm")
    rows = [("CPU", CPU_C, names["cpu"], c), ("GPU", GPU_C, names["gpu"], g)]
    for i, (tag, col, name, el) in enumerate(rows):
        y = 470 + i * 130
        d.text((300, y), tag, font=font(60), fill=col, anchor="lm")
        d.text((460, y), f"{el * 1000 / n:6.1f} ms/frame   {n / el:5.1f} frames/s   {el:5.1f} s for {n} frames",
               font=font(48), fill=INK, anchor="lm")
        d.text((460, y + 50), name, font=font(30), fill=DIM, anchor="lm")
    d.text((W // 2, 880), "Compositing only (finished frames in host memory); timings recorded by this script.",
           font=font(32), fill=DIM, anchor="mm")
    return [np.asarray(im)] * round(CARD_S * FPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", default="showcase.mp4")
    ap.add_argument("--webp", help="also write an animated WebP for the README (800 px, 12 fps)")
    a = ap.parse_args()

    tl = fire_timeline()
    f0, f1 = 0, tl.frame_count
    times, frames = {}, None
    for key in ("gpu", "cpu"):
        r = Renderer(tl, get_backend(key))
        for g in (f0, (f0 + f1) // 2, f1 - 1):
            r.frame(g)                                  # warm-up: kernel compile, image upload
        t0, ts, fr = time.perf_counter(), [], []
        for g in range(f0, f1):
            f = r.frame(g)
            ts.append(time.perf_counter() - t0)
            if key == "gpu":
                fr.append(f.copy())
        times[key] = np.asarray(ts)
        frames = frames or fr
        print(f"{key}: {f1 - f0} frames in {ts[-1]:.2f} s ({ts[-1] / (f1 - f0) * 1000:.1f} ms/frame)", flush=True)
    names = {"cpu": cpu_name(), "gpu": gpu_name(), "cpu_how": f"{os.cpu_count()} threads, numpy + OpenCV",
             "gpu_how": "CuPy + custom CUDA kernels"}

    video = build_up_frames() + race(frames, times, names) + end_card(times, names, f1 - f0)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", a.output], stdin=subprocess.PIPE)
    for f in video:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()
    print(f"wrote {a.output} ({len(video) / FPS:.1f} s)")
    if a.webp:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.output, "-vf", "fps=12,scale=800:-1:flags=lanczos",
                        "-c:v", "libwebp", "-quality", "65", "-compression_level", "6", "-loop", "0", a.webp], check=True)
        print(f"wrote {a.webp} ({os.path.getsize(a.webp) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
