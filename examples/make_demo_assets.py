"""Make the demo's images procedurally (no third-party assets): a dusk landscape plate, a night plate,
a figure silhouette with alpha, a 72-frame looping flame and its ground mask.

    python examples/make_demo_assets.py            # writes examples/demo/assets/
"""
import os
import sys

import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo", "assets")


def fbm(h, w, rng, octaves=6, base=4):
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    for o in range(octaves):
        n = base * 2 ** o
        g = rng.standard_normal((n + 1, int(n * w / h) + 1)).astype(np.float32)
        out += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * amp
        amp *= 0.5
    return out / 2


def plate(w, h, seed, night=False):
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    top, hor = (np.array([.05, .06, .16]), np.array([.25, .16, .22])) if night else (np.array([.16, .22, .45]), np.array([1.0, .62, .32]))
    img = top + (hor - top) * y ** 1.6 * np.ones((1, w, 1), np.float32)
    clouds = np.clip(fbm(h, w, rng, 6, 3) * .5 + .1, 0, 1)[..., None] * (1 - y) ** 2
    img = img + clouds * (np.array([.3, .25, .3]) if night else np.array([.55, .35, .3]))
    if not night:   # sun
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.hypot(xx - w * .7, yy - h * .52) / h
        img += (np.exp(-(d / .03) ** 2) * 1.2 + np.exp(-(d / .25) ** 2) * .35)[..., None] * np.array([1, .75, .45])
    else:           # stars
        st = rng.random((h, w)) > .9993
        img[st & (y[..., 0] < .6).repeat(w, 1)] = 1.0
    for k, (base_y, rough, shade) in enumerate([(.55, .08, .55), (.64, .06, .35), (.78, .05, .16)]):
        ridge = base_y + rough * np.convolve(rng.standard_normal(w), np.ones(60) / 60, "same") * 6 + fbm(1, w, rng, 5, 2)[0] * rough * .5
        mask = y[..., 0] > ridge[None, :]
        tex = 1 + fbm(h, w, rng, 7, 8)[..., None] * .25
        col = (np.array([.08, .07, .12]) if night else np.array([.25, .18, .2])) * shade * 2.2 * tex
        img = np.where(mask[..., None], col, img)
    img = img + rng.standard_normal(img.shape).astype(np.float32) * .006
    return np.clip(img, 0, 1)


def figure(w, h):
    a = np.zeros((h, w), np.float32)
    cx = w // 2
    cv2.ellipse(a, (cx, int(h * .12)), (int(w * .09), int(h * .065)), 0, 0, 360, 1, -1, cv2.LINE_AA)          # head
    cv2.ellipse(a, (cx, int(h * .42)), (int(w * .2), int(h * .26)), 0, 0, 360, 1, -1, cv2.LINE_AA)           # body
    pts = np.array([[cx - w * .26, h * .99], [cx - w * .12, h * .45], [cx + w * .12, h * .45], [cx + w * .3, h * .99]], np.int32)
    cv2.fillPoly(a, [pts], 1, cv2.LINE_AA)                                                                    # robe
    cv2.line(a, (int(cx + w * .16), int(h * .3)), (int(cx + w * .42), int(h * .02)), 1, max(2, w // 40), cv2.LINE_AA)  # staff
    a = cv2.GaussianBlur(a, (0, 0), 1.2)
    rgb = np.zeros((h, w, 3), np.float32) + np.array([.05, .04, .045])
    rim = np.clip(a - cv2.GaussianBlur(a, (0, 0), 6), 0, 1)[..., None] * np.array([1, .55, .25]) * 2.5   # warm rim light
    return np.dstack([np.clip(rgb + rim, 0, 1), a])


def flame(n, w, h, seed=3):
    """A flickering flame as a looping sequence: noise scrolled upward through a teardrop envelope."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (xx - w / 2) / (w * .5), 1 - yy / h            # v: 0 bottom .. 1 top
    # sum of waves with whole-number vertical frequencies: periodic in v, so scrolling by one period loops seamlessly
    waves = [(rng.uniform(.5, 5), int(rng.integers(1, 9)), rng.uniform(0, 2 * np.pi), int(rng.integers(1, 3))) for _ in range(36)]

    def field(ph):
        out = np.zeros((h, w), np.float32)
        for kx, ky, p, speed in waves:
            out += np.sin(2 * np.pi * (kx * u / 2 + ky * (v - ph * speed)) + p) / ky
        return out / 4

    frames = []
    for i in range(n):
        ph = i / n
        noise = field(ph)
        sway = .12 * np.sin(ph * 2 * np.pi + v * 4) * v
        width = .45 * (1 - v) ** .7 * (1 + .35 * noise)
        core = np.clip(1 - np.abs(u - sway) / np.maximum(width, 1e-3), 0, 1)
        inten = core ** 1.5 * np.clip(1.2 - v * 1.1 + noise * .25, 0, 1.5)
        col = np.dstack([inten ** .8, inten ** 1.5 * .9, inten ** 3 * .6])
        frames.append(np.clip(col, 0, 1))
    return frames


def write(path, img):
    img = np.clip(img, 0, 1)
    if img.shape[2] == 4:
        out = cv2.cvtColor((img * 255 + .5).astype(np.uint8), cv2.COLOR_RGBA2BGRA)
    else:
        out = cv2.cvtColor((img * 255 + .5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, out)


def main(out=OUT):
    os.makedirs(os.path.join(out, "flame"), exist_ok=True)
    write(os.path.join(out, "dusk.png"), plate(2560, 1440, 1))
    write(os.path.join(out, "night.png"), plate(2560, 1440, 2, night=True))
    write(os.path.join(out, "figure.png"), figure(360, 720))
    # The figure layer must be plate-sized RGBA so it moves with the plate: place it on a transparent canvas.
    can = np.zeros((1440, 2560, 4), np.float32)
    f = figure(300, 600)
    can[1440 - 660:1440 - 60, 900:1200] = f
    write(os.path.join(out, "figure_layer.png"), can)
    fr = flame(72, 360, 600)
    for i, f in enumerate(fr):
        write(os.path.join(out, "flame", f"{i:04d}.png"), f)
    m = np.clip((600 * .96 - np.arange(600)[:, None] + np.zeros((1, 360))) / 30, 0, 1)   # soft cut at the base
    cv2.imwrite(os.path.join(out, "flame_mask.png"), (m * 255).astype(np.uint8))
    print("wrote", out)


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
