"""OpenEXR input: scene-linear renders, turned display-referred by a view LUT when they are loaded.

Needs the OpenEXR package (pip install "gcframer[exr]", Python 3.11+). Single-layer files (R, G, B, A) and
Blender's multilayer files are both read: in Blender 4.x every pass is a channel group of one part
("ViewLayer.Combined" RGBA, "ViewLayer.Depth.Z"); in Blender 5.x each pass is its own part. Either way the
channels are collected by name.
"""
from __future__ import annotations

import numpy as np

HINT = 'EXR files need the OpenEXR package: pip install "gcframer[exr]" (Python 3.11 or newer)'


def available() -> bool:
    try:
        import OpenEXR  # noqa: F401
    except ImportError:
        return False
    return True


def read(path: str) -> dict:
    """{channel or channel group name: float32 array (H, W) or (H, W, C)} over all parts of the file."""
    try:
        import OpenEXR
    except ImportError as e:
        raise RuntimeError(f"{path}: {HINT}") from e
    out = {}
    try:
        with OpenEXR.File(path) as f:
            for part in f.parts:
                for name, ch in part.channels.items():
                    out[name] = np.asarray(ch.pixels, dtype=np.float32)
    except RuntimeError as e:
        import os
        if not os.path.exists(path):
            raise FileNotFoundError(path) from e
        raise ValueError(f"{path}: could not read the EXR file ({e})") from e
    return out


def _group(ch: dict, names) -> np.ndarray | None:
    """Stack single channels (e.g. "R", "G", "B") into one array, if they are all there."""
    if all(n in ch for n in names):
        return np.stack([ch[n] for n in names], axis=-1)
    return None


def color(ch: dict, layer: str | None = None, path: str = "") -> np.ndarray:
    """The colour of a render layer, as (H, W, 3) or (H, W, 4) float32 (alpha premultiplied, as EXR stores it).
    layer: a render layer ("ViewLayer") or a channel group ("ViewLayer.Combined"); default: the first Combined
    pass, or the plain RGB(A) channels."""
    combined = sorted({k.rsplit(".Combined", 1)[0] for k in ch if ".Combined" in k})
    if layer:
        cands = [layer, f"{layer}.Combined", f"{layer}.RGBA", f"{layer}.RGB"]
        prefixes = [f"{layer}.", f"{layer}.Combined."]
    elif len(combined) > 1:
        raise ValueError(f"{path}: the file has several render layers ({', '.join(combined)}): set `layer`")
    else:
        cands = [f"{c}.Combined" for c in combined] + ["RGBA", "RGB"]
        prefixes = [""] + [f"{c}.Combined." for c in combined]
    for k in cands:
        a = ch.get(k)
        if a is not None and a.ndim == 3 and a.shape[2] in (3, 4):
            return a
    for p in prefixes:
        for names in ((p + "R", p + "G", p + "B", p + "A"), (p + "R", p + "G", p + "B")):
            a = _group(ch, names)
            if a is not None:
                return a
    groups = sorted(k for k, v in ch.items() if v.ndim == 3)
    raise ValueError(f"{path}: no colour {'for layer ' + repr(layer) if layer else 'channels'} found "
                     f"(colour groups in the file: {', '.join(groups) or 'none'}; single channels: "
                     f"{', '.join(sorted(k for k, v in ch.items() if v.ndim == 2))[:200]})")


def depth(ch: dict, layer: str | None = None) -> np.ndarray | None:
    """The Z (camera distance) pass of a render layer, (H, W) float32, or None if the file has none."""
    keys = [f"{layer}.Depth.Z", f"{layer}.Z"] if layer else sorted(k for k in ch if k.endswith(".Depth.Z")) + ["Z", "depth.Z"]
    for k in keys:
        a = ch.get(k)
        if a is not None:
            return a if a.ndim == 2 else a[..., 0]
    return None


def to_display(rgba: np.ndarray, lut, exposure: float = 0.0) -> np.ndarray:
    """Premultiplied scene-linear RGB(A) -> straight display-referred uint16 RGB(A) through a view LUT."""
    rgb = rgba[..., :3]
    a = rgba[..., 3:4] if rgba.shape[2] == 4 else None
    if a is not None:
        rgb = np.where(a > 1e-8, rgb / np.maximum(a, 1e-8), 0.0)
    if exposure:
        rgb = rgb * np.float32(2.0 ** exposure)
    out = lut.apply(np.ascontiguousarray(rgb, dtype=np.float32))
    if a is not None:
        out = np.concatenate([out, np.clip(a, 0.0, 1.0)], axis=-1)
    return np.round(np.clip(out, 0.0, 1.0) * 65535.0).astype(np.uint16)
