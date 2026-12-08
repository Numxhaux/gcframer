"""3D colour lookup tables: view LUTs (scene-linear -> display, with a log2 shaper) and creative .cube LUTs.

A view LUT is a .npz file with `lut` (N, N, N, 3), indexed [r, g, b], and `shaper` [lo, hi]: an input x is looked
up at log2(x + 2**lo), spread from lo to hi over the table (so 0 lands exactly on the first entry and 2**hi
- 2**lo on the last). The Blender add-on bakes one with Blender's own OpenColorIO configuration and view settings;
`gcframer lut` bakes one from any OpenColorIO configuration.
A .cube file (Adobe/Resolve format: LUT_3D_SIZE, optional DOMAIN_MIN / DOMAIN_MAX) maps display values to display
values, for grading.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np


# The default view LUT grid: 65 entries from 2**-14 to 2**8.4 in linear light, 0.35 stops apart, with one entry on
# exactly 1.0 (the 40th), where views like Standard clip: a corner between entries would be smoothed over.
LO, HI, N = -14.0, 8.4, 65


class LUT:
    def __init__(self, table: np.ndarray, shaper=None, domain=((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), name=""):
        t = np.asarray(table, np.float32)
        if t.ndim != 4 or t.shape[3] != 3 or not (t.shape[0] == t.shape[1] == t.shape[2]) or t.shape[0] < 2:
            raise ValueError(f"{name}: a 3D LUT must be (N, N, N, 3)")
        self.table, self.n, self.name = t, t.shape[0], name
        self.shaper = None if shaper is None else (float(shaper[0]), float(shaper[1]))
        self.domain = (np.asarray(domain[0], np.float32), np.asarray(domain[1], np.float32))

    def coords(self, rgb: np.ndarray) -> np.ndarray:
        """Table coordinates (0..N-1) of the inputs."""
        if self.shaper:
            lo, hi = self.shaper
            s = (np.log2(np.maximum(rgb, 0.0) + np.float32(2.0 ** lo)) - lo) / (hi - lo)
        else:
            lo, hi = self.domain
            s = (rgb - lo) / np.maximum(hi - lo, 1e-12)
        return np.clip(s * (self.n - 1), 0.0, self.n - 1 - 1e-4).astype(np.float32)

    def apply(self, rgb: np.ndarray, rows: int = 256) -> np.ndarray:
        """(H, W, 3) float32 -> (H, W, 3) float32, trilinear, a band of rows at a time (bounded memory)."""
        out = np.empty(rgb.shape[:-1] + (3,), np.float32)
        flat_in, flat_out = rgb.reshape(-1, rgb.shape[-1])[:, :3], out.reshape(-1, 3)
        step = rows * (rgb.shape[1] if rgb.ndim == 3 else 1)
        T = self.table
        for a in range(0, flat_in.shape[0], step):
            s = self.coords(flat_in[a:a + step])
            i = s.astype(np.int32)
            f = s - i
            acc = np.zeros((len(s), 3), np.float32)
            for dr in (0, 1):
                wr = f[:, 0:1] if dr else 1 - f[:, 0:1]
                for dg in (0, 1):
                    wg = f[:, 1:2] if dg else 1 - f[:, 1:2]
                    for db in (0, 1):
                        wb = f[:, 2:3] if db else 1 - f[:, 2:3]
                        acc += wr * wg * wb * T[i[:, 0] + dr, i[:, 1] + dg, i[:, 2] + db]
            flat_out[a:a + step] = acc
        return out


def _read_cube(path: str) -> LUT:
    size, dmin, dmax, rows = None, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key = line.split()[0]
            if key == "LUT_3D_SIZE":
                size = int(line.split()[1])
            elif key == "DOMAIN_MIN":
                dmin = tuple(map(float, line.split()[1:4]))
            elif key == "DOMAIN_MAX":
                dmax = tuple(map(float, line.split()[1:4]))
            elif key == "LUT_1D_SIZE":
                raise ValueError(f"{path}: 1D LUTs are not supported (only 3D .cube files)")
            elif key in ("TITLE", "LUT_3D_INPUT_RANGE"):
                if key == "LUT_3D_INPUT_RANGE":
                    lo, hi = map(float, line.split()[1:3])
                    dmin, dmax = (lo,) * 3, (hi,) * 3
            else:
                rows.append(line.split()[:3])
    if size is None:
        raise ValueError(f"{path}: not a 3D .cube file (no LUT_3D_SIZE)")
    data = np.asarray(rows, np.float32)
    if data.shape != (size ** 3, 3):
        raise ValueError(f"{path}: expected {size ** 3} entries, found {len(data)}")
    table = data.reshape(size, size, size, 3).transpose(2, 1, 0, 3)     # red changes fastest in the file
    return LUT(table, domain=(dmin, dmax), name=path)


@lru_cache(maxsize=16)
def _load(path: str, mtime: float) -> LUT:
    if path.lower().endswith(".npz"):
        with np.load(path) as d:
            if "lut" not in d:
                raise ValueError(f"{path}: not a gcframer view LUT (no 'lut' array)")
            return LUT(d["lut"], shaper=d["shaper"] if "shaper" in d else None, name=path)
    if path.lower().endswith(".cube"):
        return _read_cube(path)
    raise ValueError(f"{path}: unknown LUT format (use .cube, or a .npz view LUT)")


def load(path: str) -> LUT:
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return _load(os.path.abspath(path), os.path.getmtime(path))


def save_view_lut(path: str, table, lo: float, hi: float):
    np.savez_compressed(path, lut=np.asarray(table, np.float32), shaper=np.array([lo, hi], np.float64))


def shaper_grid(lo: float = LO, hi: float = HI, n: int = N) -> np.ndarray:
    """The linear input values at the table's entries along one axis (for baking a view LUT)."""
    s = np.linspace(lo, hi, n)
    return (2.0 ** s - 2.0 ** lo).astype(np.float32)


def bake_ocio(config: str | None, display: str, view: str, look: str | None = None, exposure: float = 0.0,
              gamma: float = 1.0, source: str | None = None, n: int = N, lo: float = LO, hi: float = HI):
    """A view LUT table from an OpenColorIO config (needs the opencolorio package): scene-linear (the config's
    scene_linear role unless `source` is given) through exposure, the display/view (with a look) and gamma,
    the way Blender's colour management does it."""
    import PyOpenColorIO as OCIO
    cfg = OCIO.Config.CreateFromFile(config) if config else OCIO.GetCurrentConfig()
    src = source or cfg.getColorSpace(OCIO.ROLE_SCENE_LINEAR).getName()
    pipe = OCIO.LegacyViewingPipeline()
    pipe.setDisplayViewTransform(OCIO.DisplayViewTransform(src=src, display=display, view=view))
    if look and look != "None":
        pipe.setLooksOverrideEnabled(True)
        pipe.setLooksOverride(look)
    if exposure:
        m = 2.0 ** exposure
        pipe.setLinearCC(OCIO.MatrixTransform([m, 0, 0, 0, 0, m, 0, 0, 0, 0, m, 0, 0, 0, 0, 1]))
    if gamma != 1.0:
        g = 1.0 / gamma
        pipe.setDisplayCC(OCIO.ExponentTransform([g, g, g, 1.0]))
    proc = pipe.getProcessor(cfg).getDefaultCPUProcessor()
    x = shaper_grid(lo, hi, n)
    r, g_, b = np.meshgrid(x, x, x, indexing="ij")
    grid = np.ascontiguousarray(np.stack([r, g_, b], -1).reshape(-1, 3), np.float32)
    proc.applyRGB(grid)
    return grid.reshape(n, n, n, 3)
