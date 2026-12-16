"""Generate HERA's procedural showcase textures (deterministic; numpy only). Output: hera/assets/hera_textures/*.png

  python scripts/make_textures.py
"""
from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "hera" / "assets" / "hera_textures"


def smooth_noise(rng, n, scales=(4, 8, 16, 32, 64), weights=(1.0, 0.6, 0.35, 0.2, 0.1)):
    """Tileable multi-octave value noise in [0, 1] (bilinear upsampling of random grids, wrapped)."""
    out = np.zeros((n, n))
    for s, w in zip(scales, weights):
        g = rng.random((s, s))
        x = np.linspace(0, s, n, endpoint=False)
        i0 = np.floor(x).astype(int)
        f = x - i0
        f = f * f * (3 - 2 * f)
        i1 = (i0 + 1) % s
        a = g[i0][:, i0] * (1 - f)[None, :] + g[i0][:, i1] * f[None, :]
        b = g[i1][:, i0] * (1 - f)[None, :] + g[i1][:, i1] * f[None, :]
        out += w * (a * (1 - f)[:, None] + b * f[:, None])
    out -= out.min()
    return out / out.max()


def granite(n=512, seed=1):
    """Light quartz/stone countertop: soft clouds, fine speckle, a few faint grey veins."""
    rng = np.random.default_rng(seed)
    base = smooth_noise(rng, n)
    veins = np.abs(np.sin(2.5 * np.pi * smooth_noise(rng, n, scales=(2, 4, 8), weights=(1, .5, .25)) + 3 * base))
    veins = np.clip(1 - veins * 6, 0, 1) ** 2
    speck = rng.random((n, n))
    v = 0.84 + 0.10 * base - 0.07 * veins
    img = np.stack([v, v * 0.985, v * 0.96], -1)
    img[speck > 0.985] *= 0.55
    img[(speck < 0.01)] = img[(speck < 0.01)] * 0.85 + 0.12
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def oak_floor(n=512, planks=6, seed=2):
    """Warm oak planks with grain and per-plank tone variation."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n
    plank = np.floor(y * planks).astype(int)
    tone = rng.uniform(0.85, 1.1, planks)[plank]
    warp = smooth_noise(rng, n, scales=(2, 4, 8), weights=(1, .5, .25))
    grain = 0.5 + 0.5 * np.sin(2 * np.pi * (y * planks * 9 + 3 * warp + 0.15 * np.sin(2 * np.pi * x * 3)))
    fine = smooth_noise(rng, n, scales=(64, 128), weights=(1, .7))
    v = tone * (0.78 + 0.12 * grain + 0.08 * fine)
    img = np.stack([0.66 * v, 0.47 * v, 0.30 * v], -1)
    seam = (np.abs((y * planks) - np.round(y * planks)) * n / planks) < 1.2
    img[seam] *= 0.55
    # staggered butt joints
    offs = rng.uniform(0, 1, planks)[plank]
    joint = (np.abs(((x + offs) % 0.5) - 0.25) * n) < 0.8
    img[joint] *= 0.6
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def subway_tile(n=512, rows=8, cols=4):
    """White glossy subway tiles with grey grout (running bond)."""
    y, x = np.mgrid[0:n, 0:n] / n
    r = np.floor(y * rows)
    xs = x * cols + 0.5 * (r % 2)
    gx = np.abs(xs - np.round(xs)) * n / cols
    gy = np.abs(y * rows - np.round(y * rows)) * n / rows
    grout = (gx < 2.0) | (gy < 2.0)
    shade = 0.93 + 0.04 * np.cos(np.pi * (y * rows % 1 - 0.5))
    img = np.stack([shade, shade, shade * 1.01], -1)
    img[grout] = (0.62, 0.62, 0.6)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("granite", granite), ("oak_floor", oak_floor), ("subway_tile", subway_tile)):
        imageio.imwrite(OUT / f"{name}.png", fn())
        print("wrote", OUT / f"{name}.png", (OUT / f"{name}.png").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
